"""Reference-defined scoring masks and original-record denominators."""
from collections import defaultdict

import numpy as np
from scipy.integrate import trapezoid

from .common import protocol
from .wrench import shift_moment


def vector_rmse(error):
    return float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))


def score_record(reference, prediction, specification, bw, height):
    """Score supplied windows/events; missing predictions never remove reference frames."""
    reference.validate()
    limits = protocol()['acceptance']; metrics = []; failures = []
    if bw <= 0 or height <= 0:
        raise ValueError('Invalid physical normalizers')
    window = np.asarray(specification['window'], bool)
    contact_mask = np.asarray(specification['contact'], bool)
    loaded = np.asarray(specification['loaded'], bool)
    if window.shape != (len(reference.times),) or contact_mask.shape != reference.force_valid.shape or loaded.shape != contact_mask.shape:
        raise ValueError('Reference scoring masks have wrong dimensions')
    if not window.any():
        raise ValueError('An empty evaluation window is not a passing record')
    for c,desc in enumerate(reference.contacts):
        if desc['kind'] == 'foot':
            fn = reference.force[:,c] @ np.asarray(desc['plane_normal'])
            expected = fn >= protocol()['engineering_defaults']['cop_min_normal_force_bw']*bw
            if not np.array_equal(loaded[window,c],expected[window]):
                raise ValueError('Loaded scoring mask differs from the pre-registered reference normal-load threshold')
    # Missing required source channels must be handled during qualification, not silently scored as zeros.
    if np.any(window[:, None] & ~reference.force_valid):
        raise ValueError('Reference qualification claims unavailable force samples')
    if prediction is None:
        return dict(pass_numerical=False, failures=['prediction_missing'], metrics=[], events=specification['events'])
    try:
        prediction.validate()
        if [c['id'] for c in prediction.contacts] != [c['id'] for c in reference.contacts] or not np.array_equal(prediction.times, reference.times):
            raise ValueError('Prediction clock/contact identities differ from reference')
    except ValueError as exc:
        return dict(pass_numerical=False, failures=['prediction_invalid: '+str(exc)], metrics=[], events=specification['events'])

    def measure(name, c, mask, ref, pred, ref_valid, pred_valid, scale, limit):
        if not np.any(mask):
            metrics.append(dict(contact=c, name=name, status='not_applicable', reason='reference mask empty'))
            return
        if np.any(~ref_valid[mask]):
            raise ValueError(f'Reference lacks required {name}; qualification must preserve this limitation')
        if np.any(~pred_valid[mask]) or not np.isfinite(pred[mask]).all():
            metrics.append(dict(contact=c, name=name, status='failed', value=None, limit=limit, reason='missing prediction'))
            failures.append(f'{c}:{name}'); return
        value = vector_rmse(pred[mask]-ref[mask]) / scale
        passed = value <= limit
        metrics.append(dict(contact=c, name=name, status='passed' if passed else 'failed', value=value, limit=limit))
        if not passed:
            failures.append(f'{c}:{name}')

    events = specification['events']
    for c, desc in enumerate(reference.contacts):
        if desc['kind'] not in ('foot', 'hand'):
            raise ValueError('Formal per-body scoring needs assigned foot or hand GT')
        identity = desc['id']; foot = desc['kind'] == 'foot'
        force_limit = limits['foot_force_vector_rmse_bw' if foot else 'hand_force_vector_rmse_bw']
        for name, mask in (('force_full_bw', window), ('force_contact_bw', window & contact_mask[:, c])):
            measure(name, identity, mask, reference.force[:, c], prediction.force[:, c], reference.force_valid[:, c],
                    prediction.force_valid[:, c], bw, force_limit)
        if foot:
            for name, attr, valid_attr, scale, limit in (
                ('cop_planar_m', 'cop', 'cop_valid', 1., limits['foot_cop_planar_rmse_m']),
                ('free_moment_bwh', 'free_moment', 'free_valid', bw*height, limits['foot_free_moment_vector_rmse_bwh'])):
                a, b = getattr(reference, attr), getattr(prediction, attr)
                # Missing array is represented by invalid NaNs, never used to shrink the mask.
                if a is None: a = np.full_like(reference.force, np.nan)
                if b is None: b = np.full_like(reference.force, np.nan)
                if attr == 'cop':
                    n = np.asarray(desc['plane_normal'])
                    a = a - np.sum(a*n, axis=-1)[..., None]*n
                    b = b - np.sum(b*n, axis=-1)[..., None]*n
                measure(name, identity, window & loaded[:, c], a[:, c], b[:, c],
                        getattr(reference, valid_attr)[:, c], getattr(prediction, valid_attr)[:, c], scale, limit)
            contact_events = [e for e in events if e['contact'] == identity]
            if np.any(window & contact_mask[:, c]) and not contact_events:
                failures.append(identity+':event_annotation_missing')
            for e in contact_events:
                start, end = e['start'], e['end']  # inclusive measured endpoints
                if not (0 <= start < end < len(window)):
                    raise ValueError('Invalid event bounds')
                if not e['complete']:
                    if not e.get('censor_reason') or not e.get('evidence'):
                        raise ValueError('Censored events require source evidence and an explicit reason')
                    metrics.append(dict(contact=identity, name='event', status='censored', event=e)); continue
                mask = np.zeros_like(window); mask[start:end+1] = True
                if not window[mask].all() or not reference.force_valid[mask, c].all():
                    raise ValueError('A complete event must be measured in full')
                for name, limit in (('vertical_peak_bw', limits['foot_vertical_peak_error_bw']),
                                    ('impulse_per_bw_duration', limits['foot_impulse_error_per_bw_duration'])):
                    value = None
                    if prediction.force_valid[mask, c].all() and np.isfinite(prediction.force[mask, c]).all():
                        r = reference.force[mask, c]; p = prediction.force[mask, c]; t = reference.times[mask]
                        n = np.asarray(desc['plane_normal'])
                        value = (abs(np.max(p@n)-np.max(r@n))/bw if name == 'vertical_peak_bw' else
                                 float(np.linalg.norm(trapezoid(p-r, t, axis=0))/(bw*(t[-1]-t[0]))))
                    passed = value is not None and value <= limit
                    metrics.append(dict(contact=identity, name=name, event=e['id'], value=value, limit=limit,
                                        status='passed' if passed else 'failed'))
                    if not passed: failures.append(identity+':'+name+':'+e['id'])
        else:
            # Transform to the GT-declared fixed support reference before hand moment comparison.
            pm = shift_moment(prediction.force[:, c], prediction.moment[:, c], prediction.reference[:, c], reference.reference[:, c])
            measure('hand_reference_moment_bwh', identity, window & contact_mask[:, c], reference.moment[:, c], pm,
                    reference.moment_valid[:, c], prediction.moment_valid[:, c] & prediction.force_valid[:, c],
                    bw*height, limits['hand_reference_moment_vector_rmse_bwh'])
    return dict(pass_numerical=not failures, failures=failures, metrics=metrics, events=events,
                visual_status='pending', acceptance_status='pending_visual' if not failures else 'failed_numerical')


def aggregate(inventory, results):
    """Every prequalified record stays in its denominator, including tool failures.

    Inventory rows contain unique segment_id, original_id, dataset, action, condition,
    eligibility and reason. Multiple aliases/splits are one original-record unit.
    """
    groups = defaultdict(dict); reasons = defaultdict(int); seen = set()
    for row in inventory:
        if row['segment_id'] in seen: raise ValueError('Duplicate segment inventory entry')
        seen.add(row['segment_id'])
        key = (row['dataset'], row['action'], row['condition'])
        original = groups[key].setdefault(row['original_id'], [])
        if row['eligibility'] != 'eligible':
            reasons[row['reason']] += 1
            original.append(None); continue
        result = results.get(row['segment_id'])
        original.append(bool(result and result.get('pass_numerical')))
    output = []
    for key, originals in sorted(groups.items()):
        qualified = {k: [v for v in values if v is not None] for k, values in originals.items()}
        qualified = {k: v for k, v in qualified.items() if v}
        total = len(qualified); passed = sum(all(v) for v in qualified.values())
        fraction = passed/total if total else None
        output.append(dict(dataset=key[0], action=key[1], condition=key[2], candidate_original_records=len(originals),
            eligible_original_records=total, passed_original_records=passed, fraction=fraction,
            numerical_group_pass=total > 0 and fraction >= protocol()['acceptance']['record_pass_fraction_per_group'],
            failed_original_ids=[k for k, v in qualified.items() if not all(v)], visual_status='pending'))
    return dict(groups=output, source_exclusions_by_segment=dict(reasons), acceptance_status='not_accepted_pending_visual')
