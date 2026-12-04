"""Source-quality admission, separate from alignment qualification.

No source is repaired here. Every original file remains in the decision ledger.
The geometry comparison uses all declared non-scene nodes, including fingers.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import numpy as np


def admit_quality_records(records, maximum_tail_fraction):
    """Apply the same whole-motion/whole-actor tail policy to explicit defects.

    The source-specific detector must independently justify each boolean. A
    missing A certificate or an unknown measurement bound is not such a defect.
    """
    if not 0<=maximum_tail_fraction<.5:raise ValueError('Invalid frozen tail fraction')
    groups=defaultdict(list);seen=set()
    for row in records:
        key=row['source_id']
        if key in seen:raise ValueError('Duplicate original source identity')
        seen.add(key)
        if not row.get('actor_id') or type(row.get('source_quality_passed')) is not bool:
            raise ValueError('Explicit actor and independent source-quality result required')
        groups[row['actor_id']].append(row)
    if not groups:raise ValueError('An empty source roster cannot pass admission')
    actors=[];ledger=[]
    for actor,rows in sorted(groups.items()):
        failures=sum(not r['source_quality_passed'] for r in rows);excluded=failures/len(rows)>maximum_tail_fraction
        actors.append({'actor_id':actor,'original_records':len(rows),'defective_records':failures,
                       'defective_fraction':failures/len(rows),'decision':'exclude' if excluded else 'admit',
                       'accepted_records':0 if excluded else len(rows)-failures})
        for row in rows:
            keep=not excluded and row['source_quality_passed']
            ledger.append(dict(row,decision='admit' if keep else 'exclude',
                reason='widespread_source_correspondence_defect' if excluded else 'source_correspondence_defect' if not keep else 'no_registered_source_defect'))
    return {'actors':actors,'records':ledger,'qualification':'source_quality_admission_only','A_passed':False,'k2_0_allowed':False}


def actor_label(package, member):
    parts = Path(member).parts
    if package == 'LAB':
        return package + '/' + parts[1]
    if package == 'Television_AssemblyPackaging':
        return package + '/' + parts[1] + '/' + parts[2]
    match = re.search(r'S(\d+)[GP]\d', Path(member).stem)
    if not match:
        raise ValueError('Unresolved source actor: ' + member)
    return package + '/S' + match[1]


def _shape(row):
    parts = sorted(row['part_checks'], key=lambda p: p['name'])
    return (tuple((p['name'], p['parent']) for p in parts),
            np.array([p['first_effective_translation_m'] for p in parts], float))


def admit(records, policy):
    """Choose the largest coherent declaration, then apply the frozen tail policy.

    The representative is an original source, never a K result. Acceptance here
    means eligible for subsequent A tests, not A qualified or anatomical truth.
    Missing files count against the original actor denominator.
    """
    bound = policy['fixed_translation_bound_m']
    fraction = policy['maximum_tail_fraction']
    if not np.isfinite(bound) or bound <= 0 or not 0 <= fraction < .5:
        raise ValueError('Invalid frozen admission policy')
    groups = defaultdict(list)
    seen = set()
    for original in records:
        row = dict(original)
        key = (row['package'], row['member'])
        if key in seen:
            raise ValueError('Duplicate raw source identity')
        seen.add(key)
        row['actor_id'] = actor_label(*key)
        groups[row['actor_id']].append(row)
    forced = set(policy.get('excluded_actors', []))
    if not forced <= groups.keys():
        raise ValueError('Explicit actor exclusion does not exist in the source roster')
    actors, ledger = [], []
    for actor, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r['member'])
        valid = [r for r in rows if r['source_encoding_valid'] and
                 r['maximum_non_scene_translation_drift_m'] <= bound and
                 (not policy.get('require_scene_domain') or r.get('scene_domain_passed') is True)]
        shapes = [_shape(r) for r in valid]
        support = []
        for topology, values in shapes:
            support.append([i for i, (t, v) in enumerate(shapes)
                            if t == topology and np.all(np.linalg.norm(v - values, axis=-1) <= bound)])
        best = max(range(len(valid)), key=lambda i: len(support[i])) if valid else None
        supported = {valid[i]['member'] for i in support[best]} if best is not None else set()
        bad_fraction = (len(rows) - len(supported)) / len(rows)
        actor_excluded = actor in forced or bad_fraction > fraction
        actor_reason = ('reviewed_widespread_geometry_conflict' if actor in forced else
                        'widespread_source_inconsistency_or_missing_data' if actor_excluded else
                        'retained_with_explicit_tail_exclusions')
        representative = valid[best] if best is not None else None
        accepted = []
        for r in rows:
            if not r['source_encoding_valid']:
                quality = 'unreadable_source'
            elif r['maximum_non_scene_translation_drift_m'] > bound:
                quality = 'nonconstant_local_geometry'
            elif policy.get('require_scene_domain') and r.get('scene_domain_passed') is not True:
                quality = 'source_scene_outside_registered_numerical_domain'
            elif r['member'] not in supported:
                quality = 'different_fixed_geometry_or_topology'
            else:
                quality = 'coherent_dominant_source_definition'
            keep = not actor_excluded and r['member'] in supported
            out = {k: r[k] for k in ('actor_id', 'package', 'member', 'sha256', 'bytes')}
            out.update(frames=r.get('frames', 0), decision='admit' if keep else 'exclude',
                       quality=quality, reason=actor_reason if actor_excluded else quality)
            for k in ('scene_domain_passed','world_position_norm_upper_bound_m','maximum_abs_scene_translation_m',
                      'coordinate_domain_m','world_up_axis','scene_recentered'):
                if k in r:out[k]=r[k]
            if r['source_encoding_valid'] and representative is not None:
                t, v = _shape(r); rt, rv = shapes[best]
                out['same_topology_as_representative'] = t == rt
                if t == rt:
                    errors = np.linalg.norm(v - rv, axis=-1)
                    out['maximum_local_vector_difference_m'] = float(errors.max())
                    out['worst_part'] = t[int(errors.argmax())][0]
            ledger.append(out)
            if keep:
                accepted.append(out)
        actors.append({'actor_id': actor, 'decision': 'exclude' if actor_excluded else 'admit',
                       'reason': actor_reason, 'original_files': len(rows),
                       'source_inconsistent_or_missing_files': len(rows) - len(supported),
                       'source_inconsistent_or_missing_fraction': bad_fraction,
                       'accepted_files': len(accepted), 'accepted_frames': sum(r['frames'] for r in accepted),
                       'representative': None if representative is None else
                       {k: representative[k] for k in ('member', 'sha256')},
                       'anatomical_truth_claim': False})
    counts = {'original_files': len(ledger), 'original_known_frames': sum(r['frames'] for r in ledger)}
    for decision in ('admit', 'exclude'):
        subset = [r for r in ledger if r['decision'] == decision]
        counts[decision + '_files'] = len(subset)
        counts[decision + '_known_frames'] = sum(r['frames'] for r in subset)
    return {'schema': 'osim-source-admission-v1', 'policy': policy, 'actors': actors,
            'records': ledger, 'counts': counts, 'qualification': 'source_admission_only',
            'A_passed': False, 'k2_0_allowed': False}
