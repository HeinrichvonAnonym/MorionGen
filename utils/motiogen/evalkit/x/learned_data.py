"""Han source-association intervals and measured-load baseline before learned X."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .common import ROOT, save_json, sha256
from .experiment import save_contacts
from .learned_prior import features, targets, record_weights
from .solver import Contact
from .wrench import WrenchSeries


def associations(contained, activity, hints):
    """Distinct uniquely contained boards, author candidates and no unexplained load."""
    n, bodies, sensors = contained.shape
    if bodies != 2 or activity.shape != (n, sensors):
        raise ValueError('Bilateral source geometry audit required')
    result = np.full((n, 2), -1, int)
    for t in range(n):
        choices = [np.flatnonzero(contained[t, c]) for c in range(2)]
        if any(len(c) != 1 for c in choices):
            continue
        pair = [int(c[0]) for c in choices]
        if pair[0] == pair[1] or any(pair[c]+1 not in hints.get(side, []) for c, side in enumerate(['foot_l', 'foot_r'])):
            continue
        if any(activity[t, s] for s in range(sensors) if s not in pair):
            continue
        result[t] = pair
    return result


def intervals(assignment, minimum_frames=5):
    result = []
    boundaries = np.r_[0, np.flatnonzero(np.any(assignment[1:] != assignment[:-1], axis=1))+1, len(assignment)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if np.all(assignment[a] >= 0):
            result.append(dict(first_frame=int(a), last_frame=int(b-1), sensors_0based=assignment[a].tolist(),
                               samples=int(b-a), retained_for_diagnostic=bool(b-a >= minimum_frames)))
    return result


def antialias_labels(gold, times):
    """No scoring low-pass here. Moment transported to world origin first."""
    rate = 1/np.median(np.diff(gold.times))
    if not np.isclose(rate, 2000.) or not np.allclose(np.diff(times), .004, atol=1e-9, rtol=0):
        raise ValueError('Only the registered synchronous Han 2000/250 Hz clock is supported')
    if not gold.force_valid.all() or not gold.moment_valid.all():
        raise ValueError('Missing source labels require separate contiguous intervals')
    if not np.isclose(times[0], gold.times[0], atol=1e-9) or not np.isclose(times[-1], gold.times[-1], atol=1e-9):
        raise ValueError('Antialias interval endpoints must have physical sample identity')
    f = resample_poly(gold.force, 1, 8, axis=0, window=('kaiser', 5.), padtype='line')
    m = resample_poly(gold.about(np.zeros_like(gold.reference)), 1, 8, axis=0, window=('kaiser', 5.), padtype='line')
    if len(f) != len(times):
        raise ValueError('Native/optical antialias clock length mismatch')
    return f, m


def prepare(reference, row, output, *, source_layer=None):
    from .native_total_baseline import run as native_baseline
    from .opensim_io import export_loads, inverse_dynamics
    import opensim as osim
    osim.Logger.removeFileSink()
    reference, output = Path(reference), Path(output)
    if output.exists():
        raise FileExistsError('Preserve learned data preparation failures')
    output.mkdir(parents=True)
    meta = json.loads(reference.with_suffix('.json').read_text())
    audit_path = Path(row['measurement_audit'])
    audit = json.loads(audit_path.read_text())
    if meta['dataset'] != 'han' or meta['source_sha256'] != row['source_sha256'] or audit['source_sha256'] != row['source_sha256'] or sha256(reference) != meta['arrays_sha256'] or sha256(audit_path) != row['measurement_audit_sha256']:
        raise ValueError('Reference/source/audit binding changed')
    if audit['publisher_hints']['hands']:
        raise ValueError('This learned control has no hand-support representation; original remains in denominator')
    with np.load(reference) as z:
        k = {key: z[key] for key in z.files}
    with np.load(audit_path.parent/'geometry_evidence.npz') as z:
        if not np.array_equal(k['times'], z['times']) or z['body_names'].tolist() != ['foot_l', 'foot_r']:
            raise ValueError('Source physical clock or foot ordering mismatch')
        assignment = associations(z['projection_contained'], z['active_sensor_interval'], audit['publisher_hints']['feet'])
    source_receipt=None;body_gold=None
    if source_layer is None:
        windows = intervals(assignment)
    else:
        source_layer=Path(source_layer)
        source_receipt=json.loads((source_layer/'source.json').read_text())
        if source_receipt['source_sha256']!=row['source_sha256']or not source_receipt.get('diagnostic_training_eligible',False):
            raise ValueError('Source layer not released for diagnostic training; preserve unknown or quarantined labels')
        for name,key in [('native_foot_wrenches.npz','canonical_arrays_sha256'),('source_provenance.npz','source_provenance_sha256')]:
            if sha256(source_layer/name)!=source_receipt[key]:raise ValueError('Source layer changed')
        body_gold=WrenchSeries.load(source_layer/'native_foot_wrenches.npz')
        windows=source_receipt['windows']
    save_json(output/'source_windows.json', dict(windows=windows, original_id=row['original_id'],
              legacy_unassociated_frames=int(np.any(assignment < 0, axis=1).sum()),
              source_layer=str(source_layer)if source_layer is not None else None,
              formal_source_qualification=False, source_inadequacy_is_not_reference_failure=True))
    if not any(w['retained_for_diagnostic'] for w in windows):
        raise ValueError('No source-associated five-sample interval; keep unresolved original')
    native_baseline(reference, output/'native_baseline')
    native = WrenchSeries.load(output/'native_baseline/native/native_sensors.npz')
    with np.load(Path(meta['reference_ik'])/'optical_reference_audit.npz') as z:
        positions, names = z['observed'], z['names'].tolist()
        if not np.array_equal(z['times'], k['times']):
            raise ValueError('Full optical reference clock mismatch')
    n = len(k['times'])
    native_indices = np.rint((k['times']-native.times[0])*2000).astype(int)
    if not np.allclose(native.times[native_indices], k['times'], atol=1e-9, rtol=0):
        raise ValueError('Native optical sample alignment failed')
    contacts = []
    for c, side in enumerate(['l', 'r']):
        ids = [i for i, name in enumerate(names) if name.startswith(side+'_foot_')]
        if len(ids) != 8:
            raise ValueError('All eight original foot markers required')
        vertices = positions[:, ids].copy()
        vertices[:, :, 1] = 0
        active = np.zeros(n, bool)
        if body_gold is None:
            valid = assignment[:, c] >= 0
            active[valid] = native.force[native_indices[valid], assignment[valid, c], 1] > 20
        else:
            if not np.array_equal(native.times,body_gold.times):raise ValueError('Native source layer clock changed')
            valid=body_gold.force_valid[native_indices,c]
            active[valid]=body_gold.force[native_indices[valid],c,1]>20
        desc = dict(id='foot_'+side, body='calcn_'+side, kind='foot', support='source_associated_floor',
                    contact_type='unilateral_region', plane_normal=[0., 1., 0.], plane_point_m=[0., 0., 0.],
                    assignment_evidence='unique all-eight-marker board projection + author candidate + no unexplained active board',
                    state_evidence='given associated native normal-force >20 N binary only; native GT noise retained',
                    support_region_evidence='unexpanded all-eight optical foot-marker ground projection, approximate')
        contacts.append(Contact(desc, active, vertices.mean(axis=1), np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]], (n,1,1)), vertices, .8))
        if body_gold is not None:
            desc.update(support='source_native_provenance_schedule',assignment_evidence='source.json and per-native-sample measured/known-zero/unknown provenance',
                        source_layer_sha256=sha256(source_layer/'source.json'))
    selected_windows = [w for w in windows if w['retained_for_diagnostic']]
    selections = [np.arange(w['first_frame'], w['last_frame']+1) for w in selected_windows]
    selected = np.concatenate(selections)
    x, rotation, f, m, com = features(k, contacts, meta['bw_N'], meta['height_m'], selected)
    offset = 0
    labels, receipts = [], []
    for i, (w, indices) in enumerate(zip(selected_windows, selections)):
        folder = output/f'window_{i:03d}'
        folder.mkdir()
        times = k['times'][indices]
        sl = slice(offset, offset+len(indices))
        chosen = (native.times >= times[0]-1e-9) & (native.times <= times[-1]+1e-9)
        source=native if body_gold is None else body_gold
        sensors=w['sensors_0based']if body_gold is None else [0,1]
        gold = WrenchSeries(source.times[chosen], source.force[chosen][:, sensors], source.moment[chosen][:, sensors],
                            source.reference[chosen][:, sensors], source.force_valid[chosen][:, sensors], source.moment_valid[chosen][:, sensors],
                            [c.description for c in contacts], dict(source_sha256=meta['source_sha256'], formal_qualification=False)).validate()
        gold.save(folder/'gold.npz')
        current = [Contact(c.description, c.active[indices], c.reference[indices], c.basis[indices], c.vertices[indices], c.friction) for c in contacts]
        save_contacts(current, times, folder/'contacts.npz')
        af, am = antialias_labels(gold, times)
        refs = np.stack([c.reference for c in current], axis=1)
        labels.append(targets(af, am, np.zeros_like(af), refs, rotation[sl], meta['bw_N'], meta['height_m']))
        np.savez_compressed(folder/'fixed_inputs.npz', times=times, required_force=f[sl], required_moment=m[sl],
                            com=com[sl], pelvis_rotation=rotation[sl], features=x[sl])
        # Measured-load ID precedes every learned prediction. Model force-set
        # removal and no hidden filtering are provided by the existing bridge.
        _, loads = export_loads(gold, folder/'gold_loads')
        id_times, id_names, id_values = inverse_dynamics(meta['model'], reference.parent/'kinematics.mot', loads, folder/'gold_id', [times[0], times[-1]])
        if not np.isfinite(id_values).all():
            raise ValueError('Measured-load ID failed')
        receipts.append(dict(w, path=str(folder), id_finite=True, id_frames=len(id_times), id_channels=len(id_names),
                             files_sha256={name:sha256(folder/name) for name in ['gold.npz','gold.json','contacts.npz','contacts.json','fixed_inputs.npz']},
                             complete_event_status='not yet certified; boundary and source limitations retained'))
        offset += len(indices)
    weights = np.concatenate(record_weights([k['times'][i] for i in selections]))
    np.savez_compressed(output/'training_record.npz', features=x, targets=np.concatenate(labels), weights=weights)
    result = dict(status='learned_training_candidate_not_qualified', dataset='han', subject=row['subject'], action=row['action'],
                  original_id=row['original_id'], source_sha256=row['source_sha256'], reference=str(reference), reference_sha256=sha256(reference),
                  bw_N=meta['bw_N'], height_m=meta['height_m'], windows=receipts, array_sha256=sha256(output/'training_record.npz'),
                  source_original_denominator=388, formal_qualification=False, event_qualification=False,
                  training_20Hz_score_filter_applied=False, full_original_derivatives_before_slicing=True)
    if source_receipt is not None:
        result.update(source_layer=str(source_layer),source_layer_receipt_sha256=sha256(source_layer/'source.json'),
                      source_adapter='native-measured-zero-unknown-v2',source_optical_absence_used=source_receipt['optical_absence_used'])
    save_json(output/'record.json', result)
    return result


def load_record(path):
    path = Path(path)
    meta = json.loads((path/'record.json').read_text())
    if sha256(path/'training_record.npz') != meta['array_sha256']:
        raise ValueError('Training record changed')
    for window in meta['windows']:
        for name, expected in window['files_sha256'].items():
            if sha256(Path(window['path'])/name) != expected:
                raise ValueError('Registered window input changed')
    with np.load(path/'training_record.npz') as z:
        return dict(meta, **{key:z[key] for key in z.files}, path=str(path))
