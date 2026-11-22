"""Fixed-reference and given-region attribution, separate from learned predictions."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .common import save_json, sha256
from .contact_audit import measured_feasibility
from .experiment import load_contacts
from .learned_data import load_record
from .wrench import WrenchSeries


def common_force_attribution(record_path, output):
    from .force_compatibility import measured_audit
    record = load_record(record_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve common-bandwidth input diagnostics')
    output.mkdir(parents=True)
    results = []
    for i, window in enumerate(record['windows']):
        # Explicit bridge receipt for the measured-only API; not an X receipt.
        binding = output/f'measured_window_binding_{i:03d}.json'
        save_json(binding, dict(role='learned-cohort measured-load window binding, no X prediction',
                  reference_sha256=record['reference_sha256'], window={key:window[key] for key in ['first_frame','last_frame']},
                  measured_load_ID_finite=window['id_finite'], training_record_receipt_sha256=sha256(Path(record_path)/'record.json')))
        results.append(measured_audit(record['reference'], Path(window['path'])/'gold.npz', binding, output/f'window_{i:03d}'))
    result = dict(original_id=record['original_id'], subject=record['subject'], windows=results,
                  no_reference_or_load_fitting=True, formal_acceptance=False)
    save_json(output/'audit.json', result)
    return result


def audit_record(record_path, output):
    record = load_record(record_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve fixed-input attribution versions')
    output.mkdir(parents=True)
    meta = json.loads(Path(record['reference']).with_suffix('.json').read_text())
    reference_ik = Path(meta['reference_ik'])
    source = json.loads((reference_ik/'reference.json').read_text())
    model = ET.parse(meta['model'])
    with np.load(reference_ik/'optical_reference_audit.npz') as z:
        q, names = z['coordinates_rad_m'], z['coordinate_names'].tolist()
        error = z['marker_error_m']
        body = np.array([not n.startswith('head_') for n in z['names']])
    knees = []
    for side in ['l','r']:
        name = 'knee_angle_'+side
        upper = float(model.find('.//Coordinate[@name="'+name+'"]/range').text.split()[1])
        hit = abs(q[:,names.index(name)]-upper) < 1e-6
        knees.append(dict(side=side, original_upper_range_rad=upper, raw_IK_upper_bound_fraction=float(hit.mean()),
                          body_marker_rms_at_bound_m=float(np.sqrt(np.nanmean(error[hit][:,body]**2))) if hit.any() else None,
                          body_marker_rms_elsewhere_m=float(np.sqrt(np.nanmean(error[~hit][:,body]**2))) if (~hit).any() else None,
                          interpretation='Source-only ROM activity; not a unique causal attribution of force error'))
    windows = []
    for i, window in enumerate(record['windows']):
        p = Path(window['path'])
        with np.load(p/'fixed_inputs.npz') as z:
            times = z['times']
        contacts = load_contacts(p/'contacts.npz', times)
        gold = WrenchSeries.load(p/'gold.npz')
        indices = np.rint((times-gold.times[0])*2000).astype(int)
        if not np.allclose(gold.times[indices], times, atol=1e-9, rtol=0):
            raise ValueError('Source time identity failed; no phase search')
        series = WrenchSeries(times, gold.force[indices], gold.moment[indices], gold.reference[indices],
                              gold.force_valid[indices], gold.moment_valid[indices], gold.contacts).validate()
        audit, projections = measured_feasibility(series, contacts, record['bw_N'], record['height_m'])
        dest = output/f'window_{i:03d}'
        dest.mkdir()
        save_json(dest/'audit.json', audit)
        for c, projection in enumerate(projections):
            projection.save(dest/f'GT_cone_projection_{c}.npz')
        windows.append(dict(path=str(dest), contacts=audit['contacts']))
    result = dict(status='fixed_input_attribution_not_method_score', original_id=record['original_id'], subject=record['subject'],
                  reference_sha256=record['reference_sha256'], source_marker_body_rms_m=source['body_marker_rms_m'],
                  source_head_in_torso_rms_m=source['head_in_torso_marker_rms_m'], knees=knees, windows=windows,
                  native_total_baseline=json.loads((Path(record_path)/'native_baseline/native_total_baseline.json').read_text()),
                  no_reference_model_contact_or_threshold_changes=True, source_exclusion_permitted=False,
                  cone_projection_is_not_X_prediction=True, common_bandwidth_accuracy_lower_bound_claim=False)
    save_json(output/'audit.json', result)
    return result
