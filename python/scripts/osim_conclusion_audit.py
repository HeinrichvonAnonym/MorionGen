#!/usr/bin/env python
"""Re-audit BVH and eight baseline conversion claims without changing sources."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import NativeOSIM
from motiogen.evalkit.alignment.forensic_fk import bvh_oracle, frame_errors, origin_gauge_counterexample
from motiogen.evalkit.alignment.transforms import numerical_precision


def read(path):
    return json.loads(Path(path).read_text())


def refs(value):
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256'}:
            yield value
        else:
            for item in value.values(): yield from refs(item)
    elif isinstance(value, list):
        for item in value: yield from refs(item)


def register(config, output):
    from osim_alignment import environment
    cfg = read(config)
    paths = {config, Path(__file__), ROOT/'python/scripts/osim_alignment.py',
        ROOT/'utils/motion_retarget/bvh.py', ROOT/'utils/motion_retarget/rotations.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py', 'articulated.py', 'transforms.py', 'forensic_fk.py',
                  'humanml_actor.py', 'humanml_rotations.py', 'humanml_observations.py', 'point_sources.py'))
    checked = {}
    def capture(path):
        path = Path(path); paths.add(path)
        doc = read(path)
        for ref in refs(doc):
            if ref['path'] not in checked:
                verify_asset(ref); checked[ref['path']] = ref; paths.add(Path(ref['path']))
        return doc
    models = capture(ROOT/cfg['bvh_models']); capture(ROOT/cfg['bvh_validation'])
    source_registration = read(models['registration']['path'])
    # Historical source registrations bind old implementation versions. Preserve
    # their bytes; do not require the evolving working tree to equal old code.
    paths.add(Path(models['registration']['path']))
    for ref in source_registration['archives'].values():
        verify_asset(ref); paths.add(Path(ref['path'])); checked[ref['path']] = ref
    for row in models['actors']:
        capture(row['receipt']['path']); capture(row['mapping']['path'])
    for method, result_path in cfg['baseline_results'].items():
        d = capture(ROOT/result_path)
        capture(d['source']['path'])
        capture(Path(d['model']['path']).with_suffix('.actor.json'))
        a = capture(ROOT/cfg['actual_results_directory']/('validation_v2_'+method)/'result.json')
        capture(a['source_fixture']['path'])
    model = capture(ROOT/cfg['humanml_model']); capture(model['actor']['path']); capture(model['mapping']['path'])
    h = capture(ROOT/cfg['humanml_results'])
    for row in h['methods']: capture(row['result']['path'])
    for directory in cfg['humanml_native_directories'].values(): capture(ROOT/directory/'index.json')
    capture(ROOT/cfg['actor_pairing']); capture(ROOT/cfg['actor_pairing_config'])
    identities = [asset(p) for p in sorted(paths)]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in identities:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python', 'utils', 'config'):
            dst = snapshot/p.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dst)
    write_new(output, {'schema': 'osim-conclusion-audit-v1', 'config': cfg,
        'identity': identities, 'historical_asset_refs_verified': list(checked.values()),
        'environment': environment(), 'A_qualified': False, 'k2_0_allowed': False})
    print('registered', len(identities), 'frozen files', flush=True)


def checked(path):
    from osim_alignment import environment
    r = read(path)
    if r['environment'] != environment(): raise ValueError('Registered environment changed')
    for ref in r['identity']: verify_asset(ref)
    return r


def summary(pred, reference, precision):
    p, a = frame_errors(pred, reference)
    return {'frames': len(pred), 'position_max_m': float(p.max()), 'rotation_max_rad': float(a.max()),
            'per_part_position_max_m': p.max(0).tolist(), 'per_part_rotation_max_rad': a.max(0).tolist(),
            'passed_existing_engineering_bound': bool(np.all(p <= precision['translation_m']) and np.all(a <= precision['rotation_rad']))}


def model_policy(receipt):
    root = ET.parse(receipt['model']['path']).getroot()
    coords = root.findall('.//Coordinate')
    return {'model': receipt['model'], 'coordinate_count': len(coords),
        'locked_coordinates': [c.get('name') for c in coords if c.findtext('locked') == 'true'],
        'range_policies': sorted({c.findtext('range') for c in coords}),
        'actor_A_qualified': receipt.get('actor_A_qualified'), 'K_allowed': receipt.get('K_allowed'),
        'parameters': receipt['parameters'], 'world_up': receipt.get('world_up')}


def progress(output, phase, complete, total, message):
    p = output/'progress.json'; t = p.with_suffix('.tmp')
    t.write_text(json.dumps({'title': 'BVH 与八基线结论审计', 'state': phase,
        'completed': complete, 'total': total, 'message': message,
        'A_qualified': False, 'k2_0_allowed': False}, ensure_ascii=False, indent=2)+'\n'); t.replace(p)


def audit_bvh(r, output):
    from motion_retarget.bvh import parse_bvh
    cfg = r['config']; models = read(ROOT/cfg['bvh_models'])
    old = read(ROOT/cfg['bvh_validation']); old_by = {x['actor_id']: x for x in old['actors']}
    source = read(models['registration']['path']); spec_by = {x['actor_id']: x for x in source['actors']}
    precision = vars(numerical_precision(**source['config']['numerical_budget']))
    archives = {k: zipfile.ZipFile(v['path']) for k, v in source['archives'].items()}
    rows = []
    try:
        for built in models['actors']:
            receipt = read(built['receipt']['path']); engine = NativeOSIM(receipt); g = receipt['geometry']
            spec = spec_by[built['actor_id']]; old_result = read(old_by[built['actor_id']]['result']['path'])
            old_ids = {x['member']: x['sampled_frame_indices'] for x in old_result['recordings']}
            records = []
            for row in spec['calibration'] + spec['validation']:
                payload = archives[row['package']].read(row['member'])
                if hashlib.sha256(payload).hexdigest() != row['sha256']: raise ValueError('Raw BVH changed')
                parsed = parse_bvh(payload)
                reference, local, local_r, header_error = bvh_oracle(parsed)
                skip = int(parsed.joints[0].name == 'reference')
                if [j.name for j in parsed.joints[skip:]] != g['names']: raise ValueError('Source/model node correspondence changed')
                ids = np.arange(parsed.frame_count)
                unused = np.setdiff1d(ids, old_ids.get(row['member'], []))
                pool = unused if len(unused) else ids
                rng = np.random.default_rng(int(row['sha256'][:16], 16))
                selected = np.sort(rng.choice(pool, min(len(pool), cfg['bvh_frames_per_recording']), replace=False))
                geometry = local[:, skip:].copy(); geometry[:, 0] = 0
                gap = np.linalg.norm(geometry-np.asarray(g['offsets_m']), axis=-1)
                rotations = local_r[selected, skip:].copy()
                rotations[:, 0] = reference[selected, skip, :3, :3]
                angles = np.empty((len(selected), len(g['names']), 3))
                for i, order in enumerate(g['intrinsic_orders']):
                    angles[:, i] = Rotation.from_matrix(rotations[:, i]).as_euler(order)
                predicted = engine.evaluate(angles, reference[selected, skip, :3, 3])
                check = summary(predicted, reference[selected, skip:], precision)
                records.append({'member': row['member'], 'raw_sha256': row['sha256'],
                    'all_source_frames': parsed.frame_count, 'audit_frame_indices': selected.tolist(),
                    'not_previously_sampled_frames': int(np.count_nonzero(~np.isin(selected, old_ids.get(row['member'], [])))),
                    'maximum_local_geometry_error_m': float(gap.max()),
                    'all_frame_geometry_passed': bool(np.all(gap <= precision['translation_m'])),
                    'nonroot_translation_vs_header_max_m': header_error, **check})
            result = {'actor_id': built['actor_id'], 'source_model_mapping': read(built['mapping']['path']),
                'records': records, 'source_records': len(records), 'source_frames': sum(x['all_source_frames'] for x in records),
                'audit_FK_frames': sum(x['frames'] for x in records), 'precision': precision,
                'policy': model_policy(receipt),
                'numerical_conversion_reproduced': all(x['passed_existing_engineering_bound'] and x['all_frame_geometry_passed'] for x in records),
                'common_target_actor_transform_qualified': False,
                'scope': 'Existing source-derived OSIM only. Raw Euler arithmetic is independent of the old reference FK. Parser and registered dialect are shared; no independent exporter semantics or anatomical qualification.'}
            path = output/(built['actor_id'].replace('/', '__')+'.json'); write_new(path, result)
            rows.append({'actor_id': built['actor_id'], 'result': asset(path), 'passed': result['numerical_conversion_reproduced'],
                'records': len(records), 'frames': result['source_frames'], 'FK_frames': result['audit_FK_frames'],
                'position_max_m': max(x['position_max_m'] for x in records),
                'rotation_max_rad': max(x['rotation_max_rad'] for x in records)})
            progress(output, 'bvh', len(rows), len(models['actors']), built['actor_id']+' 原始算术复核完成')
            print(json.dumps(rows[-1]), flush=True)
    finally:
        for archive in archives.values(): archive.close()
    return rows


def audit_baselines(r, output):
    cfg = r['config']; rows = []
    for method, path in cfg['baseline_results'].items():
        d = read(ROOT/path); actor = read(Path(d['model']['path']).with_suffix('.actor.json'))
        engine = NativeOSIM(actor); checks = []
        actual = read(ROOT/cfg['actual_results_directory']/('validation_v2_'+method)/'result.json')
        for role, receipt_ref, old_precision in (
            ('known', d['source'], d['native_asset_kinematics']['precision']),
            ('actual', actual['source_fixture'], actual['native_to_frozen_osim']['precision'])):
            receipt = read(receipt_ref['path'])
            with np.load(receipt['fixture']['path']) as z:
                pred = engine.evaluate(z['angles_rad'], z['root_m'])
                reference = np.broadcast_to(np.eye(4), pred.shape).copy()
                reference[..., :3, 3] = z['positions_m'] if role == 'known' else z['native_positions_m']
                reference[..., :3, :3] = z['rotations'] if role == 'known' else z['native_rotations']
                check = summary(pred, reference, old_precision)
                if role == 'actual':
                    ids = z['point_indices']
                    reference_points = np.take(reference[..., :3, 3], ids, axis=1)
                    discrepancy = np.linalg.norm(z['positions_m']-reference_points, axis=-1)
                    check['original_output_points_vs_pose_FK_max_m'] = float(discrepancy.max())
                bad = pred.copy(); bad[:, -1, 0, 3] += .01
                check['one_cm_wrong_body_origin_detected'] = not summary(bad, reference, old_precision)['passed_existing_engineering_bound']
                check.update(role=role, fixture=receipt['fixture'], precision=old_precision)
                checks.append(check)
        result = {'method': method, 'source_mapping': d['mapping'], 'policy': model_policy(actor),
            'checks': checks, 'numerical_conversion_reproduced': all(x['passed_existing_engineering_bound'] for x in checks),
            'common_target_actor_transform_qualified': False,
            'scope': 'Replayed all immutable known/actual SDK fixtures in existing OpenSim. Native SDK assets and fixture identities checked, SDK execution not independently repeated.'}
        path = output/(method+'.json'); write_new(path, result)
        rows.append({'method': method, 'result': asset(path), 'passed': result['numerical_conversion_reproduced'],
            'frames': sum(x['frames'] for x in checks), 'position_max_m': max(x['position_max_m'] for x in checks),
            'rotation_max_rad': max(x['rotation_max_rad'] for x in checks)})
        progress(output, 'baselines', len(rows), 8, method+' 冻结模型回放复核完成'); print(json.dumps(rows[-1]), flush=True)
    return rows


def audit_humanml(r, output):
    from motiogen.evalkit.alignment.humanml_actor import coordinates
    cfg = r['config']; m = read(ROOT/cfg['humanml_model']); actor = read(m['actor']['path'])
    old_index = read(ROOT/cfg['humanml_results']); registration = read(m['registration']['path'])
    engine = NativeOSIM(actor); rows = []
    for method, directory in cfg['humanml_native_directories'].items():
        index = read(ROOT/directory/'index.json'); results = []
        old = read(next(x['result']['path'] for x in old_index['methods'] if x['method'] == method))
        prior = {x['id']: x for x in old['rows']}
        for row in index['rows']:
            with np.load(row['fixture']['path']) as z:
                angles, root, _ = coordinates(z['features'], registration['config']['chains'])
                p = engine.evaluate(angles, root)[..., :3, 3]
                numeric = float(np.linalg.norm(p-z['native_rotation_fk'], axis=-1).max())
                input_gap = float(np.linalg.norm(p-z['native_ric'], axis=-1).max())
            results.append({'id': row['id'], 'role': row['role'], 'frames': row['frames'],
                'native_rotation_FK_discrepancy_m': numeric,
                'RIC_position_channel_discrepancy_m': input_gap,
                'old_fixed_shape_consistency': prior[row['id']]['source_fixed_shape_numerically_consistent'],
                'old_native_FK_discrepancy_m': prior[row['id']]['OSIM_vs_native_HumanML_FK_max_m']})
        result = {'method': method, 'rows': results, 'policy': model_policy(actor),
            'source_mapping': read(m['mapping']['path']),
            'scope': 'Operator replay and distinct output channels. Tiny rotation-FK transport error does not qualify the RIC point observations as an exact common-body transform.',
            'common_target_actor_transform_qualified': False, 'A_qualified': False}
        path = output/(method+'.json'); write_new(path, result)
        rows.append({'method': method, 'result': asset(path), 'frames': sum(x['frames'] for x in results),
            'position_operator_max_m': max(x['native_rotation_FK_discrepancy_m'] for x in results),
            'RIC_position_discrepancy_max_m': max(x['RIC_position_channel_discrepancy_m'] for x in results)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def run(registration, output, phase):
    import opensim as osim
    osim.Logger.setLevelString('error')
    r = checked(registration); output.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    if phase == 'bvh': rows = audit_bvh(r, output)
    else:
        rows = audit_baselines(r, output) + audit_humanml(r, output)
        pair = read(ROOT/r['config']['actor_pairing'])
        pair_cfg = read(ROOT/r['config']['actor_pairing_config'])
        write_new(output/'correspondence_scope.json', {'source_pairing': asset(ROOT/r['config']['actor_pairing']),
            'pair_count': len(pair['rows']),
            'conditional_joint_origin_mismatches': sum(x['fixed_joint_centre_congruence_refuted'] for x in pair['rows']),
            'unconditional_transform_impossibility_proved': False,
            'semantic_correspondence_evidence_in_config': [k for k in pair_cfg if 'evidence' in k or 'semantic' in k],
            'counterexample': origin_gauge_counterexample(),
            'scope': 'The source-origin length values may be correct, but general mapping impossibility does not follow without physical-point correspondence. No actor identity or new mapping is granted.'})
    checked(registration)
    write_new(output/'index.json', {'registration': asset(registration), 'phase': phase,
        'rows': rows, 'elapsed_s': time.monotonic()-start, 'A_qualified': False, 'k2_0_allowed': False})
    progress(output, 'completed', len(rows), len(rows), phase+' 审计完成；完整 A 未获资格')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=['register', 'bvh', 'baselines'])
    p.add_argument('--config', type=Path); p.add_argument('--registration', type=Path)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    if a.phase == 'register': register(a.config.resolve(), a.output.resolve())
    else: run(a.registration.resolve(), a.output.resolve(), a.phase)
