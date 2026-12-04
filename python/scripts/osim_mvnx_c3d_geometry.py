#!/usr/bin/env python
"""Audit all original virtual C3D points against shared native MVNX geometry."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.c3d_points import IntelIntegerPoints
from motiogen.evalkit.alignment.mvnx_kinematics import rotations_wxyz
from motiogen.evalkit.alignment.native_point_mapping import source_bindings, inspect_group, transform_difference


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    c3d = ROOT/cfg['c3d_registration']; native = ROOT/cfg['native_registration']
    source = json.loads(c3d.read_text()); registration = json.loads(native.read_text())
    grouped = {}
    for row in source['sources']:
        grouped.setdefault(row['actor_id'], []).append(row)
    if set(grouped) != {a['actor_id'] for a in registration['actors']}:
        raise ValueError('Native and C3D original actor rosters disagree')
    verify_asset(source['archive'])
    paths = [config, c3d, native, Path(__file__), ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py', 'c3d_points.py', 'mvnx_kinematics.py', 'native_point_mapping.py', 'marker_clusters.py'))
    refs = [asset(p) for p in paths]
    snap = output.with_name(output.stem+'_implementation'); snap.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config', 'python', 'utils'):
            dest = snap/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    write_new(output, {'config': cfg, 'actors': grouped, 'identity': refs, 'archive': source['archive'],
                       'environment': environment(), 'A_qualified': False, 'K_allowed': False})


def checked(path):
    from osim_alignment import environment
    r = json.loads(path.read_text())
    if environment() != r['environment']:
        raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:
        verify_asset(ref)
    return r


def rigid_inverse(t):
    r = np.swapaxes(t[:, :3, :3], -1, -2)
    result = np.broadcast_to(np.eye(4), t.shape).copy()
    result[:, :3, :3] = r
    result[:, :3, 3] = -np.einsum('tij,tj->ti', r, t[:, :3, 3])
    return result


def actor_run(actor, rows, native_path, archive, output, update):
    output.mkdir(parents=True, exist_ok=False)
    native_ref = asset(native_path); native = json.loads(native_path.read_text())
    if not native.get('all_record_definitions_equal'):
        report = {'actor_id': actor, 'native': native_ref,
                  'status': 'no_common_literal_source_geometry', 'source_record_count': len(rows),
                  'A_qualified': False, 'K_allowed': False}
        write_new(output/'result.json', report)
        return report
    verify_asset(native['input_registration'])
    frozen = json.loads(Path(native['input_registration']['path']).read_text())
    source_ref = frozen['source_receipts'][frozen['calibration_records'][0]]
    verify_asset(source_ref); source = json.loads(Path(source_ref['path']).read_text())
    definition = source['definition']; binding = source_bindings(definition, rows[0]['names'])
    write_new(output/'frozen_mapping.json', {'actor_id': actor, 'reference': source_ref, 'native': native_ref,
        'C3D_sources': rows, 'mapping': binding, 'before_reading_C3D_observations': True,
        'geometry_fitted': False, 'A_qualified': False, 'K_allowed': False})
    results = []
    for row in rows:
        raw = archive.read(row['member'])
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Original C3D bytes changed')
        d = IntelIntegerPoints(raw)
        if d.names != row['names'] or d.frames != row['frames'] or d.rate != row['rate_hz'] or d.first != 1:
            raise ValueError('C3D point or clock identity differs')
        if d.parameters['POINT:X_SCREEN'].strings() != ['-Y'] or d.parameters['POINT:Y_SCREEN'].strings() != ['+Z']:
            raise ValueError('Unexpected original source axes')
        native_name = Path(row['member']).name.replace('.c3d', '.mvnx')
        receipt_ref = frozen['source_receipts'][native_name]; state_ref = frozen['source_states'][native_name]
        verify_asset(receipt_ref); verify_asset(state_ref)
        with np.load(state_ref['path']) as z:
            q = z['q_wxyz']; p = z['p_m']; indices = z['indices']
        if len(p) != d.frames or not np.array_equal(indices, np.arange(d.frames)):
            raise ValueError('Paired original native frame identity differs')
        native_T = np.broadcast_to(np.eye(4), (len(p), len(definition['segments']), 4, 4)).copy()
        native_T[:, :, :3, :3] = rotations_wxyz(q); native_T[:, :, :3, 3] = p
        points = d.points.copy(); points[~d.valid] = np.nan
        groups = {}; frames = {}
        for name, group in binding['groups'].items():
            report, frame = inspect_group(points[:, [d.names.index(n) for n in group['names']]], group)
            groups[name] = report
            if frame is not None:
                frames[name] = frame
        names = definition['tree']['names']; comparisons = {}
        for name, frame in frames.items():
            i = names.index(name)
            comparisons[name] = {'original_world': transform_difference(frame, native_T[:, i])}
            if 'Pelvis' in frames:
                # A relative-body invariant, not an accepted per-frame world correction.
                comparisons[name]['relative_to_own_pelvis'] = transform_difference(
                    rigid_inverse(frames['Pelvis'])@frame,
                    rigid_inverse(native_T[:, names.index('Pelvis')])@native_T[:, i])
        path = output/(Path(row['member']).stem+'.json')
        result = {'actor_id': actor, 'member': row['member'], 'frames': d.frames, 'role': row['role'],
            'c3d_sha256': row['sha256'], 'native_source': receipt_ref, 'native_states': state_ref,
            'fixed_mapping': asset(output/'frozen_mapping.json'), 'groups': groups,
            'cross_format_pose_diagnostics': comparisons, 'source_quantization_step_m': d.quantization_step_m,
            'quantization_promoted_to_measurement_accuracy': False, 'clock_warp_or_world_fit_used': False,
            'source_admission_changed': False, 'A_qualified': False, 'K_allowed': False, 'K_used': False}
        write_new(path, result)
        results.append({'member': row['member'], 'role': row['role'], 'frames': d.frames, 'result': asset(path)})
        update(row['member'], d.frames)
    verify_asset(native_ref)
    report = {'actor_id': actor, 'native': native_ref, 'fixed_mapping': asset(output/'frozen_mapping.json'),
              'records': results, 'frames': sum(r['frames'] for r in results), 'status': 'geometry_diagnostics_complete',
              'A_qualified': False, 'K_allowed': False, 'K_used': False}
    write_new(output/'result.json', report)
    return report


def run(registration, output):
    r = checked(registration); verify_asset(r['archive']); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); pending = dict(r['actors']); complete = []; frames = [0]
    def update(member=None, count=0, state='checking_source_geometry'):
        frames[0] += count
        report = {'title': 'Andy C3D 对原生固定几何核验', 'state': state,
            'message': f'{len(complete)}/{len(r["actors"])} 位演员；{frames[0]:,} 帧；无 K、无逐动作体型拟合',
            'actors': len(complete), 'frames': frames[0], 'elapsed_s': time.monotonic()-started,
            'A_qualified': False}
        path = output/'progress.json'; tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)
        if member:
            print(json.dumps({'member': member, 'frames': count}), flush=True)
    with zipfile.ZipFile(r['archive']['path']) as archive:
        while pending:
            processed = False
            for actor, rows in list(pending.items()):
                native_path = ROOT/r['config']['native_directory']/actor.replace('/', '_')/'result.json'
                if not native_path.exists():
                    continue
                checked(registration)
                path = output/actor.replace('/', '_')
                actor_run(actor, rows, native_path, archive, path, update)
                complete.append({'actor_id': actor, 'result': asset(path/'result.json')})
                del pending[actor]; processed = True
            if not processed:
                update(state='waiting_for_complete_native_actor')
                if time.monotonic()-started > r['config']['maximum_source_wait_s']:
                    raise TimeoutError('Incomplete original native sources; keep all completed diagnostics')
                time.sleep(5)
    checked(registration); verify_asset(r['archive'])
    write_new(output/'index.json', {'registration': asset(registration), 'actors': complete,
        'frames': frames[0], 'elapsed_s': time.monotonic()-started, 'A_qualified': False, 'K_allowed': False})
    update(state='completed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=['register', 'run', 'infer-ownership'])
    p.add_argument('--config', type=Path); p.add_argument('--registration', type=Path)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    if a.phase == 'register':
        register(a.config.resolve(), a.output.resolve())
    elif a.phase == 'run':
        run(a.registration.resolve(), a.output.resolve())
    else:
        from motiogen.evalkit.alignment.point_ownership import run as infer_ownership
        infer_ownership(a.config.resolve(), a.output.resolve(), ROOT)
