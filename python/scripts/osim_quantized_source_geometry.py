#!/usr/bin/env python
"""Check all Andy integer-C3D rigid-distance invariants using storage bounds."""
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
from motiogen.evalkit.alignment.quantized_geometry import frozen_pairs, assess_pairs


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    source_path = ROOT/cfg['c3d_registration']; source = json.loads(source_path.read_text())
    native_path = ROOT/cfg['native_registration']; native = json.loads(native_path.read_text())
    actors = {}
    for row in source['sources']:
        actors.setdefault(row['actor_id'], []).append(row)
    if set(actors) != {r['actor_id'] for r in native['actors']}:
        raise ValueError('Original source actor catalogs disagree')
    refs = [asset(p) for p in [config, source_path, native_path, Path(__file__),
        ROOT/'python/scripts/osim_alignment.py',
        *(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
          ('artifacts.py', 'c3d_points.py', 'quantized_geometry.py')),
        *(ROOT/p for p in cfg['primary_specifications'])]]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python', 'utils', 'config'):
            dest = snapshot/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    available = [actor for actor in actors if (ROOT/cfg['native_directory']/actor.replace('/', '_')/'result.json').exists()]
    write_new(output, {'schema': 'quantized-source-geometry-registration-v1', 'config': cfg,
        'actors': actors, 'archive': source['archive'], 'identity': refs, 'environment': environment(),
        'already_available_native_actors': available,
        'data_history': 'Existing C3D/native geometric diagnostics are development exposure. This rule is derived from format precision, never their observed residual maxima. Newly arriving native actors are evaluated with this rule frozen.',
        'preregistered_rule': {
            'integer_C3D_error': 'At most one original positive POINT:SCALE quantum per Cartesian point coordinate; includes truncation and nearest rounding, excludes saturation/corrupt writing.',
            'decimal_MVNX_error': 'At most one last written decimal quantum per local-coordinate token; includes truncation and nearest rounding.',
            'arithmetic': 'Exact rational input conversion, binary64 outward nextafter per arithmetic step; compare squared-distance intervals without square root.',
            'pass': 'Every valid frame, including signed-integer endpoints, and every uniquely-owned pair has intersecting exact-distance enclosures. Ambiguous ownership and missing pairs remain separately unresolved. An integer endpoint alone is not clipping evidence.',
            'scope': 'Necessary rigid-distance consistency with source-declared geometry; not a sufficient shared-pose proof, sensor/anatomical accuracy, full A or K permission.'},
        'K_used': False, 'A_qualified': False})
    print('registered', len(actors), 'actors', sum(map(len, actors.values())), 'original records', flush=True)


def checked(path):
    from osim_alignment import environment
    r = json.loads(path.read_text())
    if r['environment'] != environment():
        raise ValueError('Frozen numerical environment changed')
    for ref in r['identity']:
        verify_asset(ref)
    return r


def actor_run(actor, rows, native_path, archive, output, update):
    output.mkdir(parents=True, exist_ok=False)
    native_ref = asset(native_path); native = json.loads(native_path.read_text())
    if not native.get('all_record_definitions_equal'):
        report = {'actor_id': actor, 'status': 'failed_common_literal_geometry', 'native': native_ref,
                  'original_records': len(rows), 'A_qualified': False, 'K_allowed': False}
        write_new(output/'result.json', report)
        return report
    verify_asset(native['input_registration'])
    frozen = json.loads(Path(native['input_registration']['path']).read_text())
    ref = frozen['source_receipts'][frozen['calibration_records'][0]]; verify_asset(ref)
    definition = json.loads(Path(ref['path']).read_text())['definition']
    pairs = frozen_pairs(definition, rows[0]['names'])
    write_new(output/'pair_contract.json', {'actor_id': actor, 'native_source': ref,
        'pairs': pairs, 'before_C3D_observation_read': True, 'geometry_estimated_from_C3D': False})
    results = []
    for row in rows:
        raw = archive.read(row['member'])
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Original C3D changed')
        d = IntelIntegerPoints(raw)
        if d.names != row['names'] or d.frames != row['frames'] or d.rate != row['rate_hz']:
            raise ValueError('Original point/clock identity changed')
        reports, contradictions, boundary = assess_pairs(d.words[..., :3], d.valid, d.scale, pairs)
        path = output/(Path(row['member']).stem+'.json')
        mask_path = path.with_suffix('.npz')
        np.savez_compressed(mask_path, contradicted_pair_frame=np.packbits(contradictions, axis=1),
                            integer_boundary_pair_frame=np.packbits(boundary, axis=1), frame_count=d.frames,
                            pair_count=len(pairs), point_valid=np.packbits(d.valid.T, axis=1))
        unique = [x for x in reports if x['unique_ownership']]
        unique_ok = bool(unique) and all(x['status'] == 'consistent_with_serialization_bounds' for x in unique)
        result = {'actor_id': actor, 'member': row['member'], 'role': row['role'], 'frames': d.frames,
            'source_sha256': row['sha256'], 'pair_contract': asset(output/'pair_contract.json'),
            'source_POINT_SCALE_mm': d.scale, 'source_quantization_step_m': d.quantization_step_m,
            'pairs': reports, 'complete_masks': asset(mask_path), 'mask_bitorder': 'big; original zero-based frame indices',
            'all_unique_pair_intervals_consistent': unique_ok,
            'contradicted_unique_pairs': sum(x['contradicted_frames'] > 0 for x in unique),
            'contradicted_ambiguous_pair_hypotheses': sum(x['contradicted_frames'] > 0 for x in reports if not x['unique_ownership']),
            'interpretation': 'Interval intersection is a necessary condition only. No shared 3D pose, ownership selection, anatomy, measurement precision or whole A grant follows.',
            'source_admission_changed': False, 'K_used': False, 'A_qualified': False, 'K_allowed': False}
        write_new(path, result)
        results.append({'member': row['member'], 'role': row['role'], 'frames': d.frames,
                        'unique_pairs_consistent': unique_ok, 'result': asset(path)})
        update(row['member'], d.frames)
    verify_asset(native_ref)
    report = {'actor_id': actor, 'native': native_ref, 'records': results,
              'frames': sum(x['frames'] for x in results),
              'status': 'all_unique_pair_intervals_consistent' if all(x['unique_pairs_consistent'] for x in results) else 'unique_pair_inconsistency_or_unresolved',
              'A_qualified': False, 'K_allowed': False}
    write_new(output/'result.json', report)
    return report


def run(registration, output):
    r = checked(registration); verify_asset(r['archive'])
    output.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    pending = dict(r['actors']); complete = []; frames = [0]
    def update(member=None, count=0, state='checking_all_integer_source_frames'):
        frames[0] += count
        progress = {'title': 'C3D 序列化误差界与固定几何核验', 'state': state,
            'message': f'{len(complete)}/{len(r["actors"])} 位演员；{frames[0]:,} 帧；原始整数与小数逐步向外误差界',
            'completed': len(complete), 'total': len(r['actors']), 'frames': frames[0],
            'elapsed_s': time.monotonic()-start, 'A_qualified': False}
        path = output/'progress.json'; temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2)+'\n'); temporary.replace(path)
        if member:
            print(json.dumps({'member': member, 'frames': count}), flush=True)
    with zipfile.ZipFile(r['archive']['path']) as archive:
        while pending:
            advanced = False
            for actor, rows in list(pending.items()):
                path = ROOT/r['config']['native_directory']/actor.replace('/', '_')/'result.json'
                if not path.exists():
                    continue
                checked(registration)
                target = output/actor.replace('/', '_')
                result = actor_run(actor, rows, path, archive, target, update)
                complete.append({'actor_id': actor, 'status': result['status'], 'result': asset(target/'result.json')})
                del pending[actor]; advanced = True
                update()
            if not advanced:
                update(state='waiting_for_remaining_native_actors')
                if time.monotonic()-start > r['config']['maximum_wait_s']:
                    raise TimeoutError('Original native source incomplete; preserve all results')
                time.sleep(5)
    checked(registration); verify_asset(r['archive'])
    write_new(output/'index.json', {'registration': asset(registration), 'actors': complete,
        'frames': frames[0], 'elapsed_s': time.monotonic()-start, 'A_qualified': False, 'K_allowed': False})
    update(state='completed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=['register', 'run'])
    p.add_argument('--config', type=Path); p.add_argument('--registration', type=Path)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    if a.phase == 'register':
        register(a.config.resolve(), a.output.resolve())
    else:
        run(a.registration.resolve(), a.output.resolve())
