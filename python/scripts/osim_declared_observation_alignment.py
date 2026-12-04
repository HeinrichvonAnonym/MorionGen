#!/usr/bin/env python
"""Verify published local marker observations without any pose fitting."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'utils'), str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.declared_observations import (
    marker_attachments, observation_coverage, observe_attached_points, point_arithmetic_bound)
from motiogen.evalkit.alignment.provided_motion import read_coordinates
from motiogen.evalkit.alignment.transforms import numerical_precision


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    paths = [ROOT/cfg[k] for k in ('provided_registration', 'native_index', 'optical_registration')]
    provided, native, optical = [json.loads(p.read_text()) for p in paths]
    if native['registration'] != asset(paths[0]):
        raise ValueError('Independent source FK identity changed')
    if not ({o['actor_id'] for o in provided['objects']} == {o['actor_id'] for o in native['actors']}
            == {o['actor_id'] for o in optical['actors']}):
        raise ValueError('Source actor rosters differ')
    identities = [asset(config), *map(asset, paths)]; actors = []
    for obj in provided['objects']:
        verify_asset(obj['model'])
        fixtures = next(a for a in native['actors'] if a['actor_id'] == obj['actor_id'])
        observations = next(a for a in optical['actors'] if a['actor_id'] == obj['actor_id'])
        if fixtures['model'] != obj['model'] or observations['provided_model'] != obj['model']:
            raise ValueError('Wrong actor model binding')
        if fixtures['complete_reference_bodies'] != obj['bodies']:
            raise ValueError('Incomplete independent source FK body roster')
        attachments = marker_attachments(Path(obj['model']['path']).read_bytes())
        records = []
        for role in ('calibration', 'validation'):
            for record in observations[role]:
                records.append({'recording_id': record['recording_id'], 'sha256': record['sha256'],
                                'role': role, 'coverage': observation_coverage(attachments, record['source_marker_names'])})
        motions = []
        for motion in obj['motions']:
            match = next(f for f in fixtures['motions'] if f['source'] == motion['source'])
            if match['frames'] != motion['frames']:
                raise ValueError('Full original frame coverage required')
            for ref in (match['fixture'], match['source']): verify_asset(ref)
            identities.extend([match['fixture'], match['source']]); motions.append(match)
        identities.append(obj['model'])
        actors.append({'actor_id': obj['actor_id'], 'model': obj['model'], 'bodies': obj['bodies'],
                       'motion_types': obj['motion_types'], 'motions': motions, 'attachments': attachments,
                       'optical_records': records})
    code = [Path(__file__), ROOT/'python/scripts/osim_alignment.py', ROOT/'utils/motiogen/evalkit/k/constraints.py']
    code.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                ('artifacts.py', 'declared_observations.py', 'observation_mapping.py',
                 'articulated.py', 'transforms.py', 'provided_motion.py', 'native.py'))
    identities.extend(asset(p) for p in code)
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in identities:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils', 'python', 'config'):
            target = snapshot/p.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    write_new(output, {'config': cfg, 'actors': actors, 'identity': identities, 'environment': environment(),
                       'upstream_FK_budget': provided['config']['numerical_budget'],
                       'reference_origin': cfg['reference_independence'], 'K_used': False,
                       'A_qualified': False, 'k2_0_allowed': False})


def actor_check(obj, cfg, fk_budget, directory):
    import opensim as osim
    from motiogen.evalkit.k.constraints import couplers, synchronize
    from motiogen.evalkit.alignment.native import _transforms
    osim.Logger.setLevelString('error')
    model = osim.Model(obj['model']['path']); state = model.initSystem()
    coords = model.getCoordinateSet(); coupling = couplers(model, state)
    bodies = {name: model.getBodySet().get(name) for name in obj['bodies']}
    marker_set = model.getMarkerSet(); attachments = obj['attachments']; names = list(attachments)
    if {marker_set.get(i).getName() for i in range(marker_set.getSize())} != set(names):
        raise ValueError('Native marker set differs from original declaration')
    for name, attachment in attachments.items():
        marker = marker_set.get(name)
        if (marker.getParentFrame().getName() != attachment['body'] or
                not np.array_equal([marker.get_location().get(i) for i in range(3)], attachment['local_m'])):
            raise ValueError('Native local attachment changed: '+name)
    precision = numerical_precision(**fk_budget)
    local_norm = np.array([np.linalg.norm(a['local_m']) for a in attachments.values()])
    fk_point_bound = precision.translation_m + 2*np.sin(precision.rotation_rad/2)*local_norm
    rows = []
    for motion in obj['motions']:
        table = read_coordinates(Path(motion['source']['path']).read_text(), obj['motion_types'])
        with np.load(motion['fixture']['path']) as z:
            independent = z['source_coordinate_frames']; ids = z['indices']
        if not np.array_equal(ids, np.arange(len(table['times']))) or len(ids) != motion['frames']:
            raise ValueError('Full original source clock required')
        original_points = np.empty((len(ids), len(names), 3)); body_frames = np.empty_like(independent)
        for index, q in enumerate(table['coordinates']):
            for name, value in zip(table['names'], q): coords.get(name).setValue(state, float(value), False)
            synchronize(state, coupling); model.realizePosition(state)
            body_frames[index] = _transforms(bodies, state)
            for j, name in enumerate(names):
                point = marker_set.get(name).getLocationInGround(state)
                original_points[index, j] = [point.get(k) for k in range(3)]
        projected = observe_attached_points(body_frames, obj['bodies'], attachments)
        bound = point_arithmetic_bound(body_frames, obj['bodies'], attachments)
        error = abs(projected-original_points)
        direct_passed = bool(np.all(error <= bound))
        independent_points = observe_attached_points(independent, obj['bodies'], attachments)
        independent_error = np.linalg.norm(independent_points-original_points, axis=-1)
        independent_bound = fk_point_bound + np.linalg.norm(bound, axis=-1)
        independent_passed = bool(np.all(independent_error <= independent_bound))
        # Fixed, predeclared negative controls test the observation operator;
        # none of these changes reach the actor asset or experimental output.
        wrong = {name: dict(value, local_m=[0., 0., 0.]) for name, value in attachments.items()}
        wrong_origin = observe_attached_points(body_frames, obj['bodies'], wrong)
        changed = {name: dict(value, local_m=(np.asarray(value['local_m']) + [cfg['negative_local_displacement_m'], 0, 0]).tolist())
                   for name, value in attachments.items()}
        wrong_local = observe_attached_points(body_frames, obj['bodies'], changed)
        faults = {'point_replaced_by_body_origin_detected': bool(np.any(abs(wrong_origin-original_points) > bound)),
                  'fixed_local_translation_fault_detected': bool(np.any(abs(wrong_local-original_points) > bound))}
        rows.append({'source': motion['source'], 'fixture': motion['fixture'], 'frames': len(ids),
                     'point_checks': int(len(ids)*len(names)), 'direct_attachment_passed': direct_passed,
                     'direct_attachment_max_m': float(np.linalg.norm(error, axis=-1).max()),
                     'independent_FK_diagnostic_passed': independent_passed,
                     'independent_FK_point_max_m': float(independent_error.max()),
                     'per_marker_max_m': dict(zip(names, map(float, independent_error.max(axis=0)))),
                     'negative_controls': faults})
    result = {'actor_id': obj['actor_id'], 'model': obj['model'], 'attachments': attachments,
              'optical_records': obj['optical_records'], 'motions': rows,
              'direct_attachment_passed': all(r['direct_attachment_passed'] for r in rows),
              'independent_FK_diagnostic_passed': all(r['independent_FK_diagnostic_passed'] for r in rows),
              'negative_controls_passed': all(all(r['negative_controls'].values()) for r in rows),
              'precision_policy': cfg['precision_policy'], 'reference_independence': cfg['reference_independence'],
              'measurement_uncertainty_bound': None, 'K_used': False, 'A_qualified': False, 'k2_0_allowed': False}
    path = Path(directory)/(obj['actor_id'].replace('/', '_')+'.json'); write_new(path, result)
    return {'actor_id': obj['actor_id'], 'result': asset(path), 'records': len(rows),
            'frames': sum(r['frames'] for r in rows), 'markers': len(names),
            'point_max_m': max(r['independent_FK_point_max_m'] for r in rows),
            'direct_attachment_passed': result['direct_attachment_passed'],
            'independent_FK_diagnostic_passed': result['independent_FK_diagnostic_passed'],
            'negative_controls_passed': result['negative_controls_passed']}


def run(registration, output):
    from osim_alignment import environment
    r = json.loads(registration.read_text())
    if environment() != r['environment']: raise ValueError('Registered OpenSim environment changed')
    for ref in r['identity']: verify_asset(ref)
    output.mkdir(parents=True, exist_ok=False); started = time.monotonic(); rows = []
    with ProcessPoolExecutor(max_workers=r['config']['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = [pool.submit(actor_check, obj, r['config'], r['upstream_FK_budget'], str(output)) for obj in r['actors']]
        for future in as_completed(pending):
            row = future.result(); rows.append(row); print(json.dumps(row), flush=True)
            p = output/'progress.tmp';p.write_text(json.dumps({'title': 'OpenCap 原始局部观测映射全帧核验',
                'state': 'running', 'completed': len(rows), 'total': len(r['actors']),
                'frames': sum(v['frames'] for v in rows), 'elapsed_s': time.monotonic()-started,
                'A_qualified': False}, ensure_ascii=False, indent=2)+'\n');p.replace(output/'progress.json')
    for ref in r['identity']: verify_asset(ref)
    write_new(output/'index.json', {'registration': asset(registration), 'actors': rows,
        'elapsed_s': time.monotonic()-started, 'K_used': False, 'A_qualified': False, 'k2_0_allowed': False})
    progress = json.loads((output/'progress.json').read_text());progress['state'] = 'completed'
    (output/'progress.json').write_text(json.dumps(progress, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['register', 'run']); parser.add_argument('--config', type=Path)
    parser.add_argument('--registration', type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.phase == 'register': register(args.config.resolve(), args.output.resolve())
    else: run(args.registration.resolve(), args.output.resolve())
