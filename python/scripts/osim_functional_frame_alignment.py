#!/usr/bin/env python
"""Calibrate source-to-OSIM body offsets and validate frozen actors on full records."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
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
from motiogen.evalkit.alignment.articulated import compile_osim, NativeOSIM
from motiogen.evalkit.alignment.joint_calibration import joint_centres
from motiogen.evalkit.alignment.mvnx_kinematics import (
    rotations_wxyz, source_coordinates, fixed_joint_prediction, vector_summary)
from motiogen.evalkit.alignment.observation_mapping import rebase_joint_tree, source_frames_from_target
from motiogen.evalkit.alignment.transforms import numerical_precision


def progress(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    index_path = ROOT/cfg['corpus_index']; index = json.loads(index_path.read_text())
    if not index['complete_original_decode']:
        raise ValueError('Complete source inventory and publisher archive verification required')
    grouped = {}; refs = [asset(config), asset(index_path), index['registration'], index['publisher_archive_verification']]
    for row in index['records']:
        verify_asset(row['result']); verify_asset(row['states'])
        record = json.loads(Path(row['result']['path']).read_text())
        if (record['actor_id'] != row['actor_id'] or record['member'] != row['member']
                or record['frames'] != row['frames'] or record['states'] != row['states']):
            raise ValueError('Source identity changed')
        grouped.setdefault(row['actor_id'], []).append(row)
        refs.extend([row['result'], row['states']])
    actors = []
    for actor, records in sorted(grouped.items()):
        calibration = [r['member'] for r in records if r['role'] == 'calibration']
        if len(calibration) != 2:
            raise ValueError('Exactly the two registered calibration records must be retained')
        actors.append({'actor_id': actor, 'calibration': calibration, 'records': records})
    if cfg.get('task') in ('frozen_observation_transport', 'quantized_point_transport', 'native_anatomical_frames', 'native_actor_feature_binding'):
        candidate_path=ROOT/cfg['candidate_index'];candidate_index=json.loads(candidate_path.read_text())
        refs.append(asset(candidate_path))
        candidates={row['actor_id']:row['result'] for row in candidate_index['actors']}
        if set(candidates)!=set(grouped):raise ValueError('Frozen candidate roster differs from original actors')
        for actor in actors:
            actor['candidate']=candidates[actor['actor_id']];verify_asset(actor['candidate']);refs.append(actor['candidate'])
            candidate=json.loads(Path(actor['candidate']['path']).read_text())
            for field in ('model','mapping','observation_bundle','model_observation_bundle'):
                if candidate.get(field):verify_asset(candidate[field]);refs.append(candidate[field])
            model_bundle = candidate.get('observation_bundle') or candidate.get('model_observation_bundle')
            if model_bundle:
                bundle=json.loads(Path(model_bundle['path']).read_text())
                verify_asset(bundle['optical_mapping']);refs.append(bundle['optical_mapping'])
    if cfg.get('task') == 'quantized_point_transport':
        point_path = ROOT/cfg['point_registration']; points = json.loads(point_path.read_text())
        active_path = ROOT/cfg['point_admission']; active = json.loads(active_path.read_text())
        verify_asset(active['admission']); admission = json.loads(Path(active['admission']['path']).read_text())
        decisions = {a['actor_id']: a for a in admission['actors']}
        point_rows = {a['member']: a for a in points['sources']}
        refs.extend([asset(point_path), asset(active_path), active['admission'], points['archive']])
        used = []
        for actor in actors:
            actor['point_sources'] = []
            actor['point_archive'] = points['archive']
            decision = decisions[actor['actor_id']]
            actor['point_admission'] = {'decision': decision['decision'], 'evidence': active['admission']}
            for row in actor['records']:
                native_source = json.loads(Path(row['result']['path']).read_text())
                correspondence = native_source['original_c3d_correspondence']; point = point_rows[correspondence['member']]
                if (point['actor_id'] != actor['actor_id'] or point['sha256'] != correspondence['sha256']
                        or point['frames'] != row['frames']):
                    raise ValueError('Original point/native acquisition correspondence differs')
                actor['point_sources'].append(point); used.append(point['member'])
        if len(used) != 195 or set(used) != set(point_rows):
            raise ValueError('All original C3D records must be accounted, independently of optical exclusions')
        if cfg.get('ownership_index'):
            from motiogen.evalkit.alignment.native_point_mapping import bind_frozen_ownership
            refs.extend(bind_frozen_ownership(actors, ROOT/cfg['ownership_index']))
    if cfg.get('task') in ('native_anatomical_frames', 'native_actor_feature_binding'):
        admission_path=ROOT/cfg['native_admission'];admission=json.loads(admission_path.read_text())
        decisions={a['actor_id']:a for a in admission['actors']};admission_ref=asset(admission_path)
        if set(decisions)!=set(grouped):raise ValueError('Native source admission roster differs')
        refs.extend([admission_ref,asset(ROOT/cfg['source_manual'])])
        cached={}
        if cfg.get('reuse_joint_field_index'):
            path=ROOT/cfg['reuse_joint_field_index'];prior=json.loads(path.read_text());refs.append(asset(path))
            if {a['actor_id'] for a in prior['actors']}!=set(grouped):raise ValueError('Raw angle cache roster differs')
            for a in prior['actors']:
                verify_asset(a['result']);refs.append(a['result']);d=json.loads(Path(a['result']['path']).read_text())
                for row in d.get('records',[]):
                    verify_asset(row['result']);refs.append(row['result']);value=json.loads(Path(row['result']['path']).read_text())
                    if value['actor_id']!=a['actor_id'] or value['member'] in cached:
                        raise ValueError('Cached joint field identity is duplicated or belongs to another actor')
                    verify_asset(value['original_joint_fields']);refs.append(value['original_joint_fields'])
                    cached[value['member']]=row['result']
        archives={}
        used=set()
        for actor in actors:
            actor['native_admission']={'decision':decisions[actor['actor_id']]['decision'],'evidence':admission_ref}
            if actor['native_admission']['decision']=='admit':
                for row in actor['records']:
                    if cfg.get('reuse_joint_field_index'):
                        row['joint_fields_cache']=cached[row['member']];used.add(row['member'])
                    else:
                        value=json.loads(Path(row['result']['path']).read_text())
                        archives[value['participant_archive']['path']]=value['participant_archive']
        if cached and set(cached)!=used:raise ValueError('Original angle cache omitted or added admitted records')
        for ref in archives.values():verify_asset(ref)
        refs.extend(archives.values())
    if cfg.get('task') == 'native_actor_feature_binding':
        path=ROOT/cfg['anatomical_index'];prior=json.loads(path.read_text());refs.append(asset(path))
        rows={a['actor_id']:a for a in prior['actors']}
        if set(rows)!=set(grouped):raise ValueError('Frozen anatomical mapping roster differs')
        for actor in actors:
            row=rows[actor['actor_id']];verify_asset(row['result']);refs.append(row['result'])
            if actor['native_admission']['decision']!='admit':continue
            value=json.loads(Path(row['result']['path']).read_text())
            actor['anatomical_mapping']=value['mapping'];verify_asset(value['mapping']);refs.append(value['mapping'])
            mapping=json.loads(Path(value['mapping']['path']).read_text())
            if mapping['actor_id']!=actor['actor_id']:raise ValueError('Wrong anatomical actor')
            for ref in [mapping['model'],mapping['native_mapping'],*mapping['calibration_sources']]:
                verify_asset(ref);refs.append(ref)
        for key in ('approved_gold','approved_signoff'):
            cfg[key]=asset(ROOT/cfg[key]);refs.append(cfg[key])
    paths = [Path(__file__), ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                 ('artifacts.py', 'articulated.py', 'joint_calibration.py', 'transforms.py',
                  'mvnx_kinematics.py', 'observation_mapping.py'))
    if cfg.get('task') in ('frozen_observation_transport', 'quantized_point_transport'):
        paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in ('source_observations.py','declared_observations.py'))
    if cfg.get('task') == 'quantized_point_transport':
        paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                     ('quantized_frames.py','quantized_geometry.py','native_point_mapping.py','marker_clusters.py','c3d_points.py'))
    if cfg.get('task') in ('native_anatomical_frames', 'native_actor_feature_binding'):
        paths.append(ROOT/'utils/motiogen/evalkit/alignment/mvnx_anatomical.py')
        if cfg.get('clinical_sign_calibration'):paths.append(ROOT/'utils/motiogen/evalkit/alignment/clinical_angles.py')
    if cfg.get('task') == 'native_actor_feature_binding':
        paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                     ('actor_features.py','source_observations.py','declared_observations.py',
                      'component_reuse.py','provided_joint.py'))
        paths.append(ROOT/'utils/motiogen/evalkit/rom/geometry.py')
    refs.extend(asset(p) for p in paths)
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config', 'python', 'utils'):
            target = snapshot/p.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    write_new(output, {'config': cfg, 'actors': actors, 'identity': refs, 'environment': environment(),
                       'original_records': len(index['records']), 'original_frames': index['source_frames'],
                       'A_qualified': False, 'K_used': False})


def load_source(row):
    record = json.loads(Path(row['result']['path']).read_text())
    with np.load(row['states']['path']) as z:
        p = z['p_m']; rotations = rotations_wxyz(z['q_wxyz'])
    frames = np.tile(np.eye(4), (len(p), len(record['definition']['segments']), 1, 1))
    frames[:, :, :3, :3] = rotations; frames[:, :, :3, 3] = p
    return record, p, rotations, frames


def actor_run(spec, cfg, directory):
    output = Path(directory)/spec['actor_id'].replace('/', '_'); output.mkdir(exist_ok=False)
    records = {row['member']: json.loads(Path(row['result']['path']).read_text()) for row in spec['records']}
    definition_ids = {value['declared_geometry_identity'] for value in records.values()}
    if len(definition_ids) != 1:
        result = {'actor_id': spec['actor_id'], 'status': 'literal_source_geometry_not_common',
                  'records': spec['records'], 'definition_groups': {
                      key: [name for name, value in records.items() if value['declared_geometry_identity'] == key]
                      for key in sorted(definition_ids)}, 'A_qualified': False, 'K_allowed': False}
        write_new(output/'result.json', result)
        return result
    calibration = [row for row in spec['records'] if row['member'] in spec['calibration']]
    sources = [load_source(row) for row in calibration]
    definition = sources[0][0]['definition']; tree = definition['tree']; names = tree['names']
    frames = np.concatenate([source[3] for source in sources])
    ids = np.concatenate([np.repeat(row['member'], len(source[1])) for row, source in zip(calibration, sources)])
    budget = numerical_precision(**cfg['numerical_budget'])
    a = np.zeros((len(names), 3)); b = np.zeros_like(a); joints = {}
    for child, parent in enumerate(tree['parents']):
        if child == tree['root']:
            continue
        fitted = joint_centres(frames[:, parent], frames[:, child], budget, ids)
        a[child], b[child] = np.asarray(fitted['least_norm_representative']).reshape(2, 3)
        fitted['qualification'] = 'conditional functional constraint; numerical rank is not anatomical or measurement identification'
        joints[tree['joint_names'][child]] = fitted
    skeleton, mappings, landmarks = rebase_joint_tree(definition, a, b)
    frozen = {'actor_id': spec['actor_id'], 'calibration_sources': [row['result'] for row in calibration],
              'all_original_sources': [row['result'] for row in spec['records']],
              'parent_local_centres_m': a.tolist(), 'child_local_centres_m': b.tolist(),
              'source_to_OSIM_body': {name: mappings[i].tolist() for i, name in enumerate(names)},
              'landmarks_in_OSIM_frames': landmarks, 'joints': joints,
              'fit_uses_validation': False, 'fixed_before_validation': True,
              'source_observations_modified': False, 'A_qualified': False, 'K_used': False}
    write_new(output/'mapping.json', frozen)
    model = compile_osim(skeleton, output/'actor.osim', actor_id=spec['actor_id'],
                         geometry_evidence={'status': 'calibrated_candidate',
                             'reference_origin': 'two_registered_original_native_body_pose_records',
                             'mapping': asset(output/'mapping.json'), 'k_fit_used': False},
                         diagnostic_candidate=True, world_up=cfg['world_up'], landmarks=landmarks)
    native = NativeOSIM(model)
    shifted_definition = copy.deepcopy(definition)
    shifted_definition['tree']['parent_connector_m'] = a.tolist()
    shifted_definition['tree']['child_connector_m'] = b.tolist()
    del frames, ids, sources
    results = []; all_numeric = True
    for row in spec['records']:
        record, positions, rotations, source_frames = load_source(row)
        q, root = source_coordinates(definition, rotations, positions)
        predicted_target = native.evaluate(q, root)
        predicted_source = source_frames_from_target(predicted_target, mappings)
        analytic, closures = fixed_joint_prediction(shifted_definition, rotations, positions)
        baseline, _ = fixed_joint_prediction(definition, rotations, positions)
        parts = {}; record_numeric = True
        for i, name in enumerate(names):
            arithmetic = vector_summary(predicted_source[:, i, :3, 3]-analytic[:, i])
            rotation_error = float(np.max(np.linalg.norm(predicted_source[:, i, :3, :3]-rotations[:, i], axis=(1, 2))))
            passed = arithmetic['distance_quantiles_m'][-1] <= budget.translation_m and rotation_error <= budget.matrix_element
            record_numeric &= passed
            parts[name] = {'OSIM_vs_independent_connection_algebra': arithmetic,
                           'rotation_matrix_error_max': rotation_error, 'implementation_diagnostic_passed': bool(passed),
                           'fixed_local_mapping_vs_original_body_origin': vector_summary(predicted_source[:, i, :3, 3]-positions[:, i]),
                           'old_declared_connection_vs_original_body_origin': vector_summary(baseline[:, i]-positions[:, i])}
        result = {'actor_id': spec['actor_id'], 'member': row['member'], 'role': row['role'], 'frames': row['frames'],
                  'source': row['result'], 'states': row['states'], 'mapping': asset(output/'mapping.json'),
                  'model': model['model'], 'parts': parts, 'source_connection_residuals': closures,
                  'native_implementation_diagnostic_passed': bool(record_numeric), 'precision': vars(budget),
                  'point_interpretation': 'Fixed local source observations retained under the explicit inverse body-frame mapping; source node origins are not equated to OSIM joint centres',
                  'measurement_acceptance_bound': None, 'A_qualified': False, 'K_used': False}
        path = output/(Path(row['member']).stem+'.json'); write_new(path, result)
        results.append({'member': row['member'], 'role': row['role'], 'frames': row['frames'], 'result': asset(path)})
        all_numeric &= record_numeric
        progress(output/'progress.json', {'evaluated_frames': sum(r['frames'] for r in results),
                                         'records': len(results), 'last_record': row['member']})
    for row in spec['records']:
        verify_asset(row['result']); verify_asset(row['states'])
    result = {'actor_id': spec['actor_id'], 'status': 'fixed_mapping_candidate_evaluated', 'records': results,
              'model': model['model'], 'mapping': asset(output/'mapping.json'),
              'native_implementation_diagnostic_passed': bool(all_numeric),
              'frames': sum(r['frames'] for r in results), 'A_qualified': False, 'K_allowed': False, 'K_used': False}
    write_new(output/'result.json', result)
    return result


def observation_run(spec,cfg,directory):
    from motiogen.evalkit.alignment.source_observations import native_observation_map
    output=Path(directory)/spec['actor_id'].replace('/','_');output.mkdir(exist_ok=False)
    candidate=json.loads(Path(spec['candidate']['path']).read_text())
    if not candidate.get('model') or not candidate.get('mapping'):
        result={'actor_id':spec['actor_id'],'status':'no_frozen_common_model','candidate':spec['candidate'],
                'original_records':spec['records'],'A_qualified':False,'K_allowed':False}
        write_new(output/'result.json',result);return result
    rows=[];point_maxima=None;all_passed=True
    for row in spec['records']:
        source=json.loads(Path(row['result']['path']).read_text())
        adapter=native_observation_map(candidate,source['definition'])
        maxima=np.zeros(len(adapter.site_names));largest_bound=0.;component_max=0.;failed_components=0
        with np.load(row['states']['path']) as z:
            p=z['p_m'];q=z['q_wxyz']
        for start in range(0,len(p),cfg['chunk_frames']):
            stop=start+cfg['chunk_frames'];observations=adapter.transport(q[start:stop],p[start:stop])
            check=adapter.independent_point_check(q[start:stop],p[start:stop],observations)
            maxima=np.maximum(maxima,check['per_site_maximum_m']);largest_bound=max(largest_bound,check['maximum_bound_component_m'])
            component_max=max(component_max,check['maximum_component_m']);failed_components+=check['failed_components']
        parts={body:float(max(maxima[i] for i,n in enumerate(adapter.site_names) if n.startswith(body+'__'))) for body in adapter.names}
        result={'actor_id':spec['actor_id'],'member':row['member'],'role':row['role'],'frames':len(p),
            'source':row['result'],'source_states':row['states'],'candidate':spec['candidate'],
            'model':candidate['model'],'mapping':candidate['mapping'],'sites':len(adapter.site_names),
            'observation_bundle':candidate.get('observation_bundle'),
            'model_observation_bundle':candidate.get('model_observation_bundle'),
            'per_body_observation_point_max_m':parts,'point_error_max_m':float(maxima.max()),
            'component_error_max_m':component_max,'largest_input_derived_component_bound_m':largest_bound,
            'failed_components':failed_components,'stored_value_conversion_passed':failed_components==0,
            'precision_basis':cfg['precision_basis'],'source_segment_translations_preserved':True,
            'K_freedoms_added':0,'K_used':False,'A_qualified':False,'K_allowed':False,
            'qualification_scope':'All declared native local observations transported to existing frozen OSIM sites; independent extended-precision source quaternion action. Not measured anatomical accuracy, joint closure, optical/C3D mapping, ROM or complete A.'}
        path=output/(Path(row['member']).stem+'.json');write_new(path,result)
        rows.append({'member':row['member'],'role':row['role'],'frames':len(p),'result':asset(path)})
        point_maxima=maxima if point_maxima is None else np.maximum(point_maxima,maxima)
        all_passed &= failed_components==0
        progress(output/'progress.json',{'evaluated_frames':sum(r['frames'] for r in rows),'records':len(rows),'last_record':row['member']})
    verify_asset(candidate['model']);verify_asset(candidate['mapping'])
    result={'actor_id':spec['actor_id'],'status':'frozen_observation_transport_evaluated','candidate':spec['candidate'],
        'records':rows,'frames':sum(r['frames'] for r in rows),'stored_value_conversion_passed':bool(all_passed),
        'per_site_maximum_m':dict(zip(adapter.site_names,point_maxima.tolist())),
        'model':candidate['model'],'mapping':candidate['mapping'],'observation_bundle':candidate.get('observation_bundle'),
        'A_qualified':False,'K_allowed':False}
    write_new(output/'result.json',result);return result


def run(registration, output):
    from osim_alignment import environment
    r = json.loads(registration.read_text())
    if environment() != r['environment']:
        raise ValueError('Registered OpenSim environment changed')
    for ref in r['identity']: verify_asset(ref)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); done = []
    def update(state, error=None):
        records = [json.loads(path.read_text()) for path in output.glob('andy_*/progress.json')]
        title = {'frozen_observation_transport': 'Andy 全部局部观测的冻结转换验收',
                 'quantized_point_transport': 'Andy C3D 固定观测映射与留出点量化界验证',
                 'native_anatomical_frames': 'Andy 原生解剖框架与双关节角通道核验',
                 'native_actor_feature_binding': 'Andy 共同模型肩带、头颈完整旋转链与 ROM 特征绑定'}.get(r['config'].get('task'), 'Andy 固定局部映射与共同连接标定')
        progress(output/'progress.json', {'title': title, 'state': state,
            'message': f'{len(done)}/{len(r["actors"])} 位演员；参数仅由既定两条标定记录确定，逐动作不重拟',
            'completed_actors': len(done), 'evaluated_frames': sum(v['evaluated_frames'] for v in records),
            'original_frames': r['original_frames'], 'elapsed_s': time.monotonic()-started,
            'error': error, 'A_qualified': False, 'K_allowed': False})
    update('running')
    with ProcessPoolExecutor(max_workers=r['config']['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        worker=observation_run if r['config'].get('task')=='frozen_observation_transport' else actor_run
        if r['config'].get('task') == 'quantized_point_transport':
            from motiogen.evalkit.alignment.quantized_frames import evaluate_actor
            worker = evaluate_actor
        if r['config'].get('task') == 'native_anatomical_frames':
            from motiogen.evalkit.alignment.mvnx_anatomical import evaluate_actor
            worker = evaluate_actor
        if r['config'].get('task') == 'native_actor_feature_binding':
            from motiogen.evalkit.alignment.actor_features import evaluate_actor
            worker = evaluate_actor
        pending = {pool.submit(worker, spec, r['config'], str(output)): spec['actor_id'] for spec in r['actors']}
        while pending:
            ready, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in ready:
                actor = pending.pop(future)
                try:
                    result = future.result()
                except BaseException as exc:
                    update('failed', f'{actor}: {type(exc).__name__}: {exc}')
                    for remaining in pending: remaining.cancel()
                    raise
                done.append({'actor_id': actor, 'status': result['status'],
                             'result': asset(output/actor.replace('/', '_')/'result.json')})
                print(json.dumps(done[-1]), flush=True)
            update('running')
    for ref in r['identity']: verify_asset(ref)
    write_new(output/'index.json', {'registration': asset(registration), 'actors': done,
        'original_records': r['original_records'], 'original_frames': r['original_frames'],
        'elapsed_s': time.monotonic()-started, 'A_qualified': False, 'K_allowed': False})
    update('completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['register', 'run', 'summarize-points', 'bind-points', 'summarize-angles', 'summarize-features', 'bind-features', 'register-scalars', 'check-scalars', 'bind-scalars'])
    parser.add_argument('--config', type=Path); parser.add_argument('--registration', type=Path)
    parser.add_argument('--index', type=Path);parser.add_argument('--candidate-index',type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'register': register(args.config.resolve(), args.output.resolve())
    elif args.phase=='run': run(args.registration.resolve(), args.output.resolve())
    elif args.phase=='summarize-points':
        from motiogen.evalkit.alignment.quantized_frames import summarize
        summarize(args.index.resolve(),args.output.resolve())
    elif args.phase=='summarize-angles':
        from motiogen.evalkit.alignment.mvnx_anatomical import summarize
        summarize(args.index.resolve(),args.output.resolve())
    elif args.phase=='summarize-features':
        from motiogen.evalkit.alignment.actor_feature_evidence import summarize
        summarize(args.index.resolve(),args.output.resolve())
    elif args.phase=='bind-features':
        from motiogen.evalkit.alignment.actor_feature_evidence import bind
        bind(args.candidate_index.resolve(),args.index.resolve(),args.output.resolve())
    elif args.phase=='register-scalars':
        from motiogen.evalkit.alignment.scalar_features import register
        register(args.config.resolve(),args.output.resolve())
    elif args.phase=='check-scalars':
        from motiogen.evalkit.alignment.scalar_features import run
        run(args.registration.resolve(),args.output.resolve())
    elif args.phase=='bind-scalars':
        from motiogen.evalkit.alignment.actor_feature_evidence import bind
        bind(args.candidate_index.resolve(),args.index.resolve(),args.output.resolve(),kind='scalar')
    else:
        from motiogen.evalkit.alignment.source_observations import bind_mapping_evidence
        bind_mapping_evidence(args.candidate_index.resolve(),args.index.resolve(),'andy_xsens:C3D',args.output.resolve())
