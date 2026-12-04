#!/usr/bin/env python
"""Replay all original MVNX body poses inside a separate frozen source OSIM."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.mvnx_kinematics import rotations_wxyz, source_coordinates, vector_summary
from motiogen.evalkit.alignment.mvnx_pose_replay import compile_pose_replay, observed_translations, ObservedPoseReplay
from motiogen.evalkit.alignment.native_point_mapping import transform_difference
from motiogen.evalkit.alignment.transforms import numerical_precision


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text()); common=ROOT/cfg['common_registration']
    actors=json.loads(common.read_text())['actors']
    paths=[config,common,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/cfg['source_semantics']['manual']]
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
        ('artifacts.py','articulated.py','mvnx_kinematics.py','mvnx_pose_replay.py',
         'native_point_mapping.py','marker_clusters.py','transforms.py'))
    refs=[asset(p) for p in paths];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config','python','utils'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'actors':actors,'identity':refs,'environment':environment(),
                      'A_qualified':False,'K_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def actor_run(path,r,output,update):
    output.mkdir(parents=True,exist_ok=False);common_ref=asset(path);common=json.loads(path.read_text())
    if not common.get('all_record_definitions_equal'):
        result={'actor_id':common['actor_id'],'status':'no_common_literal_native_geometry',
                'common_result':common_ref,'A_qualified':False,'K_allowed':False}
        write_new(output/'result.json',result);return result
    for key in ('model','model_receipt','input_registration'):verify_asset(common[key])
    fixed=json.loads(Path(common['model_receipt']['path']).read_text())
    frozen=json.loads(Path(common['input_registration']['path']).read_text())
    source_ref=frozen['source_receipts'][frozen['calibration_records'][0]];verify_asset(source_ref)
    definition=json.loads(Path(source_ref['path']).read_text())['definition']
    write_new(output/'input_registration.json',{'common_result':common_ref,'original_inputs':common['input_registration'],
        'original_fixed_model':common['model'],'source_replay_only':True,'K_allowed':False})
    replay=compile_pose_replay(fixed,output/'source.osim');native=ObservedPoseReplay(replay)
    budget=numerical_precision(**r['config']['numerical_budget']);results=[]
    for record in common['records']:
        name=record['name'];receipt_ref=frozen['source_receipts'][name];states_ref=frozen['source_states'][name]
        verify_asset(receipt_ref);verify_asset(states_ref)
        with np.load(states_ref['path']) as z:q=z['q_wxyz'];p=z['p_m']
        rotations=rotations_wxyz(q);angles,_=source_coordinates(definition,rotations,p)
        translations=observed_translations(definition,rotations,p)
        actual=native.evaluate_observed(angles,translations)
        expected=np.broadcast_to(np.eye(4),actual.shape).copy()
        expected[:,:,:3,:3]=rotations;expected[:,:,:3,3]=p
        parts={};passed=True
        for i,body in enumerate(definition['tree']['names']):
            errors=transform_difference(actual[:,i],expected[:,i])
            ok=(errors['position_error_m']['maximum_absolute_value']<=budget.translation_m
                and errors['rotation_error_rad']['maximum_absolute_value']<=budget.rotation_rad)
            parts[body]={'native_pose_replay_errors':errors,'numeric_diagnostic_passed':bool(ok),
                         'original_observed_relative_translation':vector_summary(translations[:,i]),
                         'translation_is_scene_placement':i==definition['tree']['root']}
            passed=passed and ok
        target=output/(Path(name).stem+'.json')
        write_new(target,{'actor_id':common['actor_id'],'source':receipt_ref,'states':states_ref,
            'source_model':replay['model'],'fixed_model':common['model'],'parts':parts,'frames':len(p),
            'role':record['role'],'numeric_diagnostic_passed':bool(passed),'precision':vars(budget),
            'precision_scope':r['config']['precision_scope'],'fixed_actor_model_changed':False,
            'source_joint_closure_discrepancy_erased':False,'source_replay_only':True,
            'A_qualified':False,'K_allowed':False,'K_used':False})
        results.append({'name':name,'role':record['role'],'frames':len(p),'result':asset(target),
                        'numeric_diagnostic_passed':bool(passed)})
        update(name,len(p))
    verify_asset(common['model']);verify_asset(common_ref)
    result={'actor_id':common['actor_id'],'common_result':common_ref,'source_replay':replay['model'],
        'source_receipt':asset(output/'source.source.json'),'records':results,'frames':sum(x['frames'] for x in results),
        'numeric_diagnostic_passed':all(x['numeric_diagnostic_passed'] for x in results),
        'source_replay_only':True,'A_qualified':False,'K_allowed':False,'K_used':False}
    write_new(output/'result.json',result);return result


def run(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();pending=list(r['actors']);complete=[];frames=[0]
    def update(name=None,count=0,state='replaying_original_body_poses'):
        frames[0]+=count
        data={'title':'Andy 原生完整位姿 → OSIM 源回放','state':state,
              'message':f'{len(complete)}/{len(r["actors"])} 位演员；{frames[0]:,} 帧；固定演员和 ROM 未改动',
              'actors':len(complete),'frames':frames[0],'elapsed_s':time.monotonic()-started,'A_qualified':False}
        target=output/'progress.json';tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(target)
        if name:print(json.dumps({'record':name,'frames':count}),flush=True)
    while pending:
        processed=False
        for actor in list(pending):
            path=ROOT/r['config']['common_directory']/actor['actor_id'].replace('/','_')/'result.json'
            if not path.exists():continue
            checked(registration);target=output/actor['actor_id'].replace('/','_')
            actor_run(path,r,target,update)
            complete.append({'actor_id':actor['actor_id'],'result':asset(target/'result.json')})
            pending.remove(actor);processed=True
        if not processed:
            update(state='waiting_for_complete_native_actor')
            if time.monotonic()-started>r['config']['maximum_source_wait_s']:raise TimeoutError('Original common actor sources incomplete')
            time.sleep(5)
    source_index=ROOT/r['config']['common_directory']/'index.json'
    while not source_index.exists():
        update(state='waiting_for_complete_source_verification')
        if time.monotonic()-started>r['config']['maximum_source_wait_s']:raise TimeoutError('Complete original source verification unavailable')
        time.sleep(5)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'verified_common_index':asset(source_index),
        'actors':complete,'frames':frames[0],'elapsed_s':time.monotonic()-started,'A_qualified':False,'K_allowed':False})
    update(state='completed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
