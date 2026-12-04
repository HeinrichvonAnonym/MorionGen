#!/usr/bin/env python
"""Build one literal native actor OSIM and audit every original motion frame."""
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
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new,identity
from motiogen.evalkit.alignment.articulated import compile_osim,NativeOSIM
from motiogen.evalkit.alignment.mvnx_kinematics import (
    rotations_wxyz,fixed_joint_prediction,source_skeleton,source_coordinates,vector_summary)
from motiogen.evalkit.alignment.transforms import numerical_precision


def geometry(d):
    return {'tree':d['tree'],'points':{s['name']:{n:p['pos_b_m'] for n,p in s['points'].items()} for s in d['segments']}}


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());cp=ROOT/cfg['corpus_registration'];corpus=json.loads(cp.read_text())
    grouped={}
    for name,row in corpus['expected_records'].items():grouped.setdefault(row['actor_id'],[]).append((name,row))
    actors=[]
    for actor,records in sorted(grouped.items()):
        calibration=[name for name,row in records if row['role']=='calibration']
        if len(calibration)!=2 or len({row['action'] for _,row in records if row['role']=='calibration'})!=2:
            raise ValueError('The two original distinct calibration actions must be preserved')
        actors.append({'actor_id':actor,'calibration_records':sorted(calibration),
            'records':[{'name':name,'expected':row,'decoded':str(ROOT/cfg['corpus_directory']/(Path(name).stem+'.json'))}
                       for name,row in sorted(records)]})
    paths=[config,cp,Path(__file__),ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
        ('artifacts.py','articulated.py','mvnx_kinematics.py','transforms.py'))
    refs=[asset(p) for p in paths];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config','python','utils'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'corpus_registration':asset(cp),'actors':actors,'identity':refs,
        'environment':environment(),'K_used':False,'A_qualified':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def progress(path,actors,total,frames,started,state,record=None):
    row={'title':'Andy 原生共同 OSIM 全帧核验','state':state,
        'message':f'{len(actors)}/{total} 位演员完成；已核验 {frames:,} 帧'+('；'+record if record else ''),
        'complete_actors':len(actors),'total_actors':total,'evaluated_frames':frames,
        'elapsed_s':time.monotonic()-started,'A_qualified':False}
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def actor_run(spec,r,output,on_record):
    output.mkdir(parents=True,exist_ok=False);inputs={}
    for row in spec['records']:
        ref=asset(row['decoded']);record=json.loads(Path(ref['path']).read_text());verify_asset(record['states'])
        if (record['actor_id']!=spec['actor_id'] or Path(record['member']).name!=row['name']
                or record['frames']!=row['expected']['frames'] or record['role']!=row['expected']['role']):
            raise ValueError('Original native motion/actor identity differs')
        inputs[row['name']]={'receipt':ref,'record':record,'states':record['states']}
    write_new(output/'input_registration.json',{'actor_id':spec['actor_id'],
        'calibration_records':spec['calibration_records'],
        'source_receipts':{k:v['receipt'] for k,v in inputs.items()},
        'source_states':{k:v['states'] for k,v in inputs.items()},
        'source_roster_frozen_before_model_build':True,'k_fit_used':False})
    definitions=[inputs[n]['record']['definition'] for n in spec['calibration_records']]
    common=definitions[0];calibration_equal=geometry(common)==geometry(definitions[1])
    if not calibration_equal:
        result={'actor_id':spec['actor_id'],'status':'calibration_definitions_incompatible',
            'input_registration':asset(output/'input_registration.json'),'A_qualified':False,'K_allowed':False}
        write_new(output/'result.json',result);return result
    mapping=geometry(common);skeleton=source_skeleton(common)
    model=compile_osim(skeleton,output/'actor.osim',actor_id=spec['actor_id'],world_up=r['config']['world_up'],
        geometry_evidence={'status':'passed','reference_origin':'shared_literal_native_MVNX_definitions',
            'calibration_references':[inputs[n]['receipt'] for n in spec['calibration_records']],
            'geometry_fitted':False,'k_fit_used':False},landmarks=mapping['points'])
    # All raw local labels are present, including the same label on multiple
    # bodies. No field is selected or discarded by a downstream fitting score.
    native=NativeOSIM(model);budget=numerical_precision(**r['config']['numerical_budget']);rows=[]
    for specrow in spec['records']:
        name=specrow['name'];source=inputs[name];d=source['record']['definition'];g=geometry(d)
        compatible=g==mapping
        if not compatible:
            rows.append({'name':name,'source':source['receipt'],'role':specrow['expected']['role'],
                'frames':source['record']['frames'],'fixed_definition_equal':False,
                'status':'source_definition_differs_from_frozen_actor','body_refit':False})
            on_record(name,0);continue
        with np.load(source['states']['path']) as z:q=z['q_wxyz'];p=z['p_m']
        rotations=rotations_wxyz(q);analytic,closures=fixed_joint_prediction(common,rotations,p)
        coordinates,root=source_coordinates(common,rotations,p)
        predicted=native.evaluate(coordinates,root);parts={};passed=True
        for i,body in enumerate(skeleton.names):
            e=vector_summary(predicted[:,i,:3,3]-analytic[:,i]);source_error=vector_summary(predicted[:,i,:3,3]-p[:,i])
            relative=predicted[:,i,:3,:3].swapaxes(-1,-2)@rotations[:,i]
            skew=np.stack([relative[:,2,1]-relative[:,1,2],relative[:,0,2]-relative[:,2,0],relative[:,1,0]-relative[:,0,1]],-1)
            angle=np.arctan2(np.linalg.norm(skew,axis=-1)/2,np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1))
            numeric_ok=e['distance_quantiles_m'][-1]<=budget.translation_m and float(angle.max())<=budget.rotation_rad
            passed=passed and numeric_ok
            parts[body]={'OSIM_vs_independent_fixed_joint_algebra':e,
                'OSIM_vs_original_positions':source_error,'rotation_max_rad':float(angle.max()),
                'numeric_diagnostic_passed':bool(numeric_ok)}
        path=output/(Path(name).stem+'.json')
        result={'source':source['receipt'],'states':source['states'],'model':model['model'],
            'actor_id':spec['actor_id'],'frames':len(p),'role':specrow['expected']['role'],
            'fixed_definition_equal':True,'body_refit':False,'parts':parts,'source_joint_closure':closures,
            'numeric_realization_diagnostic_passed':bool(passed),'precision':vars(budget),
            'precision_scope':r['config']['numerical_budget_scope'],
            'source_joint_gaps_added_to_numerical_tolerance':False,
            'A_qualified':False,'K_allowed':False,'k_fit_used':False}
        write_new(path,result)
        rows.append({'name':name,'source':source['receipt'],'role':specrow['expected']['role'],'frames':len(p),
            'fixed_definition_equal':True,'status':'numeric_diagnostic_passed' if passed else 'numeric_diagnostic_failed',
            'result':asset(path)})
        on_record(name,len(p))
    for value in inputs.values():verify_asset(value['receipt']);verify_asset(value['states'])
    result={'actor_id':spec['actor_id'],'model':model['model'],'model_receipt':asset(output/'actor.actor.json'),
        'input_registration':asset(output/'input_registration.json'),'records':rows,
        'calibration_definition_equal':True,'all_record_definitions_equal':all(x['fixed_definition_equal'] for x in rows),
        'numeric_realization_diagnostic_passed':all(x['status']=='numeric_diagnostic_passed' for x in rows),
        'frozen_bodies':len(skeleton.names),'frozen_local_points':len(model['landmarks']),
        'source_frame_count':sum(x['frames'] for x in rows),'A_qualified':False,'K_allowed':False,'k_fit_used':False}
    write_new(output/'result.json',result);return result


def run(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False)
    pending=list(r['actors']);finished=[];started=time.monotonic();frames=[0]
    def on_record(name,count):
        frames[0]+=count;progress(output/'progress.json',finished,len(r['actors']),frames[0],started,'evaluating_original_states',name)
        print(json.dumps({'record':name,'frames':count,'total_evaluated_frames':frames[0]}),flush=True)
    while pending:
        processed=False
        for spec in list(pending):
            if not all(Path(row['decoded']).is_file() for row in spec['records']):continue
            checked(registration)
            path=output/spec['actor_id'].replace('/','_')
            result=actor_run(spec,r,path,on_record)
            finished.append({'actor_id':spec['actor_id'],'result':asset(path/'result.json'),
                'model':result.get('model'),'A_qualified':False})
            pending.remove(spec);processed=True
        if not processed:
            progress(output/'progress.json',finished,len(r['actors']),frames[0],started,'waiting_for_complete_actor_sources')
            if time.monotonic()-started>r['config']['maximum_source_wait_s']:
                raise TimeoutError('Incomplete original native actor sources; retain all completed evidence')
            time.sleep(5)
    corpus_index=ROOT/r['config']['corpus_directory']/'index.json'
    while not corpus_index.exists():
        progress(output/'progress.json',finished,len(r['actors']),frames[0],started,'waiting_for_final_source_verification')
        if time.monotonic()-started>r['config']['maximum_source_wait_s']:raise TimeoutError('Complete source verification unavailable')
        time.sleep(5)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'verified_corpus':asset(corpus_index),
        'actors':finished,'evaluated_frames':frames[0],'elapsed_s':time.monotonic()-started,
        'A_qualified':False,'K_allowed':False,'k_fit_used':False})
    progress(output/'progress.json',finished,len(r['actors']),frames[0],started,'completed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
