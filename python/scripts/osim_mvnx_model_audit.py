#!/usr/bin/env python
"""Verify common native geometry, landmarks, perturbations and negative controls."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.native_model_audit import known_pose_audit,inject_fault
from motiogen.evalkit.alignment.transforms import numerical_precision


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());common=ROOT/cfg['common_registration']
    paths=[config,common,Path(__file__),ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                 ('artifacts.py','articulated.py','native_model_audit.py','declared_validation.py','transforms.py'))
    refs=[asset(p) for p in paths];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config','python','utils'):
            dest=snap/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'config':cfg,'actors':json.loads(common.read_text())['actors'],'identity':refs,
                      'environment':environment(),'A_qualified':False,'K_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def actor_run(path,cfg,output):
    import opensim as osim
    output.mkdir(parents=True,exist_ok=False);ref=asset(path);common=json.loads(path.read_text())
    if not common.get('all_record_definitions_equal'):
        result={'actor_id':common['actor_id'],'status':'no_common_literal_geometry','source':ref,
                'A_qualified':False,'K_allowed':False};write_new(output/'result.json',result);return result
    verify_asset(common['model_receipt']);verify_asset(common['input_registration'])
    receipt=json.loads(Path(common['model_receipt']['path']).read_text())
    frozen=json.loads(Path(common['input_registration']['path']).read_text())
    source=frozen['source_receipts'][frozen['calibration_records'][0]];verify_asset(source)
    definition=json.loads(Path(source['path']).read_text())['definition']
    write_new(output/'input_registration.json',{'common':ref,'independent_definition':source,
               'frozen_model':receipt['model'],'negative_controls':cfg['negative_controls']})
    precision=numerical_precision(**cfg['numerical_budget'])
    options={k:cfg[k] for k in ('seed','random_states','step_rad','step_m')}
    positive=known_pose_audit(receipt,definition,precision,**options)
    write_new(output/'positive.json',positive);negative=[]
    for kind in cfg['negative_controls']:
        model=osim.Model(receipt['model']['path']);model.initSystem()
        inject_fault(model,kind,joint_name='joint_Neck',marker_name='Head__pTopOfHead',
                     displacement_m=cfg['negative_translation_m'])
        target=output/(kind+'.osim');model.printToXML(str(target))
        altered=deepcopy(receipt);altered['model']=asset(target)
        report=known_pose_audit(altered,definition,precision,**options)
        write_new(output/(kind+'.json'),report)
        negative.append({'kind':kind,'detected':report['status']=='failed','model':asset(target),
                         'result':asset(output/(kind+'.json'))})
    verify_asset(receipt['model']);verify_asset(ref)
    result={'actor_id':common['actor_id'],'common':ref,'positive':asset(output/'positive.json'),
        'negative_controls':negative,'status':'passed' if positive['status']=='passed'
        and all(n['detected'] for n in negative) else 'failed',
        'known_states':positive['known_states'],'point_checks':positive['point_checks'],
        'precision_scope':cfg['precision_scope'],'A_qualified':False,'K_allowed':False,'K_used':False}
    write_new(output/'result.json',result);return result


def run(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);pending=list(r['actors']);results=[];started=time.monotonic()
    while pending:
        processed=False
        for actor in list(pending):
            path=ROOT/r['config']['common_directory']/actor['actor_id'].replace('/','_')/'result.json'
            if not path.exists():continue
            checked(registration);target=output/actor['actor_id'].replace('/','_')
            result=actor_run(path,r['config'],target)
            results.append({'actor_id':actor['actor_id'],'status':result['status'],'result':asset(target/'result.json')})
            pending.remove(actor);processed=True
            print(json.dumps(results[-1]),flush=True)
        progress={'title':'Andy 原生模型定义与微扰验收','state':'running' if processed else 'waiting_for_complete_native_actor',
                  'message':f'{len(results)}/{len(r["actors"])} 位演员；逐点定义、全部旋转轴和场景微扰、三种故意错误',
                  'completed':len(results),'total':len(r['actors']),'elapsed_s':time.monotonic()-started,'A_qualified':False}
        target=output/'progress.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(progress,ensure_ascii=False,indent=2)+'\n');tmp.replace(target)
        if not processed:
            if time.monotonic()-started>r['config']['maximum_source_wait_s']:raise TimeoutError('Incomplete common actor source definitions')
            time.sleep(5)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'actors':results,'elapsed_s':time.monotonic()-started,
                                 'A_qualified':False,'K_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
