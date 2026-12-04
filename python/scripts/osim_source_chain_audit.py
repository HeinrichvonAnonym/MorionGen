#!/usr/bin/env python
"""Audit original MVNX origin distances separately from connector closure."""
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
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.mvnx_kinematics import rotations_wxyz
from motiogen.evalkit.alignment.source_chain_geometry import inspect_chain


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());source=ROOT/cfg['common_registration']
    common=json.loads(source.read_text())
    paths=[config,source,Path(__file__),ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py','mvnx_kinematics.py','source_chain_geometry.py'))
    refs=[asset(p) for p in paths]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'original-source-chain-audit-v1','config':cfg,'actors':common['actors'],
        'identity':refs,'environment':environment(),
        'reference':'Original full body-position/quaternion payload plus original source connectors. No target OSIM origin or fitted joint centre is a reference.',
        'not_an_admission_decision':True,'K_used':False,'A_qualified':False})
    print('registered',len(common['actors']),'actors',flush=True)


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if r['environment']!=environment():raise ValueError('Frozen numerical environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def run(registration,output):
    r=checked(registration);cfg=r['config'];output.mkdir(parents=True,exist_ok=False)
    pending={x['actor_id'] for x in r['actors']};done=[];frames=0;start=time.monotonic()
    def update(state):
        job={'title':'原始身体原点距离与连接点分离核查','state':state,
            'message':f'{len(done)}/{len(r["actors"])} 位演员；{frames:,} 帧；不把原点距离冒充解剖骨长',
            'completed':len(done),'total':len(r['actors']),'frames':frames,'elapsed_s':time.monotonic()-start,
            'admission_changed':False,'A_qualified':False}
        p=output/'progress.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(job,ensure_ascii=False,indent=2)+'\n');t.replace(p)
    while pending:
        advanced=False
        for actor in sorted(pending):
            common_path=ROOT/cfg['common_directory']/actor.replace('/','_')/'result.json'
            if not common_path.exists():continue
            checked(registration);common_ref=asset(common_path);common=json.loads(common_path.read_text())
            folder=output/actor.replace('/','_');folder.mkdir(parents=True,exist_ok=False)
            records=[]
            for record in common['records']:
                verify_asset(record['source']);source=json.loads(Path(record['source']['path']).read_text())
                verify_asset(source['states'])
                with np.load(source['states']['path']) as states:
                    p=states['p_m'];rot=rotations_wxyz(states['q_wxyz'])
                rows=inspect_chain(source['definition'],p,rot,cfg['reporting_threshold_m'])
                path=folder/(Path(record['name']).stem+'.json')
                write_new(path,{'actor_id':actor,'source':record['source'],'states':source['states'],
                    'role':record['role'],'frames':len(p),'joints':rows,
                    'reporting_threshold_m':cfg['reporting_threshold_m'],
                    'threshold_is_an_admission_or_ROM_rule':False,
                    'scope':'Original adjacent body-origin distances and original connector separations. A zero-translation joint model is a hypothesis, not a proven requirement of the six-DOF source model.',
                    'A_qualified':False,'admission_changed':False,'K_used':False})
                records.append({'name':record['name'],'frames':len(p),'role':record['role'],'result':asset(path)})
                frames+=len(p);update('evaluating_all_original_source_frames')
                print(json.dumps({'actor':actor,'record':record['name'],'frames':len(p)}),flush=True)
            verify_asset(common_ref)
            summary={'actor_id':actor,'common':common_ref,'original_definitions_equal':common['all_record_definitions_equal'],
                'records':records,'frames':sum(x['frames'] for x in records),
                'source_admission_changed':False,'A_qualified':False,'K_allowed':False}
            write_new(folder/'result.json',summary);done.append({'actor_id':actor,'result':asset(folder/'result.json')})
            pending.remove(actor);advanced=True;update('source_actor_audit_complete')
        if not advanced:
            update('waiting_for_remaining_original_sources')
            if time.monotonic()-start>cfg['maximum_wait_s']:raise TimeoutError('Original source package incomplete')
            time.sleep(5)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'actors':done,'frames':frames,
        'source_admission_changed':False,'A_qualified':False,'K_allowed':False})
    update('completed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
