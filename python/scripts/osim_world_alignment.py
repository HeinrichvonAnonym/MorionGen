#!/usr/bin/env python
"""Bind real baseline channels to explicit Y-up OSIM models and observables."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim,NativeOSIM,assess_transfer
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.alignment.point_sources import capabilities
from motiogen.evalkit.alignment.world import WorldMapping
from osim_alignment import environment


def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def register(config,output):
    cfg=json.loads(config.read_text());objects=[];paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    points=json.loads((ROOT/cfg['point_config']).read_text());paths.add(ROOT/cfg['point_config'])
    for method,spec in cfg['methods'].items():
        world=WorldMapping(spec['source_up'],'Y',np.array(spec['basis']))
        obj={'method':method,'world':world.as_dict(),'original_channel':spec['original_channel']}
        if method in ('motionlcm','omnicontrol'):
            p=ROOT/cfg['point_results']/('native_v1_'+method)/'receipt.json';r=json.loads(p.read_text())
            paths.update((p,Path(r['fixture']['path']),Path(points['methods'][method]['motion'])))
            obj.update(kind='points',fixture=asset(p),motion=asset(points['methods'][method]['motion']),
                       names=points['position_names'],actor_id=None,actor_status='No fixed anatomical shape or natural actor encoded in the point output')
        else:
            suffix='v2_kimodo' if method=='kimodo' else 'v1_'+method
            folder=ROOT/cfg['native_results'];p=folder/('osim_'+suffix)/'actor.actor.json';actor=json.loads(p.read_text())
            fixtures=[asset(folder/('native_'+suffix)/'receipt.json'),asset(ROOT/cfg['recording_results']/('native_v2_'+method)/'receipt.json')]
            paths.update((p,Path(actor['model']['path'])))
            for ref in fixtures:
                verify_asset(ref);r=json.loads(Path(ref['path']).read_text());verify_asset(r['fixture'])
                paths.update((Path(ref['path']),Path(r['fixture']['path'])))
                for sdk in r.get('loaded_sdk',[]):verify_asset(sdk);paths.add(Path(sdk['path']))
            actual=json.loads(Path(fixtures[1]['path']).read_text());a=arrays(actual['fixture']['path'])
            if not np.array_equal(a['world_to_reader'],world.basis):raise ValueError('New world declaration differs from independent original-channel conversion')
            names=actor['geometry']['names'];rotation_ids=actual['native'].get('observed_rotation_indices',list(range(len(names))))
            obj.update(kind='articulated',actor=asset(p),actor_id=actor['actor_id'],fixtures=fixtures,names=names,
                position_names=[names[i] for i in a['point_indices']],rotation_names=[names[i] for i in rotation_ids],
                numeric=cfg['precision'][actual['native']['dtype']],
                predicted_points_are_separate_observations=True)
        objects.append(obj)
    refs=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        verify_asset(ref);p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'native-world-alignment-v1','config':cfg,'objects':objects,'identity':refs,
        'environment':environment(),'data_use':'Previously exposed actual outputs and native SDK probes; fixed conventions, no fitted scene alignment',
        'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(objects),'baseline representations',flush=True)


def checked(registration):
    r=json.loads(registration.read_text())
    if r['environment']!=environment():raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def validate(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);results=[]
    for obj in r['objects']:
        method=obj['method'];folder=output/method;folder.mkdir()
        world=WorldMapping(obj['world']['source_up'],'Y',np.array(obj['world']['world_basis_change']))
        if obj['kind']=='points':
            source=json.loads(Path(obj['fixture']['path']).read_text());a=arrays(source['fixture']['path']);motion=arrays(obj['motion']['path'])
            # Saved canonical NPZ is Z-up; original HumanML RIC/native joints
            # are Y-up. Both paths preserve the same source observations.
            canonical_to_y=WorldMapping('Z','Y',np.array([[1,0,0],[0,0,1],[0,-1,0]]))
            reference=canonical_to_y.points(motion['joints']);pred=world.points(a['actual_reference'])
            if list(motion['joint_names'])!=obj['names'] or pred.shape!=reference.shape:raise ValueError('Point layout/clock changed')
            result={'method':method,'status':'passed' if np.array_equal(pred,reference) else 'failed',
                'world':obj['world'],'frames':len(pred),'position_max_m':float(np.linalg.norm(pred-reference,axis=-1).max()),
                'capabilities':capabilities(points=obj['names']),'actor_id':None,'actor_status':obj['actor_status'],
                'scope':'Exact retained position/world-channel correspondence; no rotations or fixed actor geometry qualified'}
        else:
            old=json.loads(Path(obj['actor']['path']).read_text());skeleton=FixedSkeleton.from_dict(old['geometry'])
            actor=compile_osim(skeleton,folder/'actor.osim',actor_id=old['actor_id'],geometry_evidence=old['geometry_evidence'],world_up='Y')
            if actor['geometry_identity']!=old['geometry_identity']:raise ValueError('World conversion changed actor geometry')
            ev=NativeOSIM(actor);gravity=np.array([ev.model.getGravity().get(i) for i in range(3)])
            if not np.array_equal(gravity/np.linalg.norm(gravity),[0,-1,0]):raise ValueError('Serialized OSIM gravity is not Y-up')
            checks=[];precision=numerical_precision(**obj['numeric'])
            for ref in obj['fixtures']:
                source=json.loads(Path(ref['path']).read_text());a=arrays(source['fixture']['path'])
                q,root=world.coordinates(a['angles_rad'],a['root_m'],skeleton.orders[0])
                if not np.array_equal(q[:,1:],a['angles_rad'][:,1:]):raise ValueError('World conversion altered local joints')
                pred=ev.evaluate(q,root);native=np.tile(np.eye(4),pred.shape[:2]+(1,1))
                native[...,:3,:3]=a.get('native_rotations',a.get('rotations'))
                native[...,:3,3]=a.get('native_positions_m',a.get('positions_m'))
                target=world.frames(native);check=assess_transfer(pred,target,obj['names'],precision)
                check['source']=ref
                if 'native_positions_m' in a:
                    observed=world.points(a['positions_m'])
                    # Preserve the independent predicted point channel rather
                    # than silently replacing it with the pose-model FK.
                    mismatch=np.linalg.norm(target[...,:3,3][:,a['point_indices']]-observed,axis=-1)
                    check['separate_point_channel_max_m']=float(mismatch.max())
                checks.append(check)
            result={'method':method,'status':'passed' if all(c['status']=='passed' for c in checks) else 'failed',
                'actor':asset(folder/'actor.actor.json'),'original_actor':obj['actor'],'actor_id':obj['actor_id'],
                'model':actor['model'],'world':obj['world'],'original_channel':obj['original_channel'],
                'checks':checks,'frames':sum(c['frames'] for c in checks),'gravity_m_s2':gravity.tolist(),
                'capabilities':capabilities(points=obj['position_names'],rotations=obj['rotation_names']),
                'position_rotation_same_physical_frame_qualified':False,
                'scope':'Native-asset kinematics and explicit world convention; point/rotation coherence, ROM and natural-actor compatibility remain independent obligations'}
        cap=result['capabilities']
        cap['channels_could_support_full_SE3']=cap.pop('full_SE3')
        cap['full_SE3_qualified']=False
        cap['meaning']='Declared channel availability; coherent physical frame and complete A require separate evidence'
        result.update(k_fit_used=False,A_passed=False,k2_0_allowed=False)
        path=folder/'result.json';write_new(path,result)
        summary={k:result[k] for k in ('method','status','frames','capabilities')};summary['result']=asset(path)
        results.append(summary);print(json.dumps(summary),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'methods':results,
        'world_and_observation_checks_passed':all(x['status']=='passed' for x in results),'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','validate'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.output.resolve())
