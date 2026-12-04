#!/usr/bin/env python
"""Validate HumanML bone-direction meaning and retain actual observation channels."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.humanml_rotations import cont6d_matrix,orientation_parents,compose_bone_frames
from motiogen.evalkit.alignment.humanml_observations import bone_directions,point_directions,position_parents,encoder_direction_bound,observe


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
        ('__init__.py','artifacts.py','humanml_rotations.py','humanml_observations.py','point_sources.py','articulated.py','transforms.py'))
    sources=[]
    for kind,relative in cfg['source_receipts'].items():
        path=ROOT/relative;receipt=json.loads(path.read_text());verify_asset(receipt['fixture'])
        paths.update([path,Path(receipt['fixture']['path'])]);paths.update(Path(a['path']) for a in receipt['native']['assets'])
        sources.append({'kind':kind,'receipt':asset(path),'fixture':receipt['fixture'],'labels':receipt.get('labels')})
    actor_path=ROOT/cfg['known_source_osim'];actor=json.loads(actor_path.read_text());verify_asset(actor['model'])
    paths.update([actor_path,Path(actor['model']['path']),Path(cfg['python'])])
    paths.update((Path(cfg['repository'])/'data_loaders/humanml').rglob('*.py'))
    native_indexes={}
    for method,relative in cfg['native_rotation_indexes'].items():
        path=ROOT/relative;value=json.loads(path.read_text());paths.add(path)
        for row in value['rows']:verify_asset(row['fixture']);paths.add(Path(row['fixture']['path']))
        native_indexes[method]=asset(path)
    references=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in references:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dest=snap/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    native_environment=json.loads(subprocess.run([cfg['python'],'-B','-c',
        'import json,sys;sys.path.insert(0,sys.argv[1]);from osim_alignment import environment;print(json.dumps(environment()))',
        str(ROOT/'python/scripts')],check=True,capture_output=True,text=True).stdout)
    write_new(output,{'config':cfg,'sources':sources,'known_source_osim':asset(actor_path),'native_rotation_indexes':native_indexes,
        'identity':references,'environment':environment(),'native_environment':native_environment,
        'source_actor_not_assigned_as_humanml_method_actor':True,'K_fit_used':False,'k2_0_allowed':False})


def checked(path,native=False):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['native_environment' if native else 'environment']:raise ValueError('Wrong frozen experiment environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def native(registration,output):
    import torch
    r=checked(registration,True);sys.path.insert(0,r['config']['repository']);torch.set_num_threads(1)
    from data_loaders.humanml.common.skeleton import Skeleton
    from data_loaders.humanml.common.quaternion import quaternion_to_cont6d_np
    from data_loaders.humanml.utils.paramUtil import t2m_raw_offsets,t2m_kinematic_chain
    engine=Skeleton(torch.tensor(t2m_raw_offsets),t2m_kinematic_chain,'cpu')
    output.mkdir(parents=True,exist_ok=False);rows=[];proof=[]
    for source in r['sources']:
        receipt=json.loads(Path(source['receipt']['path']).read_text())
        if receipt['names'][:22]!=r['config']['names']:raise ValueError('Wrong independent source joint semantics')
        with np.load(source['fixture']['path']) as z:
            points=z['positions_m'] if source['kind']=='known' else z['native_positions_m']
            rotations=z['rotations'] if source['kind']=='known' else z['native_rotations']
        points=points[:,:22]
        for smooth in (False,True):
            quaternions=engine.inverse_kinematics_np(points,r['config']['face_joint_indices'],smooth_forward=smooth)
            encoded=quaternion_to_cont6d_np(quaternions)
            if not np.isfinite(encoded).all():raise ValueError('Native encoder produced a missing/singular direction; no filling')
            path=output/f"{source['kind']}_smooth_{int(smooth)}.npz"
            np.savez_compressed(path,encoded=encoded,source_points_m=points)
            rows.append({'kind':source['kind'],'smooth':smooth,'source':source,'fixture':asset(path),'frames':len(points)})
        if source['kind']=='known':
            for axis in range(3):
                a=receipt['labels'].index(f'micro/15/{axis}/-1');b=receipt['labels'].index(f'micro/15/{axis}/+1')
                p0=np.repeat(points[a:a+1],2,axis=0);p1=np.repeat(points[b:b+1],2,axis=0)
                q0=engine.inverse_kinematics_np(p0,r['config']['face_joint_indices'],smooth_forward=True)
                q1=engine.inverse_kinematics_np(p1,r['config']['face_joint_indices'],smooth_forward=True)
                proof.append({'axis':axis,'source_pose_indices':[a,b],
                    'source_22_point_max_difference_m':float(np.max(abs(p0-p1))),
                    'encoded_field_max_difference':float(np.max(abs(q0-q1))),
                    'independent_native_head_matrix_difference':float(np.linalg.norm(rotations[a,15]-rotations[b,15])),
                    'independent_head_rotation_changed':bool(not np.array_equal(rotations[a,15],rotations[b,15]))})
    checked(registration,True)
    write_new(output/'index.json',{'registration':asset(registration),'rows':rows,'head_information_loss':proof,
        'raw_offsets':t2m_raw_offsets.tolist(),'chains':t2m_kinematic_chain,'K_fit_used':False})


def validate(registration,native_index,output):
    import opensim as osim
    from motiogen.evalkit.alignment.articulated import NativeOSIM
    r=checked(registration);native=json.loads(native_index.read_text());verify_asset(native['registration'])
    if native['registration']!=asset(registration):raise ValueError('Wrong native evidence')
    if [(s['kind'],s['smooth']) for s in native['rows']]!=[(s['kind'],v) for s in r['sources'] for v in (False,True)]:
        raise ValueError('Incomplete predeclared source/smoothing roster')
    osim.Logger.setLevelString('error');output.mkdir(parents=True,exist_ok=False)
    actor=json.loads(Path(r['known_source_osim']['path']).read_text());engine=NativeOSIM(actor)
    parents=position_parents(native['chains']);rotation_parents=orientation_parents(native['chains']);rows=[];osim_points={}
    for source in r['sources']:
        with np.load(source['fixture']['path']) as z:
            osim_points[source['kind']]=engine.evaluate(z['angles_rad'],z['root_m'],body_names=r['config']['names'])[...,:3,3]
    for row in native['rows']:
        verify_asset(row['fixture'])
        with np.load(row['fixture']['path']) as z:encoded=z['encoded'];points=z['source_points_m']
        frames=compose_bone_frames(cont6d_matrix(encoded),rotation_parents)
        directions=bone_directions(frames,native['raw_offsets']);raw=point_directions(points,parents)
        reference=point_directions(osim_points[row['kind']],parents)
        bound=encoder_direction_bound(points,native['raw_offsets'],parents)
        source_error=np.linalg.norm(directions-raw,axis=-1);osim_error=np.linalg.norm(directions-reference,axis=-1)
        rows.append({'kind':row['kind'],'smooth':row['smooth'],'frames':row['frames'],
            'status':'passed' if np.all(source_error<=bound) and np.all(osim_error<=bound) else 'failed',
            'source_direction_max_chord_error':float(source_error.max()),'osim_direction_max_chord_error':float(osim_error.max()),
            'maximum_bound_ratio':float(np.max(np.maximum(source_error,osim_error)/bound)),
            'bound_basis':'Frozen input-conditioned float32 encoder operation budget; no biological allowance'})
    proof=native['head_information_loss']
    loss_detected=all(p['source_22_point_max_difference_m']==0 and p['encoded_field_max_difference']==0
                      and p['independent_head_rotation_changed'] for p in proof) and len(proof)==3
    exported={}
    for method,ref in r['native_rotation_indexes'].items():
        index=json.loads(Path(ref['path']).read_text());items=[]
        for row in index['rows'][1:]:
            with np.load(row['fixture']['path']) as z:observations=observe(z['features'],native['chains'],native['raw_offsets'])
            path=output/(method+'_'+row['id']+'_observations.npz');np.savez_compressed(path,**observations)
            items.append({'id':row['id'],'frames':row['frames'],'input_fixture':row['fixture'],'observations':asset(path)})
        exported[method]=items
    descriptor={'schema':'humanml-observable-map-v1','world':'native right-handed Y-up metres',
        'names':r['config']['names'],'position_channels':'RIC-derived joint origins',
        'direction_pairs':[{'from':r['config']['names'][parents[j]],'to':r['config']['names'][j],
            'source':'encoded incoming bone direction','independent_axial_rotation':False} for j in range(1,22)],
        'native_gauge_matrices_retained':True,'gauge_matrices_are_anatomical_body_rotations':False,
        'point_and_rotation_channels_may_disagree':'Preserved separately; neither rewrites the other or gains priority from reference scores.',
        'calibrated_actor_geometry':None,'target_actor_must_be_explicitly_bound':True,
        'full_SE3_qualified':False,'K_allowed':False}
    write_new(output/'mapping.json',descriptor)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'native':asset(native_index),'rows':rows,
        'head_information_loss':proof,'head_rotation_loss_independently_demonstrated':loss_detected,
        'direction_semantics_passed':all(x['status']=='passed' for x in rows),
        'mapping':asset(output/'mapping.json'),'actual_observation_exports':exported,
        'scope':'Direction semantics tested on a separately verified real SMPL-X asset in OSIM. This asset is not substituted for either HumanML method\'s actor. No numerical gauge is promoted to anatomical body rotation.',
        'A_passed':False,'k2_0_allowed':False,'K_fit_used':False})
    print(json.dumps({'directions_passed':all(x['status']=='passed' for x in rows),'head_loss_demonstrated':loss_detected,
        'source_states':sum(x['frames'] for x in rows if not x['smooth']),
        'exported_actual_frames':sum(x['frames'] for items in exported.values() for x in items)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','native','validate'])
    for name in ('config','registration','native_index'):p.add_argument('--'+name.replace('_','-'),type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.native_index.resolve(),a.output.resolve())
