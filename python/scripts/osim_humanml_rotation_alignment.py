#!/usr/bin/env python
"""Validate retained native HumanML rotation fields without anatomical promotion."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import warnings
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.humanml_rotations import decode_local,orientation_parents,compose_bone_frames,native_roundoff_bound


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
        ('__init__.py','artifacts.py','humanml_rotations.py','point_sources.py','articulated.py','transforms.py'))
    methods={};environments={}
    for name,spec in cfg['methods'].items():
        rows=[]
        if name=='motionlcm':
            directory=Path(spec['collection']);generation=json.loads((directory/'generation.json').read_text())
            paths.update(directory/n for n in ('generation.json','load_receipt.json','implementation.json','asset_receipts.json','upstream_config.json'))
            load=json.loads((directory/'load_receipt.json').read_text())
            if load['strict_load'] is not True or load['controlnet'] is not False:raise ValueError('Wrong source checkpoint variant')
            for row in generation['rows']:
                if row['status']!='success':raise ValueError('Collection has a failed case; preserve it explicitly before registration')
                folder=Path(row['output']);rows.append({'id':folder.name,'raw':asset(folder/'native.npz'),
                    'motion':asset(folder/'motion.npz'),'frames':row['actual_frames'],'variant':'native_text_checkpoint'})
            if len(rows)!=cfg['required_motionlcm_cases']:raise ValueError('Incomplete original MotionLCM collection')
        else:
            rows=[{'id':'registered_original_demo','raw':asset(spec['raw']),'motion':asset(spec['motion']),
                   'frames':196,'variant':'original_native_demo'}]
        for row in rows:paths.update(Path(row[k]['path']) for k in ('raw','motion'))
        paths.update(Path(spec[k]) for k in ('python','mean','std'))
        paths.update((Path(spec['repository'])/spec['source_directory']).rglob('*.py'))
        paths.update((Path(spec['rotation_reference']['repository'])/spec['rotation_reference']['source_directory']).rglob('*.py'))
        methods[name]={'spec':spec,'records':rows}
        environments[name]=json.loads(subprocess.run([spec['python'],'-B','-c',
            'import json,sys; sys.path.insert(0,sys.argv[1]); from osim_alignment import environment; print(json.dumps(environment()))',
            str(ROOT/'python/scripts')],text=True,capture_output=True,check=True).stdout)
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snap/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'humanml-native-rotation-registration-v1','config':cfg,'methods':methods,
        'identity':refs,'environment':environment(),'native_environments':environments,
        'scope':'Complete available source rotation channels, SDK rotation response and OpenSim rotation operator only. No substituted actor geometry, physical twist, or complete SE3 certificate.',
        'legacy_point_only_runs_restored':False,'k_fit_used':False,'k2_0_allowed':False})


def checked(path,method=None):
    from osim_alignment import environment
    r=json.loads(path.read_text());expected=r['environment'] if method is None else r['native_environments'][method]
    if environment()!=expected:raise ValueError('Wrong frozen numerical environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def native(registration,method,output):
    import torch
    r=checked(registration,method);m=r['methods'][method];spec=m['spec'];sys.path.insert(0,spec['repository'])
    torch.set_num_threads(1)
    process=importlib.import_module(spec['decoder']);prefix=spec['decoder'].rsplit('.scripts.',1)[0]
    parameter=importlib.import_module(prefix+'.utils.paramUtil')
    reference=spec['rotation_reference'];sys.path.insert(0,reference['repository'])
    rotation_prefix=reference['module_prefix']
    quaternion=importlib.import_module(rotation_prefix+'.common.quaternion')
    Skeleton=importlib.import_module(rotation_prefix+'.common.skeleton').Skeleton
    reference_parameter=importlib.import_module(rotation_prefix+'.utils.paramUtil')
    if (parameter.t2m_kinematic_chain!=reference_parameter.t2m_kinematic_chain or
            not np.array_equal(parameter.t2m_raw_offsets,reference_parameter.t2m_raw_offsets)):
        raise ValueError('Shared format reference does not have the method\'s declared HumanML topology')
    chains=parameter.t2m_kinematic_chain;parents=orientation_parents(chains)
    position_parents=[-1]+[0]*21
    for c in chains:
        for a,b in zip(c[:-1],c[1:]):position_parents[b]=a
    output.mkdir(parents=True,exist_ok=False);rows=[]
    rng=np.random.default_rng(r['config']['seed']);known=np.zeros((r['config']['known_numeric_states'],263),np.float32)
    known[:,0]=rng.uniform(-.1,.1,len(known));known[:,3]=1
    # Independent orthonormal fixtures include arbitrary rotations on every
    # branch; they are numerical operator probes, not a replacement real rig.
    q,_=np.linalg.qr(rng.normal(size=(len(known),21,3,3)));q[...,2]*=np.linalg.det(q)[...,None]
    known[:,67:193]=np.concatenate([q[...,0],q[...,1]],axis=-1).reshape(len(known),126)
    records=[{'id':'known_numeric_states','features':known}]+m['records']
    mean=torch.tensor(np.load(spec['mean']),dtype=torch.float32);std=torch.tensor(np.load(spec['std']),dtype=torch.float32)
    for row in records:
        if 'features' in row:f=torch.from_numpy(row['features'])
        else:
            if method=='motionlcm':
                with np.load(row['raw']['path']) as z:normalized=z['normalized_features'].copy()
            else:normalized=np.load(row['raw']['path']).reshape(-1,263)
            f=torch.tensor(normalized,dtype=torch.float32)*std+mean
            if len(f)!=row['frames']:raise ValueError('Raw rotation and point clocks differ')
        root,root_position=process.recover_root_rot_pos(f)
        encoded=torch.cat([quaternion.quaternion_to_cont6d(root)[:,None],f[:,67:193].reshape(-1,21,6)],dim=1)
        local=quaternion.cont6d_to_matrix(encoded)
        # Obtain each global basis from three independent unit-offset responses
        # of the registered format SDK FK, including its branch reset rule.
        # MotionLCM exports the full format but only ships a RIC point decoder;
        # its rotation reference is explicitly shared HumanML, not an invented
        # native MotionLCM rotation consumer.
        skeleton=Skeleton(torch.tensor(parameter.t2m_raw_offsets,dtype=torch.float32),chains,'cpu')
        basis=[]
        for axis in range(3):
            offsets=torch.zeros(22,3);offsets[1:,axis]=1;skeleton.set_offset(offsets)
            points=skeleton.forward_kinematics_cont6d(encoded,torch.zeros(len(f),3))
            columns=points[:,1:]-points[:,position_parents[1:]]
            basis.append(torch.cat([local[:,0,:,axis][:,None],columns],dim=1).numpy())
        world=np.stack(basis,axis=-1)
        path=output/(row['id']+'.npz')
        np.savez_compressed(path,features=f.numpy(),native_local=local.numpy(),native_bone_frames=world,
                            native_ric=process.recover_from_ric(f,22).numpy())
        rows.append({k:v for k,v in row.items() if k!='features'} | {'fixture':asset(path),'frames':len(f)})
    checked(registration,method)
    write_new(output/'index.json',{'registration':asset(registration),'method':method,'rows':rows,
        'chains':chains,'orientation_parents':parents,'position_parents':position_parents,
        'native_implementation':{'process':asset(process.__file__),'quaternion':asset(quaternion.__file__),
                                 'skeleton':asset(sys.modules[rotation_prefix+'.common.skeleton'].__file__)},
        'rotation_reference':reference,
        'reference_kind':'Registered HumanML SDK frame responses; synthetic unit offsets isolate rotations and never claim real actor geometry. MotionLCM has no shipped rotation FK consumer.',
        'K_used':False})
    print(method,'native cases',len(rows)-1,'actual frames',sum(x['frames'] for x in rows[1:]),flush=True)


def rotation_operator(names,parents,path):
    import opensim as osim
    model=osim.Model();model.setName('HumanML_rotation_operator_NOT_actor');bodies=[];coordinates=[]
    for i,name in enumerate(names):
        body=osim.Body(name,1.,osim.Vec3(0),osim.Inertia(1.));st=osim.SpatialTransform();labels=[]
        for k in range(6):
            axis=st.updTransformAxis(k);axis.setAxis(osim.Vec3(*np.eye(3)[k%3]))
            if k<3:
                label=f'{name}_r{k}';a=osim.ArrayStr();a.append(label);axis.setCoordinateNames(a)
                axis.set_function(osim.LinearFunction(1.,0.));labels.append(label)
            else:axis.set_function(osim.Constant(0.))
        parent=model.getGround() if parents[i]==-1 else bodies[parents[i]]
        joint=osim.CustomJoint('operator_'+name,parent,osim.Vec3(0),osim.Vec3(0),body,osim.Vec3(0),osim.Vec3(0),st)
        model.addBody(body);model.addJoint(joint);bodies.append(body);coordinates.append(labels)
    model.finalizeConnections();model.initSystem();model.printToXML(str(path))
    return {'model':asset(path),'geometry':{'names':names},'coordinates':coordinates,
            'role':'rotation_operator_probe_not_an_actor_model'}


def validate(registration,method,fixtures,output):
    import opensim as osim
    from scipy.spatial.transform import Rotation
    from motiogen.evalkit.alignment.articulated import NativeOSIM
    from motiogen.evalkit.alignment.point_sources import decode_humanml_ric,ric_roundoff_bound
    from motiogen.evalkit.alignment.transforms import numerical_precision
    r=checked(registration);native=json.loads(fixtures.read_text())
    if native['registration']!=asset(registration) or native['method']!=method:raise ValueError('Wrong raw source/SDK binding')
    if len(native['rows'])!=len(r['methods'][method]['records'])+1:raise ValueError('Incomplete real source roster')
    expected=r['methods'][method]['records']
    if native['rows'][0]['id']!='known_numeric_states' or any(
        any(a[k]!=b[k] for k in ('id','raw','motion','frames','variant'))
        for a,b in zip(native['rows'][1:],expected)):
        raise ValueError('Native fixture source roster differs from the frozen original records')
    parents=native['orientation_parents'];output.mkdir(parents=True,exist_ok=False);osim.Logger.setLevelString('error')
    operator=rotation_operator(r['config']['names'],parents,output/'rotation_operator.osim');engine=NativeOSIM(operator)
    precision=numerical_precision(dtype='float64',operations=4096,coordinate_scale_m=100.)
    rows=[];negative_controls={}
    for row in native['rows']:
        verify_asset(row['fixture'])
        with np.load(row['fixture']['path']) as z:f=z['features'];ref_local=z['native_local'];ref=z['native_bone_frames'];ric=z['native_ric']
        if 'raw' in row:
            spec=r['methods'][method]['spec']
            if method=='motionlcm':
                with np.load(row['raw']['path']) as z:normalized=z['normalized_features'].copy()
            else:normalized=np.load(row['raw']['path']).reshape(-1,263)
            independently_denormalized=(normalized.astype(np.float32)*np.load(spec['std']).astype(np.float32)
                                        +np.load(spec['mean']).astype(np.float32))
            if not np.array_equal(f,independently_denormalized):
                raise ValueError('Rotation fixture differs from the independently decoded original 263 channels')
        local=decode_local(f);world=compose_bone_frames(local,parents);local_bound,world_bound=native_roundoff_bound(f,parents)
        le=np.linalg.norm(local-ref_local,axis=(-1,-2));ge=np.linalg.norm(world-ref,axis=(-1,-2))
        with warnings.catch_warnings(record=True):angles=Rotation.from_matrix(local.reshape(-1,3,3)).as_euler('XYZ').reshape(len(f),22,3)
        calculated=engine.evaluate(angles,np.zeros((len(f),3)))[...,:3,:3]
        oe=np.linalg.norm(calculated-world,axis=(-1,-2))
        pe=np.linalg.norm(decode_humanml_ric(f)-ric,axis=-1)
        if row['id']=='known_numeric_states':
            changed=local.copy();changed[:,15]=np.eye(3)
            negative_controls['dropped_head_rotation_detected']=bool(np.any(np.linalg.norm(changed-ref_local,axis=(-1,-2))>local_bound))
            negative_controls['transposed_rotation_detected']=bool(np.any(np.linalg.norm(local.swapaxes(-1,-2)-ref_local,axis=(-1,-2))>local_bound))
            wrong_tree=compose_bone_frames(local,native['position_parents'])
            negative_controls['wrong_rotation_parent_tree_detected']=bool(np.any(np.linalg.norm(wrong_tree-ref,axis=(-1,-2))>world_bound))
            changed=local.copy();changed[:,0]=local[:,0].swapaxes(-1,-2)
            negative_controls['wrong_root_heading_sign_detected']=bool(np.any(np.linalg.norm(changed-ref_local,axis=(-1,-2))>local_bound))
        export=None
        if 'motion' in row:
            verify_asset(row['motion'])
            with np.load(row['motion']['path']) as z:saved=z['joints'];fps=float(z['fps']);names=z['joint_names'].tolist()
            if fps!=20 or names!=r['config']['names'] or len(saved)!=len(f):raise ValueError('Original export identity or time/point fields differ')
            expected=ric@np.array([[1,0,0],[0,0,-1],[0,1,0]]).T
            error=np.linalg.norm(expected-saved,axis=-1);export={'maximum_m':float(error.max()),'passed':bool(np.all(error<=ric_roundoff_bound(f)[:,None]))}
        passed=bool(np.all(le<=local_bound) and np.all(ge<=world_bound) and np.all(oe<=precision.matrix_element)
                    and np.all(pe<=ric_roundoff_bound(f)[:,None]) and (export is None or export['passed']))
        rows.append({'id':row['id'],'frames':len(f),'status':'passed' if passed else 'failed',
            'native_local_matrix_max':float(le.max()),'native_world_matrix_max':float(ge.max()),
            'osim_operator_matrix_max':float(oe.max()),'original_point_export':export,
            'maximum_native_bound_ratio':float(max((le/local_bound).max(),(ge/world_bound).max()))})
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'native':asset(fixtures),'method':method,'rows':rows,
        'rotation_decoder_and_osim_operator_passed':all(x['status']=='passed' for x in rows) and all(negative_controls.values()),'operator':operator,
        'negative_controls':negative_controls,'raw_263_channels_independently_checked':True,
        'rotation_reference':native['rotation_reference'],
        'capabilities':{'native_rotation_channels_retained':True,'encoded_nonroot_rotation_fields':21,
            'root_rotation_semantics':'root heading-to-canonical convention; not automatically anatomical pelvis orientation',
            'orientation_tree_is_position_tree':False,'independent_anatomical_axial_rotation_proven':False,
            'full_SE3_qualified':False,'original_point_only_files_regained_rotations':False},
        'scope':'Native bone-gauge rotations and their numerical transport only. RIC positions remain a distinct generated channel. No actor geometry, anatomical/ROM or complete A promotion.',
        'A_passed':False,'k2_0_allowed':False,'K_fit_used':False})
    print(method,'rotation/operator passed',all(x['status']=='passed' for x in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','native','validate'])
    for name in ('config','registration','fixtures'):p.add_argument('--'+name,type=Path)
    p.add_argument('--method',choices=['motionlcm','omnicontrol']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.method,a.output.resolve())
    else:validate(a.registration.resolve(),a.method,a.fixtures.resolve(),a.output.resolve())
