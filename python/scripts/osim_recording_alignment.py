#!/usr/bin/env python
"""Replay actual baseline recordings through native assets and frozen OSIM.

Source positions remain independent observations. A predictor's separate point
and rotation channels are never silently replaced by a pose-model FK result.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.probes import local_rotations
from motiogen.evalkit.alignment.articulated import NativeOSIM,assess_transfer
from motiogen.evalkit.alignment.transforms import numerical_precision

# Explicit world basis. Native local segment frames are not conjugated.
Z_TO_Y=np.array([[1.,0,0],[0,0,1],[0,-1,0]])
CLOSD_POINTS=['Pelvis','L_Hip','R_Hip','Torso','L_Knee','R_Knee','Spine','L_Ankle','R_Ankle',
              'Chest','L_Toe','R_Toe','Neck','L_Thorax','R_Thorax','Head','L_Shoulder','R_Shoulder',
              'L_Elbow','R_Elbow','L_Wrist','R_Wrist']


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files if k not in ('metadata','config')}


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text())
    base=json.loads(Path(cfg['asset_registration']).read_text())
    inventory=json.loads(Path(cfg['reader_registration']).read_text())['baseline_reader_inventory']
    specs=[];paths={config,Path(__file__),Path(cfg['asset_registration']),Path(cfg['reader_registration'])}
    # Refresh implementation identities for this new experiment, while checking
    # actual model assets against their original registration. No old record is edited.
    paths.update(Path(r['path']) for r in base['identity'])
    paths.update((ROOT/'utils/motiogen/evalkit/k').rglob('*.py'))
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update(ROOT/p for p in ('utils/motiogen/motion.py','python/scripts/osim_native_fixture.py',
                                  'python/scripts/osim_alignment.py','config/evalkit_k4_20261117/input.json'))
    for spec in base['methods']:
        method=spec['method'];source=next(s for s in inventory if s['method']==method)
        for ref in spec['model_assets']:verify_asset(ref)
        for p,sha in source['input_files'].items():
            verify_asset({'path':p,'sha256':sha});paths.add(Path(p))
        folder=ROOT/cfg['asset_results']/('osim_v2_kimodo' if method=='kimodo' else 'osim_v1_'+method)
        model_path=folder/'actor.actor.json';model=json.loads(model_path.read_text());verify_asset(model['model'])
        fixture=ROOT/cfg['asset_results']/('native_v2_kimodo' if method=='kimodo' else 'native_v1_'+method)/'fixture.npz'
        paths.update((model_path,Path(model['model']['path']),fixture))
        specs.append(dict(spec,sample=source,actor_receipt=str(model_path),asset_fixture=str(fixture)))
    if cfg.get('chois_shape_source'):paths.add(Path(cfg['chois_shape_source']))
    for spec in specs:
        run=Path(spec['sample']['input']).parent
        if spec['method']=='primal':run=run.parent
        for name in ('config.json','scenario.json','implementation.json','asset_receipts.json','stdout.log'):
            if (run/name).is_file():paths.add(run/name)
    refs=[asset(p) for p in sorted(paths) if p.is_file()]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix=='.py':
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'config':cfg,'methods':specs,'identity':refs,'environment':environment(),
                      'protocol':base['protocol'],'data_use':'Existing exposed real recordings; no blind or cross-action qualification',
                      'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(refs),flush=True)


def source_states(spec,config):
    method=spec['method'];path=Path(spec['sample']['input']);m=arrays(path)
    fixture=arrays(spec['asset_fixture']);parents=fixture['parents'];neutral=fixture['positions_m'][0]
    source_positions=None;stored_rotations=None;metadata={};basis=np.eye(3)
    if method=='kimodo':
        raw_local=m['local_rot_mats'];root=m['root_positions'];source_positions=m['posed_joints']
        stored_rotations=m['global_rot_mats'];point_indices=np.arange(len(parents))
    elif method=='ardy':
        source_positions=m['joints']@Z_TO_Y.T
        stored_rotations=Z_TO_Y@m['global_rotations'];root=source_positions[:,0]
        raw_local=local_rotations(stored_rotations,parents);point_indices=np.arange(len(parents))
    elif method=='closd':
        a=arrays(path.parent/'native_physics.npz');source_positions=a['joints']
        stored_rotations=Rotation.from_quat(a['rotations_xyzw'].reshape(-1,4)).as_matrix().reshape(-1,len(parents),3,3)
        raw_local=local_rotations(stored_rotations,parents);root=source_positions[:,0];basis=Z_TO_Y
        point_indices=np.arange(len(parents));metadata['dof_positions_checked']=False
        metadata['source_body_names']=a['body_names'].tolist()
    elif method=='dart':
        a=arrays(path.parent/'smplx_params.npz')
        if str(a['gender'])!=spec['gender'] or not np.array_equal(a['betas'],np.broadcast_to(spec['shape'],a['betas'].shape)):
            raise ValueError('Actual DART shape/gender differs from frozen native actor')
        raw_local=np.concatenate([a['global_orient'][:,None],a['body_pose']],axis=1)
        root=a['transl'];source_positions=m['joints'];basis=Z_TO_Y;point_indices=np.arange(22)
        metadata['position_channel']='Native predicted joints, not asserted to equal pose-model FK'
    elif method=='primal':
        pose=m['pose'][0];root=pose[:,:3];source_positions=m['joints'][0];point_indices=np.arange(22)
        raw_local=Rotation.from_rotvec(pose[:,3:].reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
        metadata['shape_origin']='Registered original run: neutral zero shape; raw pose file has no shape field'
    elif method=='chois':
        import joblib
        rows=[v for v in joblib.load(config['chois_shape_source']).values()
              if v['seq_name']==config['chois_sequence']]
        if not rows or any(str(np.asarray(v['gender']).item())!=spec['gender'] or
                           not np.array_equal(np.asarray(v['betas']).reshape(-1),spec['shape']) for v in rows):
            raise ValueError('Actual CHOIS sequence shape/gender differs from frozen native actor')
        a=arrays(path.parent/'raw/native_prediction.npz');source_positions=a['joints'];stored_rotations=a['global_rotations']
        raw_local=local_rotations(stored_rotations,parents[:22]);root=source_positions[:,0]-neutral[0]
        # Native trainer appends middle-finger anchors 28/43, not wrist origins.
        point_indices=np.array(list(range(22))+[28,43]);basis=Z_TO_Y
        metadata.update(shape_source=asset(config['chois_shape_source']),sequence=config['chois_sequence'],
                        root_policy='Observed root minus frozen neutral root; no body-geometry fit',
                        position_channel='Native predicted joint positions; additional middle-finger points remain distinct')
    else:raise ValueError(method)
    # Matrix-to-coordinate conversion is explicit and its discrepancy is retained.
    # The original matrices/points are preserved for a separate representation test.
    proper=Rotation.from_matrix(raw_local.reshape(-1,3,3)).as_matrix().reshape(raw_local.shape)
    metadata['maximum_local_matrix_reexpression_change']=float(np.max(np.abs(proper-raw_local)))
    q=Rotation.from_matrix(proper.reshape(-1,3,3)).as_euler('XYZ').reshape(-1,len(proper[0]),3)
    states={'local_rotations':proper,'angles_rad':q,'root_m':np.asarray(root,float)}
    observations={'positions_m':source_positions,'point_indices':point_indices,'world_to_reader':basis}
    if stored_rotations is not None:observations['stored_rotations']=stored_rotations
    return states,observations,metadata


def native(registration,method,output):
    import torch
    from osim_native_fixture import nvidia,smpl,closd
    r=json.loads(registration.read_text());spec=next(s for s in r['methods'] if s['method']==method)
    if Path(sys.executable).resolve()!=Path(spec['python']).resolve():raise ValueError('Wrong native environment')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    states,observations,source_receipt=source_states(spec,r['config'])
    fn=nvidia if method in ('ardy','kimodo') else closd if method=='closd' else smpl
    names,parents,offsets,states,p,rot,metadata=fn(spec,r['protocol'],states)
    saved=output/'fixture.npz'
    np.savez_compressed(saved,angles_rad=states['angles_rad'],root_m=states['root_m'],
                        native_positions_m=p,native_rotations=rot,offsets_m=offsets,**observations)
    write_new(output/'receipt.json',{'method':method,'names':list(names),'fixture':asset(saved),
                                   'native':metadata,'source_conversion':source_receipt,'registration':asset(registration)})
    for ref in r['identity']:verify_asset(ref)
    print('native',method,len(p),flush=True)


def validate(registration,method,fixture,output):
    from osim_alignment import environment
    from motiogen.evalkit.k.motion import load
    r=json.loads(registration.read_text());spec=next(s for s in r['methods'] if s['method']==method)
    if environment()!=r['environment']:raise ValueError('Wrong OSIM environment')
    for ref in r['identity']:verify_asset(ref)
    receipt=json.loads((fixture/'receipt.json').read_text());verify_asset(receipt['fixture'])
    if receipt['registration']!=asset(registration):raise ValueError('Native fixture has another registration')
    a=arrays(receipt['fixture']['path']);actor=json.loads(Path(spec['actor_receipt']).read_text())
    if not np.array_equal(a['offsets_m'],np.asarray(actor['geometry']['offsets_m'])):
        raise ValueError('Real recording replay changed the frozen actor geometry')
    pred=NativeOSIM(actor).evaluate(a['angles_rad'],a['root_m'])
    ref=np.tile(np.eye(4),pred.shape[:2]+(1,1));ref[...,:3,:3]=a['native_rotations'];ref[...,:3,3]=a['native_positions_m']
    precision=numerical_precision(**r['protocol']['precision'][receipt['native']['dtype']])
    replay=assess_transfer(pred,ref,receipt['names'],precision)
    point_error=np.linalg.norm(a['native_positions_m'][:,a['point_indices']]-a['positions_m'],axis=-1)
    reader=load(spec['sample']['input'],method,config=ROOT/'config/evalkit_k4_20261117/input.json')
    reference_points=a['positions_m']@a['world_to_reader'].T
    if method=='closd':
        source_names=receipt['source_conversion']['source_body_names']
        reference_points=reference_points[:,[source_names.index(n) for n in CLOSD_POINTS]]
    if reader.positions.shape!=reference_points.shape:raise ValueError('Actual reader lost or invented point channels')
    read_error=np.linalg.norm(reader.positions-reference_points,axis=-1)
    observed_rot=a.get('stored_rotations',a['native_rotations'][:,:22])
    expected_rot=a['world_to_reader']@observed_rot
    rot_error=Rotation.from_matrix((reader.rotations.swapaxes(-1,-2)@expected_rot).reshape(-1,3,3)).magnitude()
    output.mkdir(parents=True,exist_ok=False)
    result={'method':method,'registration':asset(registration),'source_fixture':asset(fixture/'receipt.json'),
            'actor':asset(spec['actor_receipt']),'frames':len(pred),'native_to_frozen_osim':replay,
            'actual_reader':{'point_max_m':float(read_error.max()),'rotation_max_rad':float(rot_error.max()),
                             'point_exact':bool(np.array_equal(reader.positions,reference_points)),
                             'position_channels':reader.names,'rotation_channels':reader.rotation_names},
            'source_points_vs_native_asset_FK':{'maximum_m':float(point_error.max()),
                    'per_channel_maximum_m':point_error.max(0).tolist(),
                    'meaning':'Consistency diagnostic, not a measurement error bound. Separate predictor channels are retained.'},
            'source_conversion':receipt['source_conversion'],'actor_A_qualified':False,'k2_0_allowed':False,
            'scope':'Existing actual recording and known native coordinates, no K fit. Engineering precision and identity scope only; ROM, physiological frames and cross-action acceptance still required.'}
    write_new(output/'result.json',result)
    for frozen in r['identity']:verify_asset(frozen)
    print(json.dumps({'method':method,'sdk_to_osim':replay['status'],'reader_point_max_m':float(read_error.max()),
                      'reader_rotation_max_rad':float(rot_error.max()),'source_pose_consistency_m':float(point_error.max())}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','native','validate']);p.add_argument('--config',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--method');p.add_argument('--fixture',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.method,a.output.resolve())
    else:validate(a.registration.resolve(),a.method,a.fixture.resolve(),a.output.resolve())


if __name__=='__main__':main()
