#!/usr/bin/env python
"""Independent checks of SOMA BVH rest frames and CLoSD physical DOF storage."""
from __future__ import annotations
import argparse
import importlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.articulated import NativeOSIM
from motiogen.evalkit.alignment.bvh_source import read
from motiogen.evalkit.alignment.transforms import numerical_precision


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());prior=json.loads(Path(cfg['recording_registration']).read_text())
    paths={Path(ref['path']) for ref in prior['identity']}
    paths.update((Path(__file__),config,Path(cfg['recording_registration']),ROOT/'utils/motion_retarget/bvh.py',
                  ROOT/'utils/motiogen/degradation/reference.py'))
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    specs=[s for s in prior['methods'] if s['method'] in ('closd','kimodo')]
    for s in specs:
        for site in (Path(s['python']).parent.parent/'lib').glob('python*/site-packages'):
            for name in ('bvhio','SpatialTransform','glm','pyglm'):
                paths.update(p for p in (site/name).rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    refs=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix=='.py':
            d=snapshot/p.relative_to(ROOT);d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,d)
    write_new(output,{'config':cfg,'methods':specs,'identity':refs,'environment':environment(),
                      'protocol':prior['protocol'],'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(refs),flush=True)


def native(registration,output):
    import torch
    r=json.loads(registration.read_text());spec=next(s for s in r['methods'] if s['method']=='kimodo')
    if Path(sys.executable).resolve()!=Path(spec['python']).resolve():raise ValueError('Wrong native environment')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);(output/'tmp').mkdir();tempfile.tempdir=str(output/'tmp')
    sys.path.insert(0,spec['repository']);torch.set_num_threads(1)
    namespace=importlib.machinery.ModuleSpec('kimodo',loader=None,is_package=True)
    namespace.submodule_search_locations=[str(Path(spec['repository'])/'kimodo')]
    sys.modules['kimodo']=importlib.util.module_from_spec(namespace)
    from kimodo.skeleton.definitions import SOMASkeleton77
    from kimodo.exports.bvh import motion_to_bvh
    sk=SOMASkeleton77().double();samples=[]
    with np.load(spec['asset_fixture']) as z:
        q=z['angles_rad'];root=z['root_m']
    probes=Rotation.from_euler('XYZ',q.reshape(-1,3)).as_matrix().reshape(-1,77,3,3)
    with np.load(spec['sample']['input']) as z:
        real=z['local_rot_mats'].astype(float);root_real=z['root_positions'].astype(float)
    for name,local,p in (('known',probes,root),('real',real,root_real)):
        local=torch.tensor(local);p=torch.tensor(p)
        with torch.no_grad():rot,pos,_=sk.fk(local,p)
        ref=output/(name+'.npz');np.savez_compressed(ref,positions=pos.numpy(),rotations=rot.numpy(),root=p.numpy())
        for standard in (False,True):
            path=output/(name+('_standard' if standard else '_seed')+'.bvh')
            path.write_text(motion_to_bvh(local,p,skeleton=sk,fps=30.,standard_tpose=standard))
            samples.append({'name':name,'standard':standard,'bvh':asset(path),'reference':asset(ref)})
    write_new(output/'receipt.json',{'registration':asset(registration),'samples':samples,
        'names':sk.bone_order_names,'global_rot_offsets':sk.global_rot_offsets.numpy().tolist(),
        'source_rotation_dtype':'float64 replay of stored native matrices',
        'writer_precision':'bvhio.writeBvh(percision=6), cm and degrees; PyGLM float32 intermediates retained'})
    for ref in r['identity']:verify_asset(ref)
    print('exported',len(samples),flush=True)


def validate(registration,fixture,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False)
    cr=next(s for s in r['methods'] if s['method']=='closd')
    actor=json.loads(Path(cr['actor_receipt']).read_text());evaluator=NativeOSIM(actor)
    raw=Path(cr['sample']['input']).parent/'native_physics.npz'
    with np.load(raw) as z:
        positions=z['joints'].astype(float);quats=z['rotations_xyzw'].astype(float);dof=z['dof_positions'].astype(float)
    root_rot=Rotation.from_quat(quats[:,0]).as_euler('XYZ')
    local_q=Rotation.from_rotvec(dof.reshape(-1,3)).as_euler('XYZ').reshape(-1,23,3)
    pred=evaluator.evaluate(np.concatenate([root_rot[:,None],local_q],axis=1),positions[:,0])
    ref_rot=Rotation.from_quat(quats.reshape(-1,4)).as_matrix().reshape(-1,24,3,3)
    ce=np.linalg.norm(pred[...,:3,3]-positions,axis=-1)
    ca=Rotation.from_matrix((pred[...,:3,:3].swapaxes(-1,-2)@ref_rot).reshape(-1,3,3)).magnitude().reshape(-1,24)
    precision=numerical_precision(**r['protocol']['precision']['float32'])
    closd={'frames':len(positions),'translation_max_m':float(ce.max()),'rotation_max_rad':float(ca.max()),
           'passed_engineering_check':bool(np.all(ce<=precision.translation_m) and np.all(ca<=precision.rotation_rad)),
           'policy':'Native 69 values are rotation vectors in source body order, not three Euler rotations; root quaternion is separate',
           'pose_groups':{f'third_{i}':{'translation_max_m':float(ce[ids].max()),'rotation_max_rad':float(ca[ids].max())}
                          for i,ids in enumerate(np.array_split(np.arange(len(ce)),3))}}
    receipt=json.loads((fixture/'receipt.json').read_text())
    if receipt['registration']!=asset(registration):raise ValueError('Wrong BVH fixture binding')
    kr=next(s for s in r['methods'] if s['method']=='kimodo');ka=json.loads(Path(kr['actor_receipt']).read_text())
    ke=NativeOSIM(ka);rows=[];basis=np.asarray(receipt['global_rot_offsets'])
    from motiogen.evalkit.alignment.probes import local_rotations
    for sample in receipt['samples']:
        for key in ('bvh','reference'):verify_asset(sample[key])
        source=read(Path(sample['bvh']['path']).read_bytes(),sample['bvh']['path'],scene_roots=('Root',))
        if source['names']!=receipt['names']:raise ValueError('SOMA BVH joint semantics changed')
        source_r=source['reference'][...,:3,:3]
        standard_r=source_r if sample['standard'] else source_r@basis.swapaxes(-1,-2)
        q=Rotation.from_matrix(local_rotations(standard_r,ka['geometry']['parents']).reshape(-1,3,3)).as_euler('XYZ').reshape(-1,77,3)
        pk=ke.evaluate(q,source['root_translation_m'])
        with np.load(sample['reference']['path']) as z:ref_p=z['positions'];ref_r=z['rotations']
        p=np.linalg.norm(pk[...,:3,3]-ref_p,axis=-1)
        rr=Rotation.from_matrix((pk[...,:3,:3].swapaxes(-1,-2)@ref_r).reshape(-1,3,3)).magnitude()
        raw_geometry=np.linalg.norm(source['reference'][...,:3,3]-ref_p,axis=-1)
        rows.append({'name':sample['name'],'standard_tpose':sample['standard'],'frames':len(p),
                     'osim_vs_original_position_max_m':float(p.max()),'osim_vs_original_rotation_max_rad':float(rr.max()),
                     'bvh_declared_geometry_vs_original_position_max_m':float(raw_geometry.max()),
                     'passed_engineering_check':bool(np.all(p<=precision.translation_m) and np.all(rr<=precision.rotation_rad) and np.all(raw_geometry<=precision.translation_m)),
                     'mapping':'Identity' if sample['standard'] else 'R_source @ frozen global_rot_offsets.T',
                     'no_frame_selection':True})
    write_new(output/'result.json',{'registration':asset(registration),'closd':closd,'kimodo':rows,
        'precision':vars(precision),'precision_status':'Engineering diagnostic; exporter quantization and transcendental rounding require formal source-operation audit',
        'actor_A_qualified':False,'k2_0_allowed':False,'k_fit_used':False})
    for ref in r['identity']:verify_asset(ref)
    print(json.dumps({'closd':closd,'kimodo':rows}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','native','validate']);p.add_argument('--config',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--fixture',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.fixture.resolve(),a.output.resolve())


if __name__=='__main__':main()
