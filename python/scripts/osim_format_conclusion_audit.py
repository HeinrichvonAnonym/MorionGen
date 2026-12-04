#!/usr/bin/env python
"""Independently recheck the existing Kimodo and CLoSD transform conventions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import NativeOSIM
from motiogen.evalkit.alignment.forensic_fk import bvh_oracle, frame_errors
from motion_retarget.bvh import parse_bvh


def read(path): return json.loads(Path(path).read_text())


def register(output):
    from osim_alignment import environment
    folder = ROOT/'develop_logs/test_runs/20261125_osim_native_formats'
    native = folder/'native_v1/receipt.json'; prior = folder/'validation_v1/result.json'
    doc = read(native); original = read(folder/'registration_v1.json')
    closd = next(s for s in original['methods'] if s['method'] == 'closd')
    actor = Path(closd['actor_receipt']); body = read(actor)
    raw = Path(closd['sample']['input']).parent/'native_physics.npz'
    paths = {Path(__file__), ROOT/'python/scripts/osim_alignment.py', native, prior,
        folder/'registration_v1.json', actor, Path(body['model']['path']), raw,
        ROOT/'utils/motion_retarget/bvh.py', ROOT/'utils/motion_retarget/rotations.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py','articulated.py','transforms.py','forensic_fk.py'))
    for row in doc['samples']:
        for name in ('bvh','reference'):
            verify_asset(row[name]); paths.add(Path(row[name]['path']))
    # The independent physics payload must be the original registered file.
    original_ref = next(x for x in original['identity'] if x['path'] == str(raw))
    verify_asset(original_ref)
    identities = [asset(p) for p in sorted(paths)]
    snap = output.with_name(output.stem+'_implementation'); snap.mkdir(parents=True, exist_ok=False)
    for ref in identities:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils'):
            dst = snap/p.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p,dst)
    write_new(output, {'native':asset(native),'prior':asset(prior),'closd_actor':asset(actor),
        'physics':original_ref,'identity':identities,'environment':environment(),
        'precision':read(prior)['precision'], 'A_qualified':False,
        'scope':'All four original Kimodo exports and all 600 physical CLoSD frames; independent matrix arithmetic, no refitting or changed tolerance. Source models only.'})


def check(registration):
    from osim_alignment import environment
    r = read(registration)
    if r['environment'] != environment(): raise ValueError('Wrong numerical environment')
    for ref in r['identity']: verify_asset(ref)
    return r


def report(pred, reference, precision):
    p, a = frame_errors(pred, reference)
    return {'frames':len(pred),'position_max_m':float(p.max()),'rotation_max_rad':float(a.max()),
        'passed_existing_engineering_bound':bool(np.all(p<=precision['translation_m']) and np.all(a<=precision['rotation_rad']))}


def run(registration, output):
    import opensim as osim
    osim.Logger.setLevelString('error')
    r = check(registration); native = read(r['native']['path']); precision = r['precision']; rows = []
    for sample in native['samples']:
        parsed = parse_bvh(Path(sample['bvh']['path']).read_bytes())
        frames, _, _, _ = bvh_oracle(parsed)
        ids = [next(i for i,j in enumerate(parsed.joints) if j.name == n) for n in native['names']]
        frames = np.take(frames, ids, axis=1)
        corrected = frames.copy()
        if not sample['standard']:
            corrected[...,:3,:3] = frames[...,:3,:3] @ np.swapaxes(native['global_rot_offsets'],-1,-2)
        with np.load(sample['reference']['path']) as z:
            reference = np.broadcast_to(np.eye(4), corrected.shape).copy()
            reference[...,:3,:3] = z['rotations']; reference[...,:3,3] = z['positions']
        rows.append({'name':sample['name'],'standard':sample['standard'],
            'correct_mapping':report(corrected,reference,precision),
            'without_rest_frame_mapping':report(frames,reference,precision)})
    with np.load(r['physics']['path']) as z:
        p=z['joints'].astype(float); q=z['rotations_xyzw'].astype(float); v=z['dof_positions'].astype(float).reshape(-1,23,3)
    x,y,z,w=np.moveaxis(q,-1,0); norm=np.sum(q*q,axis=-1)
    matrices=np.stack((w*w+x*x-y*y-z*z,2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),w*w-x*x+y*y-z*z,2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z),-1).reshape(q.shape[:-1]+(3,3))/norm[...,None,None]
    skew=np.zeros(v.shape[:-1]+(3,3));skew[...,0,1]=-v[...,2];skew[...,0,2]=v[...,1]
    skew[...,1,0]=v[...,2];skew[...,1,2]=-v[...,0];skew[...,2,0]=-v[...,1];skew[...,2,1]=v[...,0]
    angle=np.linalg.norm(v,axis=-1)
    # Stable Rodrigues coefficients, including the exactly-zero state.
    local=np.eye(3)+np.sinc(angle/np.pi)[...,None,None]*skew+.5*np.sinc(angle/(2*np.pi))[...,None,None]**2*(skew@skew)
    chart=Rotation.from_matrix(local.reshape(-1,3,3)).as_euler('XYZ').reshape(v.shape)
    root=Rotation.from_matrix(matrices[:,0]).as_euler('XYZ')
    engine=NativeOSIM(read(r['closd_actor']['path']))
    ref=np.broadcast_to(np.eye(4),p.shape[:-1]+(4,4)).copy();ref[...,:3,3]=p;ref[...,:3,:3]=matrices
    pred=engine.evaluate(np.concatenate([root[:,None],chart],axis=1),p[:,0])
    wrong=engine.evaluate(np.concatenate([root[:,None],v],axis=1),p[:,0])
    result={'registration':asset(registration),'kimodo':rows,
        'closd_rotation_vector':report(pred,ref,precision),'closd_wrong_Euler_interpretation':report(wrong,ref,precision),
        'precision':precision,'A_qualified':False,'common_target_actor_transform_qualified':False}
    check(registration);write_new(output,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','run']);p.add_argument('--registration',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
