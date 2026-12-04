#!/usr/bin/env python
"""Build one actor per admitted source identity and verify all retained recordings."""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'utils'), str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import shared_geometry, compile_osim, NativeOSIM
from motiogen.evalkit.alignment.bvh_source import read as read_bvh, reexpress_coordinates
from motiogen.evalkit.alignment.declared_validation import source_split, known_states, source_fk, compare_frames
from motiogen.evalkit.alignment.transforms import numerical_precision, inverse, errors
from osim_actor_alignment import action_key


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text()); admission_path = ROOT/cfg['admission']
    admitted = json.loads(admission_path.read_text())
    groups = defaultdict(list)
    for row in admitted['records']:
        if row['decision']=='admit': groups[row['actor_id']].append(row)
    actors = []
    for label, rows in sorted(groups.items()):
        calibration, validation = source_split(rows, action_key)
        actors.append({'actor_id':'bvh/'+label, 'calibration':calibration, 'validation':validation,
                       'calibration_actions':sorted({action_key(r) for r in calibration}),
                       'validation_actions':sorted({action_key(r) for r in validation}),
                       'independent_capture_sessions':False})
    paths = {config, admission_path, Path(__file__), ROOT/'python/scripts/osim_actor_alignment.py',
             ROOT/'python/scripts/osim_alignment.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update(ROOT/p for p in ('utils/motion_retarget/bvh.py','utils/motion_retarget/rotations.py',
        'utils/motiogen/degradation/reference.py','utils/motiogen/evalkit/k/motion.py',
        'utils/motiogen/evalkit/k/geometry.py','utils/motiogen/evalkit/k/config.py','utils/motiogen/motion.py'))
    refs = [asset(p) for p in sorted(paths)] + [a['archive'] for a in admitted['archives']]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        verify_asset(ref); p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output, {'schema':'admitted-actor-alignment-v1', 'config':cfg, 'admission':asset(admission_path),
        'actors':actors, 'archives':{Path(a['archive']['path']).stem:a['archive'] for a in admitted['archives']},
        'identity':refs, 'environment':environment(),
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'data_use':'Development: source geometry was exposed in admission; validation poses are not used to calibrate. No blind acceptance or independent capture-session claim.',
        'k_fit_used':False, 'k2_0_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if r['environment']!=environment():raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def read(row, archives):
    with zipfile.ZipFile(archives[row['package']]['path']) as archive:payload=archive.read(row['member'])
    if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('Raw source changed')
    return read_bvh(payload,row['package']+'/'+row['member'])


def build(registration, output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);results=[]
    precision=numerical_precision(**r['config']['numerical_budget'])
    for actor in r['actors']:
        folder=output/actor['actor_id'].replace('/','__');folder.mkdir()
        sources=[read(row,r['archives']) for row in actor['calibration']]
        first=sources[0]
        sources=[reexpress_coordinates(s,first['names'],first['parents'],first['orders']) for s in sources]
        skeleton,evidence=shared_geometry(sources,precision.translation_m)
        model=compile_osim(skeleton,folder/'actor.osim',actor_id=actor['actor_id'],geometry_evidence=evidence,world_up='Y')
        mapping={'schema':'declared-BVH-to-OSIM-mapping-v1','actor_id':actor['actor_id'],'model':model['model'],
            'nodes':list(skeleton.names),'coordinate_orders':list(skeleton.orders),'local_frame_transform':'identity',
            'coordinate_reexpression':'Intrinsic Euler rotation from declared CHANNELS, then express that same rotation in the frozen OSIM chart. No fitted parameters.',
            'position_channels':'override header axes; fixed non-scene geometry', 'units':'cm to m',
            'source_world_up':'Y','target_OSIM_world_up':'Y','world_basis_change':np.eye(3).tolist(),
            'gravity_direction':[0.,-1.,0.],'anatomical_forward_axis':'not inferred from world up',
            'scene_reference':'compose optional external reference into Hips world placement',
            'clock':'retain raw sample indices and raw frame interval; no resampling',
            'head_and_shoulders':'all native articulated nodes inside OSIM',
            'calibration':actor['calibration'],'part_dropping_allowed':False,'k_fit_used':False}
        mapping_ref=write_new(folder/'mapping.json',mapping)
        row={'actor_id':actor['actor_id'],'receipt':asset(folder/'actor.actor.json'),'mapping':mapping_ref,
             'model':model['model'],'nodes':len(skeleton.names),'calibration_geometry':evidence}
        results.append(row);print(json.dumps({'built':actor['actor_id'],'nodes':len(skeleton.names)}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'actors':results,'k2_0_allowed':False})


def _validate_actor(job):
    actor,built,r,output=job
    for key in ('receipt','mapping','model'):verify_asset(built[key])
    receipt=json.loads(Path(built['receipt']['path']).read_text());ev=NativeOSIM(receipt)
    gravity=np.array([ev.model.getGravity().get(i) for i in range(3)])
    if not np.array_equal(gravity/np.linalg.norm(gravity),[0.,-1.,0.]):raise ValueError('OSIM gravity does not match Y-up source mapping')
    geometry=receipt['geometry'];parents=geometry['parents'];names=geometry['names']
    precision=numerical_precision(**r['config']['numerical_budget'])
    raw=read(actor['calibration'][0],r['archives']);offsets=raw['local_positions_m'][0].copy();offsets[0]=0
    q,placement=known_states(len(names),r['config']['known_states_seed'],r['config']['known_random_states'],
                             r['config']['perturbation_rad'],r['config']['perturbation_m'])
    native=source_fk(raw['names'],raw['parents'],raw['orders'],offsets,q,placement)
    predicted=ev.evaluate(q,placement)
    known=compare_frames(predicted,native,parents,precision)
    n=r['config']['known_random_states']
    p,rot=errors(inverse(predicted[:1])@predicted[n:],inverse(native[:1])@native[n:],precision)
    known['perturbation_response']={'status':'passed' if np.all(p<=precision.translation_m) and np.all(rot<=precision.rotation_rad) else 'failed',
        'translation_max_m':float(p.max()),'rotation_max_rad':float(rot.max()),'prescribed_changes':len(q)-n}
    checks=[];part_max_p=np.zeros(len(names));part_max_r=np.zeros(len(names))
    for row in actor['validation']:
        source=reexpress_coordinates(read(row,r['archives']),names,parents,geometry['intrinsic_orders'])
        local=source['local_positions_m'].copy();local[:,0]=0
        deviation=np.linalg.norm(local-np.asarray(geometry['offsets_m']),axis=-1)
        ids=np.unique(np.linspace(0,len(local)-1,min(len(local),r['config']['frames_per_recording']),dtype=int))
        pred=ev.evaluate(source['angles_rad'][ids],source['root_translation_m'][ids])
        check=compare_frames(pred,source['reference'][ids],parents,precision)
        part_max_p=np.maximum(part_max_p,check.pop('per_part_translation_max_m'))
        part_max_r=np.maximum(part_max_r,check.pop('per_part_rotation_max_rad'))
        check.update(member=row['member'],sha256=row['sha256'],all_source_frames=len(local),sampled_frame_indices=ids.tolist(),
                     coordinate_reexpressed_parts=source['coordinate_reexpressed_parts'],
                     maximum_all_frame_geometry_error_m=float(deviation.max()),
                     fixed_geometry_passed=bool(np.all(deviation<=precision.translation_m)))
        if not check['fixed_geometry_passed']:check['status']='failed'
        checks.append(check)
    result={'actor_id':actor['actor_id'],'model':built['model'],'mapping':built['mapping'],
        'status':'passed' if known['status']=='passed' and known['perturbation_response']['status']=='passed' and all(c['status']=='passed' for c in checks) else 'failed',
        'qualification_scope':'fixed source-declared geometry and full native-frame mapping; physiological/anatomical actor A remains separate',
        'known_states':known,'recordings':checks,'parts':{name:{'translation_max_m':float(part_max_p[i]),'rotation_max_rad':float(part_max_r[i])} for i,name in enumerate(names)},
        'precision':vars(precision),'numerical_budget_status':'unchanged preregistered engineering arithmetic budget; not a measurement uncertainty bound',
        'input_poses_used_as_OSIM_coordinates':True,'optimization_used':False,'k_fit_used':False,
        'source_mapping_fixed':True,'independent_reference':True,'blind_acceptance':False,
        'world_axes':{'source_up':'Y','OSIM_up':'Y','basis_change':np.eye(3).tolist(),'gravity_m_s2':gravity.tolist()},
        'actor_A_qualified':False,'k2_0_allowed':False}
    path=Path(output)/(actor['actor_id'].replace('/','__')+'.json');write_new(path,result)
    summary={'actor_id':actor['actor_id'],'result':asset(path),'status':result['status'],
        'recordings':len(checks),'all_source_frames':sum(c['all_source_frames'] for c in checks),
        'FK_sampled_frames':sum(c['frames'] for c in checks),'known_states':len(q),
        'translation_max_m':max(c['translation_max_m'] for c in checks),'rotation_max_rad':max(c['rotation_max_rad'] for c in checks)}
    print(json.dumps(summary),flush=True)
    return summary


def validate_actor(job):
    actor,built,_,output=job
    try:
        return _validate_actor(job)
    except (ValueError,RuntimeError,KeyError,OSError) as exc:
        result={'actor_id':actor['actor_id'],'model':built['model'],'mapping':built['mapping'],
                'status':'failed','error':f'{type(exc).__name__}: {exc}',
                'registered_recordings':actor['validation'],'actor_A_qualified':False,'k2_0_allowed':False}
        path=Path(output)/(actor['actor_id'].replace('/','__')+'.json');write_new(path,result)
        summary={'actor_id':actor['actor_id'],'result':asset(path),'status':'failed','error':result['error']}
        print(json.dumps(summary),flush=True)
        return summary


def validate(registration, models, output):
    r=checked(registration);built=json.loads((models/'index.json').read_text())
    if built['registration']!=asset(registration):raise ValueError('Models belong to a different registration')
    output.mkdir(parents=True,exist_ok=False)
    by_actor={row['actor_id']:row for row in built['actors']}
    jobs=[(a,by_actor[a['actor_id']],r,str(output)) for a in r['actors']]
    with ProcessPoolExecutor(max_workers=r['config']['workers']) as pool:results=list(pool.map(validate_actor,jobs))
    checked(registration)
    for row in built['actors']:
        for key in ('receipt','mapping','model'):verify_asset(row[key])
    write_new(output/'index.json',{'registration':asset(registration),'models':asset(models/'index.json'),'actors':results,
        'source_geometry_and_mapping_passed':all(a['status']=='passed' for a in results),
        'A_passed':False,'k2_0_allowed':False})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','build','validate'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--models',type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='build':build(a.registration.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.models.resolve(),a.output.resolve())


if __name__=='__main__':main()
