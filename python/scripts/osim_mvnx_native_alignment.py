#!/usr/bin/env python
"""Audit direct MVNX states, the native fixed-joint hypothesis, OSIM and C3D."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.mvnx_kinematics import (
    rotations_wxyz, fixed_joint_prediction, point_candidates, source_skeleton,
    source_coordinates, vector_summary)


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    dpath, states = ROOT/cfg['definition_receipt'], ROOT/cfg['states']
    d = json.loads(dpath.read_text())
    if cfg['actor_id'] != 'andy/' + d['definition']['subject']['label']:
        raise ValueError('Original subject identity differs')
    old_path = ROOT/cfg['original_c3d_registration']
    old = json.loads(old_path.read_text())
    expected_name = Path(d['original_inner']['name']).name.replace('.mvnx', '.c3d')
    rows = [s for s in old['sources'] if Path(s['member']).name == expected_name]
    if len(rows) != 1 or rows[0]['actor_id'] != cfg['actor_id']:
        raise ValueError('One exact original C3D correspondence required')
    row = rows[0]
    original = asset(Path(cfg['extracted_originals'])/row['member'])
    if original['sha256'] != row['sha256']:
        raise ValueError('Original C3D differs from its archived source')
    paths = [config, Path(__file__), dpath, states, old_path, Path(original['path']),
             ROOT/'python/scripts/osim_alignment.py']
    paths += [ROOT/'utils/motiogen/evalkit/alignment'/name for name in
              ('artifacts.py','mvnx_kinematics.py','articulated.py','transforms.py','c3d_points.py')]
    references = [asset(p) for p in paths]
    snapshot = output.with_name(output.stem+'_implementation')
    snapshot.mkdir(parents=True, exist_ok=False)
    for ref in references:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils','config'):
            dst = snapshot/p.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p,dst)
    write_new(output, {'config':cfg,'definition':asset(dpath),'states':asset(states),
        'original_c3d':original,'original_c3d_source':row,'identity':references,
        'environment':environment(),'full_archive_checksum_verified':d['archive_checksum_verified'],
        'k_fit_used':False,'A_qualified':False})


def checked(path):
    from osim_alignment import environment
    r = json.loads(path.read_text())
    if environment() != r['environment']:
        raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:
        verify_asset(ref)
    return r


def run(registration, output):
    from motiogen.evalkit.alignment.articulated import compile_osim, NativeOSIM
    from motiogen.evalkit.alignment.c3d_points import IntelIntegerPoints
    r=checked(registration);started=time.monotonic()
    output.mkdir(parents=True,exist_ok=False)
    source=json.loads(Path(r['definition']['path']).read_text())
    definition=source['definition']
    with np.load(r['states']['path']) as z:
        q=z['q_wxyz'];p=z['p_m'];indices=z['indices'];times=z['times_ms']
    rotations=rotations_wxyz(q)
    analytic,closures=fixed_joint_prediction(definition,rotations,p)
    skeleton=source_skeleton(definition)
    model=compile_osim(skeleton,output/'native_definition.osim',actor_id=r['config']['actor_id'],
        geometry_evidence={'status':'pending','reference_origin':'original_MVNX_literal_segment_connectors',
            'reference':r['definition'],'common_actor_across_motions':'not yet established','k_fit_used':False},
        diagnostic_candidate=True,world_up=r['config']['world_up'])
    coordinates,root=source_coordinates(definition,rotations,p)
    prediction=NativeOSIM(model).evaluate(coordinates,root)
    body_rows={}
    for i,name in enumerate(skeleton.names):
        delta=prediction[:,i,:3,:3].swapaxes(-1,-2)@rotations[:,i]
        skew=np.stack([delta[:,2,1]-delta[:,1,2],delta[:,0,2]-delta[:,2,0],delta[:,1,0]-delta[:,0,1]],-1)
        angles=np.arctan2(np.linalg.norm(skew,axis=-1)/2,np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1))
        body_rows[name]={'OSIM_vs_independent_fixed_joint_algebra':vector_summary(prediction[:,i,:3,3]-analytic[:,i]),
                         'OSIM_vs_original_source_positions':vector_summary(prediction[:,i,:3,3]-p[:,i]),
                         'OSIM_vs_original_source_rotation_max_rad':float(angles.max())}
    write_new(output/'body_kinematics.json',{'bodies':body_rows,'joint_closure':closures,'A_qualified':False})
    original=IntelIntegerPoints(Path(r['original_c3d']['path']).read_bytes())
    if original.frames!=len(p) or original.rate!=float(definition['subject']['frameRate']):
        raise ValueError('Original C3D/MVNX clocks differ; no time fitting or trimming permitted')
    if not original.valid.all():
        raise ValueError('Original missing C3D observations cannot be silently filled')
    # All hypotheses were declared before this run; report all, never pick one
    # per frame or hide a failed named owner behind the best residual.
    candidates=point_candidates(definition,rotations,p,original.names)
    points={}
    for i,name in enumerate(original.names):
        owners=candidates[name]
        row={'owners':{owner:vector_summary(value-original.points[:,i]) for owner,value in owners.items()}}
        if len(owners)>1:
            row['declared_unweighted_mean_hypothesis']=vector_summary(np.mean(list(owners.values()),axis=0)-original.points[:,i])
        points[name]=row
    result={'registration':asset(registration),'actor_id':r['config']['actor_id'],'model':model['model'],
            'source_definition':r['definition'],'source_states':r['states'],'original_c3d':r['original_c3d'],
            'frames':len(p),'original_indices':[int(indices[0]),int(indices[-1])],
            'times_ms':[float(times[0]),float(times[-1])], 'C3D_quantization_step_m':original.quantization_step_m,
            'quaternion_interpretation':'Explicit homogeneous action q v q* / ||q||^2; original q preserved',
            'body_kinematics':asset(output/'body_kinematics.json'),'C3D_correspondence_hypotheses':points,
            'mapping_accepted':False,'A_qualified':False,'K_allowed':False,'k_fit_used':False,
            'common_actor_qualified':False,'scope':r['config']['scope'],
            'full_archive_checksum_verified':r['full_archive_checksum_verified'],
            'elapsed_s':time.monotonic()-started}
    checked(registration);write_new(output/'result.json',result)
    print(json.dumps({'frames':len(p),'bodies':len(body_rows),'source_points':len(points),'elapsed_s':result['elapsed_s'],
        'OSIM_algebra_max_m':max(b['OSIM_vs_independent_fixed_joint_algebra']['distance_quantiles_m'][-1] for b in body_rows.values()),
        'OSIM_source_max_m':max(b['OSIM_vs_original_source_positions']['distance_quantiles_m'][-1] for b in body_rows.values())}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
