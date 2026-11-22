#!/usr/bin/env python3
"""Same-frame optical IK objective from source-only alternative initial poses.

Diagnostic only. No reference is replaced and no force channel is read.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root,save_json,sha256
from motiogen.evalkit.x.reference_ik import marker_table,solver_for
from motiogen.evalkit.x.reference_optical_root import ROOT_NAMES
from motiogen.evalkit.k.constraints import couplers,synchronize


def run(reference,center_frame,output,extra_seeds=None):
    import opensim as osim
    osim.Logger.removeFileSink()
    reference,output=map(Path,(reference,output));meta=json.loads(reference.with_suffix('.json').read_text());ik=Path(meta['reference_ik'])
    if output.exists():raise FileExistsError('Preserve reference-quality diagnostics')
    if sha256(reference)!=meta['arrays_sha256']:raise ValueError('Reference binding changed')
    with np.load(ik/'optical_reference_audit.npz') as d:
        times=d['times'];names=d['names'].tolist();observed=d['observed'];valid=d['marker_valid'];labels=d['coordinate_names'].tolist();q=d['coordinates_rad_m'];old_errors=d['marker_error_m']
    with np.load(ik/'optical_root_audit.npz') as d:roots=d['root_coordinates_rad_m']
    if not 20<=center_frame<len(times)-20:raise ValueError('Need the complete fixed source neighbourhood')
    head=np.array([n.startswith('head_') for n in names]);rows=[];solutions=[]
    if extra_seeds and any(not 0<=s<len(times) for s in extra_seeds):raise ValueError('Initial poses must come from the same recorded optical motion')
    for frame in range(center_frame-3,center_frame+4):
        for seed in dict.fromkeys([center_frame-20,frame,center_frame+20]+list(extra_seeds or [])):
            model=osim.Model(meta['model']);state=model.initSystem();coords=model.getCoordinateSet();bindings=couplers(model,state);markers=model.getMarkerSet()
            for name,value in zip(labels,q[seed]):coords.get(name).setValue(state,float(value),False)
            for name,value in zip(ROOT_NAMES,roots[frame]):coords.get(name).setValue(state,float(value),False);coords.get(name).setLocked(state,True)
            synchronize(state,bindings);state.setTime(float(times[frame]));table=marker_table([times[frame]],names,observed[frame:frame+1]);solver,keepalive=solver_for(model,table,names,valid[frame])
            solver.assemble(state);model.realizePosition(state);errors=np.array([solver.computeCurrentMarkerError(name) if valid[frame,i] else np.nan for i,name in enumerate(names)])
            body=model.getBodySet();rotations=np.array([[[body.get(b).getTransformInGround(state).R().get(i,j)for j in range(3)]for i in range(3)]for b in range(body.getSize())])
            rows.append(dict(frame=frame,time_s=float(times[frame]),initial_pose_source_frame=seed,initial_pose_source_time_s=float(times[seed]),
                all_marker_sum_squares_m2=float(np.nansum(errors**2)),body_marker_rms_m=float(np.sqrt(np.nanmean(errors[~head]**2))),
                recorded_same_frame_body_marker_rms_m=float(np.sqrt(np.nanmean(old_errors[frame,~head]**2))),root_held=True))
            solutions.append(dict(frame=frame,seed=seed,q=np.array([coords.get(n).getValue(state) for n in labels]),rotations=rotations))
            print(json.dumps(rows[-1]),flush=True)
    output.mkdir(parents=True);np.savez_compressed(output/'solutions.npz',frames=np.array([s['frame']for s in solutions]),seeds=np.array([s['seed']for s in solutions]),q=np.array([s['q']for s in solutions]),rotations=np.array([s['rotations']for s in solutions]),coordinate_names=np.array(labels))
    save_json(output/'audit.json',dict(status='same_objective_optical_initialization_diagnostic',reference_sha256=sha256(reference),model_sha256=sha256(meta['model']),source_original_id=meta['source_original_id'],
        frame_selection='source-only body rotation discontinuity audit; before/same/after source seeds at fixed 20-frame offsets and explicit additional source-only starts, no weight or temporal prior changes',
        extra_seed_frames=list(extra_seeds or []),implementation_sha256=sha256(__file__),
        no_force_or_X_error_read=True,no_reference_replacement=True,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--reference',required=True);p.add_argument('--center-frame',required=True,type=int);p.add_argument('--output',required=True);p.add_argument('--extra-seeds',nargs='+',type=int);a=p.parse_args()
    if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Outputs must remain on external volume')
    run(a.reference,a.center_frame,a.output,a.extra_seeds)
