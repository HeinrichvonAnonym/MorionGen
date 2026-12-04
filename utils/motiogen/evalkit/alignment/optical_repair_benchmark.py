"""Source-only artificial occlusion and jump probes on reliable optical data.

These probes assess interpolation, never supply transform-validation references
or tune the detector from development-validation results.
"""
from __future__ import annotations
import json
from pathlib import Path
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
from scipy.spatial.transform import Rotation
from .artifacts import asset,verify_asset,write_new
from .marker_clusters import direct_frames
from .optical_quality import quality_mask,repair_positions,repair_frames,JUMP


def read(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


def summary(errors):
    values=np.asarray(errors,float).reshape(-1);values=values[np.isfinite(values)]
    return {'samples':int(len(values)),'probabilities':[0.,.5,.95,.99,1.],
            'quantiles':np.quantile(values,[0.,.5,.95,.99,1.]).tolist() if len(values) else None}


def test_starts(valid,times,gap,maximum_cases):
    """Evenly spaced eligible spans, without selecting by reconstruction error."""
    valid=np.asarray(valid,bool);width=gap+2
    if len(valid)<width:return np.zeros(0,int)
    counts=np.convolve(valid.astype(int),np.ones(width,int),'valid')
    starts=np.flatnonzero((counts==width)&(times[width-1:]-times[:len(counts)]<=.1))
    if len(starts)>maximum_cases:
        starts=starts[np.linspace(0,len(starts)-1,maximum_cases).astype(int)]
    return starts


def record_benchmark(record,cfg,supports):
    verify_asset(record['decoded']);verify_asset(record['quality'])
    with np.load(record['decoded']['path']) as z:p,t,names=z['points'],z['times'],z['names'].tolist()
    with np.load(record['quality']['path']) as z:reasons=z['reasons']
    reliable=reasons==0;detector=read(record['detector']);position=[];frames=[];jump=[]
    selected_markers=cfg.get('marker_names',names);selected_bodies=cfg.get('body_names',list(supports))
    if not set(selected_markers)<=set(names) or not set(selected_bodies)<=set(supports):
        raise ValueError('Repair probe refers to an unknown marker or body')
    for marker,name in enumerate(names):
        if name not in selected_markers:continue
        for gap in cfg['hidden_frames']:
            starts=test_starts(reliable[:,marker],t,gap,cfg['maximum_spans_per_marker_and_gap'])
            errors=[]
            for start in starts:
                stop=start+gap+2;source=p[start:stop,marker:marker+1].copy()
                hidden=source.copy();hidden[1:-1]=np.nan;mask=np.zeros((len(hidden),1),np.uint8);mask[1:-1]=1
                repaired=repair_positions(hidden,t[start:stop],mask)
                if not repaired['imputed'][1:-1].all():raise ValueError('Eligible interior gap was not repaired')
                errors.extend(np.linalg.norm(repaired['points'][1:-1,0]-source[1:-1,0],axis=-1))
            position.append({'marker':name,'hidden_frames':gap,'spans':len(starts),'error_m':summary(errors)})
    for body,support in supports.items():
        if body not in selected_bodies:continue
        masked=p.copy();masked[~reliable]=np.nan
        f,valid=direct_frames(masked,[names.index(n) for n in support]);del masked
        for gap in cfg['hidden_frames']:
            starts=test_starts(valid,t,gap,cfg['maximum_spans_per_marker_and_gap']);position_error=[];angle_error=[];refused=0
            for start in starts:
                stop=start+gap+2;good=np.ones(gap+2,bool);good[1:-1]=False
                out=repair_frames(f[start:stop],t[start:stop],good)
                if not out['imputed'][1:-1].all():refused+=1;continue
                prediction=out['frames'][1:-1];reference=f[start+1:stop-1]
                position_error.extend(np.linalg.norm(prediction[:,:3,3]-reference[:,:3,3],axis=-1))
                relative=prediction[:,:3,:3].swapaxes(-1,-2)@reference[:,:3,:3]
                angle_error.extend(np.rad2deg(Rotation.from_matrix(relative).magnitude()))
            frames.append({'body':body,'hidden_frames':gap,'spans':len(starts),'unrepaired_spans':refused,
                'translation_error_m':summary(position_error),'rotation_error_deg':summary(angle_error)})
    # A separate set of known injected excursions measures detection and
    # collateral decisions; baseline masks are held fixed, never treated as truth
    # about physical sensor accuracy.
    for marker,name in enumerate(names):
        if name not in selected_markers:continue
        peers=detector['peer_markers'][name]
        if not peers:continue
        columns=[marker]+[names.index(n) for n in peers]
        group_valid=reliable[:,columns].all(-1)
        for gap in cfg['jump_hidden_frames']:
            starts=test_starts(group_valid,t,gap+4,cfg['maximum_jump_spans_per_marker_and_gap'])
            detected=0;injected=0;collateral=0;error=[]
            for start in starts:
                stop=start+gap+6;raw=p[start:stop].copy();clock=t[start:stop]
                baseline=quality_mask(raw,clock,names,detector)
                changed=raw.copy();changed[3:3+gap,marker]+=cfg['injected_translation_m']
                mask=quality_mask(changed,clock,names,detector)
                target=np.zeros(mask.shape,bool);target[3:3+gap,marker]=True
                detected+=int(((mask&JUMP)!=0)[target].sum());injected+=gap
                collateral+=int(((mask!=0)&(baseline==0)&~target).sum())
                out=repair_positions(changed,clock,mask)
                usable=target&out['imputed']
                error.extend(np.linalg.norm(out['points'][usable]-raw[usable],axis=-1))
            jump.append({'marker':name,'hidden_frames':gap,'spans':len(starts),
                         'injected_samples':injected,'detected_samples':detected,
                         'additional_noninjected_masked_samples':collateral,'repaired_error_m':summary(error)})
    return {'member':record['member'],'actor_id':record['actor_id'],'role':record['role'],
        'position_occlusion':position,'frame_occlusion':frames,'jump_injection':jump,
        'tested_markers':selected_markers,'tested_frame_bodies':selected_bodies,
        'parameters_tuned_from_probe_results':False,'original_source_changed':False,
        'interpolation_accuracy_is_transform_qualification':False,'A_qualified':False}


def record_run(row,cfg,supports,output):
    source=read(row['result']);result=record_benchmark(source,cfg,supports)
    ref=write_new(Path(output)/source['actor_id'].replace('/','_')/(Path(row['member']).stem+'.json'),result)
    return {'actor_id':source['actor_id'],'member':row['member'],'result':ref}


def run(config,output,root):
    from osim_alignment import environment
    from .optical_pipeline import progress
    cfg=json.loads(Path(config).read_text());index_ref=asset(root/cfg['quality_index']);index=read(index_ref)
    registration=read(index['registration'])
    if registration['environment']!=environment() or index['uses_IMU'] is not False:
        raise ValueError('Frozen optical environment and source-only results required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    refs=[asset(config),asset(Path(__file__)),index_ref,index['registration']]
    refs.extend(asset(root/'utils/motiogen/evalkit/alignment'/name) for name in
                ('artifacts.py','optical_quality.py','marker_clusters.py','optical_pipeline.py'))
    refs.extend([asset(root/'python/scripts/osim_alignment.py'),asset(root/'python/scripts/osim_optical_alignment.py')])
    work=[]
    for actor in index['actors']:
        value=read(actor['result']);refs.append(actor['result'])
        for row in value['records']:
            v=read(row['result']);refs.extend([row['result'],v['decoded'],v['quality'],v['detector']]);work.append(row)
    for ref in refs:verify_asset(ref)
    snapshot=output/'implementation'
    import shutil
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('config','utils','python'):
            q=snapshot/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    write_new(output/'registration.json',{'config':cfg,'identities':refs,'environment':environment(),
        'original_record_count':195,'threshold_changes':False,'uses_IMU':False,'K_used':False})
    results=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(record_run,row,cfg,registration['config']['frame_supports'],output):row['member'] for row in work}
        while pending:
            ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for future in ready:
                member=pending.pop(future)
                try:results.append(future.result())
                except BaseException as exc:
                    progress(output/'progress.json',{'state':'failed','member':member,'error':repr(exc)})
                    for f in pending:f.cancel()
                    raise
            progress(output/'progress.json',{'state':'running','records':len(results),'original_records':195,'elapsed_s':time.monotonic()-start})
    for ref in refs:verify_asset(ref)
    if len(results)!=195:raise ValueError('Repair benchmark omitted original optical records')
    write_new(output/'index.json',{'records':results,'elapsed_s':time.monotonic()-start,'A_qualified':False,'K_allowed':False})
    progress(output/'progress.json',{'state':'completed','records':len(results),'original_records':195,'elapsed_s':time.monotonic()-start})
