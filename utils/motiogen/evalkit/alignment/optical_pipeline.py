"""Original optical-only registration, quality processing and model workflow."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import time
import zipfile
import numpy as np

from .artifacts import asset,verify_asset,write_new
from .optical_sources import andy_csv
from .optical_quality import (calibrate_detector,quality_mask,repair_positions,repair_frames,
                              MISSING,COINCIDENT,JUMP)
from .marker_clusters import direct_frames

ROOT=Path(__file__).resolve().parents[4]


def read(ref):
    verify_asset(ref);return json.loads(Path(ref['path']).read_text())


def progress(path,value):
    temporary=Path(path).with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def canonical_points(source,names):
    """Reorder by source labels; serialized column order is not marker identity."""
    original=source['names']
    if len(set(original))!=len(original) or set(original)!=set(names):
        raise ValueError('Complete original optical marker semantics differ')
    columns=[original.index(name) for name in names]
    return source['points'][:,columns],columns


def quality_marker_names(cfg):
    grouped=[n for group in cfg['groups'].values() for n in group]
    names=cfg.get('marker_order',grouped)
    if len(names)!=len(set(names)) or len(grouped)!=len(set(grouped)) or set(names)!=set(grouped):
        raise ValueError('Every original marker needs exactly one declared quality group')
    return names


def register(config,output):
    from osim_alignment import environment
    from .modality_registry import policy_checked
    cfg=json.loads(Path(config).read_text());policy=asset(ROOT/cfg['policy']);policy_checked(policy)
    original=asset(ROOT/cfg['original_inventory']);inventory=read(original);archive=asset(cfg['archive'])
    if inventory['archive']!=archive:raise ValueError('Original optical archive identity changed')
    grouped={}
    for row in inventory['records']:
        grouped.setdefault(row['actor_id'],[]).append({k:row[k] for k in ('actor_id','member','sha256','frames')})
    if len(grouped)!=13 or sum(map(len,grouped.values()))!=195:raise ValueError('All original optical actors and records required')
    cache_refs=[];cache={}
    if cfg.get('raw_cache_index'):
        cache_index=asset(ROOT/cfg['raw_cache_index']);cache_refs.append(cache_index)
        for row in read(cache_index)['records']:
            value=read(row['result'])
            if value['member'] in cache:raise ValueError('Repeated decoded cache identity')
            verify_asset(value['decoded']);cache_refs.extend([row['result'],value['decoded']])
            cache[value['member']]=value
    actors=[]
    for actor,rows in sorted(grouped.items()):
        sequences={}
        for row in sorted(rows,key=lambda r:r['member']):
            match=re.search(r'_Seq_(\d+)_Trial_(\d+)',row['member'])
            if not match:raise ValueError('Original sequence/trial identity is missing')
            sequences.setdefault(int(match[1]),[]).append((int(match[2]),row['member']))
        calibration=[min(sequences[s])[1] for s in sorted(sequences)[:2]]
        calibration=cfg['calibration_overrides'].get(actor,calibration)
        if len(set(calibration))!=2 or not set(calibration)<={r['member'] for r in rows}:raise ValueError('Two original calibration records required')
        for row in rows:
            row['role']='calibration' if row['member'] in calibration else 'development_validation'
            if row['member'] in cache:
                prior=cache[row['member']]
                if any(prior[k]!=row[k] for k in ('actor_id','member','sha256','frames')):
                    raise ValueError('Decoded source cache does not bind this original record')
                row['decoded_cache']=prior['decoded']
        actors.append({'natural_actor_id':actor,'modality':'optical','records':rows,'calibration':calibration})
    paths=[Path(config),Path(__file__),ROOT/'python/scripts/osim_optical_alignment.py',ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
        ('optical_sources.py','optical_quality.py','marker_clusters.py','artifacts.py','modality_registry.py','object_registry.py'))
    refs=[asset(p) for p in paths]+[policy,original,archive,asset(cfg['participant_table']),*cache_refs]
    snapshot=Path(output).with_name(Path(output).stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for p in paths:
        destination=snapshot/p.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,destination)
    return write_new(output,{'schema':'independent-optical-workflow-v1','config':cfg,'policy':policy,'actors':actors,
        'identity':refs,'archive':archive,'original_inventory':original,'environment':environment(),
        'original_records':195,'original_frames':sum(r['frames'] for a in actors for r in a['records']),
        'uses_IMU':False,'K_used':False,'A_qualified':False,'source_exclusions_reused':False})


def checked(registration):
    from osim_alignment import environment
    r=read(asset(registration))
    if environment()!=r['environment']:raise ValueError('Registered optical environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def actor_quality(spec,cfg,archive_ref,directory):
    output=Path(directory)/spec['natural_actor_id'].replace('/','_');output.mkdir()
    decoded=[];calibration=[];names=quality_marker_names(cfg)
    with zipfile.ZipFile(archive_ref['path']) as archive:
        for row in spec['records']:
            if row.get('decoded_cache'):
                verify_asset(row['decoded_cache'])
                with np.load(row['decoded_cache']['path']) as z:
                    points,times=z['points'],z['times']
                    if z['names'].tolist()!=names:raise ValueError('Raw cache column semantics changed')
                reference=row['decoded_cache']
            else:
                raw=archive.read(row['member'])
                if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Original optical member changed')
                source=andy_csv(raw);del raw
                points,source_columns=canonical_points(source,names);times=source['times']
                path=output/(Path(row['member']).stem+'.raw.npz')
                np.savez_compressed(path,points=points,times=times,names=np.asarray(names),
                                    original_frame_indices=np.arange(row['frames'],dtype=np.int64),
                                    original_names=np.asarray(source['names']),original_column_indices=np.asarray(source_columns))
                reference=asset(path)
            if len(points)!=row['frames']:raise ValueError('Original optical frame denominator changed')
            decoded.append({**row,'decoded':reference})
            if row['role']=='calibration':calibration.append({'id':row['member'],'points':points,'times':times})
            progress(output/'progress.json',{'decoded_records':len(decoded),'records':0,'frames':0})
    detector=calibrate_detector(calibration,names,cfg['groups'],mad_multiplier=cfg['jump_mad_multiplier'])
    detector_ref=write_new(output/'detector.json',detector);del calibration
    results=[]
    for row in decoded:
        with np.load(row['decoded']['path']) as z:p,t=z['points'],z['times']
        reasons=quality_mask(p,t,names,detector,maximum_endpoint_interval_s=cfg['maximum_endpoint_interval_s'])
        repaired=repair_positions(p,t,reasons,maximum_endpoint_interval_s=cfg['maximum_endpoint_interval_s'])
        ids=np.argwhere(repaired['imputed']);arrays={'reasons':reasons,'position_repair_indices':ids,
            'position_repair_values':repaired['points'][repaired['imputed']]}
        frames={};masked=p.copy();masked[reasons!=0]=np.nan
        for body,support in cfg['frame_supports'].items():
            original,valid=direct_frames(masked,[names.index(n) for n in support])
            value=repair_frames(original,t,valid,maximum_endpoint_interval_s=cfg['maximum_endpoint_interval_s'])
            arrays[body+'__frame_repair_indices']=np.flatnonzero(value['imputed'])
            arrays[body+'__frame_repair_values']=value['frames'][value['imputed']]
            frames[body]={'original_reliable_frames':int(valid.sum()),'repaired_frames':int(value['imputed'].sum()),
                'unresolved_frames':int(value['unresolved'].sum()),'spans':value['spans']}
        path=output/(Path(row['member']).stem+'.quality.npz');np.savez_compressed(path,**arrays)
        counts={'original_marker_samples':int(reasons.size),'original_finite_marker_samples':int(np.isfinite(p).all(-1).sum()),
            'reliable_original_marker_samples':int((reasons==0).sum()),'missing_marker_samples':int(((reasons&MISSING)!=0).sum()),
            'coincident_marker_samples':int(((reasons&COINCIDENT)!=0).sum()),'jump_marker_samples':int(((reasons&JUMP)!=0).sum()),
            'repaired_marker_samples':int(repaired['imputed'].sum()),'unresolved_marker_samples':int(repaired['unresolved'].sum())}
        result=write_new(output/(Path(row['member']).stem+'.json'),{**row,'natural_actor_id':spec['natural_actor_id'],
            'modality':'optical','detector':detector_ref,'quality':asset(path),'names':names,'counts':counts,
            'frame_quality':frames,'position_repair_spans':repaired['spans'],'reliable_original_unchanged':bool(np.array_equal(p[reasons==0],repaired['points'][reasons==0])),
            'alignment_reference_mask':'reasons == 0; never repaired values','source_admission':'pending_mapping_and_coverage_review',
            'uses_IMU':False,'K_used':False,'A_qualified':False,'previously_exposed':True})
        results.append({'member':row['member'],'frames':row['frames'],'role':row['role'],'result':result})
        progress(output/'progress.json',{'decoded_records':len(decoded),'records':len(results),'frames':sum(v['frames'] for v in results)})
    summary=write_new(output/'result.json',{'natural_actor_id':spec['natural_actor_id'],'actor_id':spec['natural_actor_id'],
        'modality':'optical','status':'optical_quality_processed','records':results,'detector':detector_ref,
        'uses_IMU':False,'A_qualified':False,'K_allowed':False,'source_admission':'pending_mapping_and_coverage_review'})
    return {'actor_id':spec['natural_actor_id'],'status':'optical_quality_processed','result':summary}


def quality(registration,output):
    r=checked(registration);output=Path(output);output.mkdir(parents=True,exist_ok=False);start=time.monotonic();done=[]
    def update(state,error=None):
        rows=[json.loads(p.read_text()) for p in output.glob('andy_*/progress.json')]
        progress(output/'progress.json',{'title':'Andy 原始光学质量掩码与短缺口修复','state':state,'error':error,
            'completed_actors':len(done),'decoded_records':sum(v['decoded_records'] for v in rows),
            'records':sum(v['records'] for v in rows),'frames':sum(v['frames'] for v in rows),
            'original_records':195,'elapsed_s':time.monotonic()-start,'A_qualified':False,'uses_IMU':False})
    update('running')
    with ProcessPoolExecutor(max_workers=r['config']['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(actor_quality,a,r['config'],r['archive'],output):a['natural_actor_id'] for a in r['actors']}
        while pending:
            ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for future in ready:
                actor=pending.pop(future)
                try:done.append(future.result())
                except BaseException as exc:
                    update('failed',actor+': '+repr(exc))
                    for f in pending:f.cancel()
                    raise
            update('running')
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'actors':done,'original_records':195,
        'original_frames':r['original_frames'],'elapsed_s':time.monotonic()-start,'uses_IMU':False,'A_qualified':False,'K_allowed':False})
    update('completed')
