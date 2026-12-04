#!/usr/bin/env python
"""Verify all original head/sacrum channels independently of fitted motion."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.eeglab_points import metadata,decode_channels,scalar_oracle


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());root=Path(cfg['source_root'])
    with (root/'participants.tsv').open() as f:people=list(csv.DictReader(f,delimiter='\t'))
    ids=[p['participant_id'] for p in people]
    if len(ids)!=cfg['actor_count'] or len(set(ids))!=len(ids):raise ValueError('Original actor roster differs')
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update(root/n for n in ('README','participants.tsv','participants.json','dataset_description.json'))
    primary=ROOT/cfg['primary_format_references'];paths.add(primary)
    paths.update(Path(item['file']) for item in json.loads(primary.read_text())['items'])
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('__init__.py','artifacts.py','eeglab_points.py'))
    rows=[];seen=set()
    for path in sorted(root.rglob('*_eeg.set')):
        match=re.fullmatch(r'(sub-\d+)_ses-(\d+)_task-(.+)_eeg\.set',path.name)
        if not match or match[1] not in ids or cfg['sessions'].get(match[2])!=match[3]:raise ValueError('Unregistered actor/session/task')
        if (match[1],match[2]) in seen:raise ValueError('Duplicate original session')
        seen.add((match[1],match[2]));info=metadata(path)
        pair=Path(info['fdt']);refs={k:asset(p) for k,p in [('set',path),('fdt',pair),('channels',info['channel_table']),('recording',info['recording_json'])]}
        paths.add(path.with_name(path.name.replace('_eeg.set','_coordsystem.json')))
        rows.append({'actor_id':'neck_perturbation/'+match[1],'session':match[2],'task':match[3],
            'id':path.stem,'sources':refs,'frames':info['frames'],'channels':info['channels'],
            'selected_channels':info['channel_names'],'source_good_channel':info['source_good_channel'].tolist()})
        print(json.dumps({'registered':len(rows),'source':path.name,'frames':info['frames']}),flush=True)
    if seen!={(actor,session) for actor in ids for session in cfg['sessions']}:raise ValueError('Incomplete original source denominator')
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'identity':refs,'environment':environment(),'actors':ids,'rows':rows,
        'independent_format_source':asset(primary),'A_passed':False,'K_used':False,'k2_0_allowed':False})


def checked(path,source_hashes=False):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    if source_hashes:
        for i,row in enumerate(r['rows']):
            for ref in row['sources'].values():verify_asset(ref)
            if (i+1)%20==0:print(json.dumps({'final_identity_verified':i+1}),flush=True)
    return r


def validate(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);rows=[];start=time.perf_counter()
    for row in r['rows']:
        for ref in row['sources'].values():verify_asset(ref)
        info=metadata(row['sources']['set']['path'])
        if info['frames']!=row['frames'] or info['channels']!=row['channels'] or info['source_good_channel'].tolist()!=row['source_good_channel']:
            raise ValueError('Original declared source metadata changed')
        values=decode_channels(info['fdt'],info['frames'],info['channels'],info['channel_indices_zero_based'])
        oracle=scalar_oracle(info['fdt'],info['frames'],info['channels'],info['channel_indices_zero_based'])
        if not np.array_equal(values,oracle,equal_nan=True):raise ValueError('Independent IEEE754 scalar decoding differs')
        if np.isinf(values).any():raise ValueError('Infinite raw observations require explicit source disposition')
        points=values.astype(float).reshape(-1,2,3)*.001;present=np.isfinite(points)
        quality=np.asarray(info['source_good_channel']).reshape(2,3)
        path=output/(row['id']+'.npz')
        np.savez_compressed(path,source_values_mm=values,points_m=points,times_s=info['times'],
            channel_names=np.array(info['channel_names']),point_names=np.array(['sacrum_point','head_point']),
            component_names=np.array(['mediolateral','superiorinferior','anteriorposterior']),
            present=present,source_good_channel=quality,observed=present&quality[None])
        with np.load(path,allow_pickle=False) as saved:
            if not np.array_equal(saved['source_values_mm'],oracle,equal_nan=True) or not np.array_equal(saved['times_s'],info['times']):
                raise ValueError('Export roundtrip changed original observations or clock')
            if not np.array_equal(saved['points_m'],oracle.astype(float).reshape(-1,2,3)/1000.,equal_nan=True):
                # Multiplication and division can differ by one double ULP;
                # check against a predeclared arithmetic bound, not residuals.
                ref=oracle.astype(float).reshape(-1,2,3)/1000.;error=abs(saved['points_m']-ref)
                bound=4*np.finfo(float).eps*np.maximum(abs(ref),np.finfo(float).tiny)
                if not np.all((error<=bound)|(~present)):raise ValueError('Unit conversion exceeds its floating arithmetic bound')
        result={'source':row,'decoded':asset(path),'status':'passed_original_channel_decoding',
            'frames':info['frames'],'native_scalar_max_difference':0.,'source_rate_hz':info['rate_hz'],
            'clock_internal_max_difference_s':info['clock_internal_max_difference_s'],
            'missing_scalar_observations':int((~present).sum()),'source_bad_channel_names':[n for n,good in zip(info['channel_names'],info['source_good_channel']) if not good],
            'finite_zero_scalar_observations_retained':int((np.isfinite(values)&(values==0)).sum()),
            'all_three_components_good_by_point':quality.all(-1).tolist(),'full_rotation_qualified':False,
            'world_to_OSIM_qualified':False,'source_measurement_accuracy_qualified':False,'A_passed':False}
        rows.append(result);print(json.dumps({'validated':len(rows),'frames':info['frames'],'source_bad_channels':result['source_bad_channel_names']}),flush=True)
    checked(registration,source_hashes=True)
    write_new(output/'index.json',{'registration':asset(registration),'rows':rows,'elapsed_seconds':time.perf_counter()-start,
        'source_records':len(rows),'source_frames':sum(row['frames'] for row in rows),'scope':r['config']['scope'],
        'qualification':'Original channel/clock/quality identity and numerical unit conversion only; no source-to-actor mapping certificate',
        'A_passed':False,'K_used':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','validate'])
    for name in ('config','registration'):p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.output.resolve())
