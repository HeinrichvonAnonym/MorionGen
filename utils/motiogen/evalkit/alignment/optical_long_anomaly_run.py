"""Version a source-only mask review for the original 2274 roster."""
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read,progress
from .optical_sources import load_reliable_original
from .optical_long_anomalies import calibrate_source_geometry,source_geometry_mask


def run(config,output,root):
    from osim_alignment import environment
    config=config.resolve();output=output.resolve();cfg=json.loads(config.read_text());output.mkdir(parents=True,exist_ok=False)
    if cfg['actor']!='andy/2274' or cfg['detector']['maximum_repair_endpoint_interval_s']!=.1:raise ValueError('Actor or repair scope changed')
    index=read(asset(root/cfg['quality_index']));matches=[r for r in index['actors'] if r['actor_id']==cfg['actor']]
    if len(matches)!=1:raise ValueError('Missing original actor')
    actor_ref=matches[0]['result'];actor=read(actor_ref)
    if len(actor['records'])!=15:raise ValueError('Complete original 2274 roster required')
    semantic_ref=asset(root/cfg['marker_semantics']);semantics=read(semantic_ref)
    groups={}
    for name,s in semantics['markers'].items():groups.setdefault(s['body'],[]).append(name)
    paths=[config,root/'python/scripts/osim_optical_long_anomalies.py',root/'python/scripts/osim_alignment.py']
    paths += [root/'utils/motiogen/evalkit/alignment'/n for n in ('optical_long_anomaly_run.py','optical_long_anomalies.py',
        'optical_quality.py','optical_sources.py','optical_pipeline.py','artifacts.py','object_registry.py')]
    refs=[asset(p) for p in paths]+[asset(root/cfg['quality_index']),actor_ref,semantic_ref]
    calibration=[];names=None
    for row in actor['records']:
        r=read(row['result']);refs += [row['result'],r['decoded'],r['quality']]
        if row['role']=='calibration':
            _,p,t,columns,_,_=load_reliable_original(row)
            if names is None:names=columns
            if columns!=names:raise ValueError('Calibration field order differs')
            calibration.append({'id':row['member'],'points':p,'times':t})
    if set(names)!=set(semantics['markers'])|set(semantics['auxiliary_markers']):raise ValueError('Original 43 columns differ')
    for ref in refs:verify_asset(ref)
    for path in paths:
        target=output/'implementation'/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    env=environment();registration=write_new(output/'registration.json',{'config':cfg,'identities':refs,'environment':env,
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'source_semantics_used':{'groups':groups,'auxiliary_markers':semantics['auxiliary_markers']},
        'old_actor':actor_ref,'uses_IK_outputs':False,'uses_OSIM_geometry':False,'A_qualified':False,
        'exposure':'Known 2274 development data; no blind-acceptance claim'})
    detector=calibrate_source_geometry(calibration,names,groups,cfg['detector']);detector_ref=write_new(output/'detector.json',detector)
    rows=[];started=time.monotonic();modeled=[names.index(n) for n in semantics['markers']]
    for i,row in enumerate(actor['records']):
        folder=output/f'record_{i:02d}';folder.mkdir();record,p,t,columns,raw,old=load_reliable_original(row)
        if columns!=names:raise ValueError('Source fields differ')
        result=source_geometry_mask(raw,t,names,old,detector);r=result['repair'];new=result['reasons']
        np.savez_compressed(folder/'mask.npz',names=names,times=t,old_reasons=old,reasons=new,
            added=result['added'],localized_candidates=result['localized_candidates'],ambiguous=result['ambiguous'],
            long_protected=result['long_protected'],imputed=r['imputed'],repaired_points_m=r['points'])
        evidence=write_new(folder/'episodes.json',{'episodes':result['episodes'],'repair_spans':r['spans']})
        if r['imputed'][result['long_protected']].any():raise AssertionError('Long episode was imputed')
        counts={'frames':len(raw),'raw_43_samples':int(old.size),'raw_42_samples':len(raw)*42,
            'old_43_retained':int((old==0).sum()),'new_43_retained':int((new==0).sum()),
            'old_42_retained':int((old[:,modeled]==0).sum()),'new_42_retained':int((new[:,modeled]==0).sum()),
            'newly_flagged_42':int(result['added'][:,modeled].sum()),'long_protected_samples':int(result['long_protected'].sum()),
            'repair_samples':int(r['imputed'].sum()),'unresolved_samples':int(r['unresolved'].sum()),
            'ambiguous_localization_samples':int(result['ambiguous'].sum()),
            'gross_pair_incident_but_unflagged_samples':int((result['gross_pair_incidence']&~result['added']&(old==0)).sum())}
        document={'member':row['member'],'role':row['role'],'source':row['result'],'detector':detector_ref,
            'mask':asset(folder/'mask.npz'),'episode_evidence':evidence,'counts':counts,
            'new_flags_by_marker':{n:int(result['added'][:,j].sum()) for j,n in enumerate(names)},
            'old_mask_overwritten':False,'raw_values_changed':False,'repaired_values_used_for_fitting':False,
            'maximum_repair_endpoint_interval_s':.1,'A_qualified':False}
        ref=write_new(folder/'result.json',document);rows.append({'member':row['member'],'role':row['role'],'result':ref})
        progress(output/'progress.json',{'state':'source_mask_review','completed_records':len(rows),'total_records':15,'elapsed_s':time.monotonic()-started})
    summaries={}
    for role in sorted({r['role'] for r in rows}):
        records=[read(r['result']) for r in rows if r['role']==role]
        summaries[role]={k:sum(r['counts'][k] for r in records) for k in records[0]['counts']}
        summaries[role]['new_flags_by_marker']={n:sum(r['new_flags_by_marker'][n] for r in records) for n in names}
    for ref in refs:verify_asset(ref)
    if environment()!=env:raise ValueError('Registered environment changed')
    write_new(output/'summary.json',{'roles':summaries,'all_original_records':15,'uses_IK_outputs':False,'A_qualified':False})
    write_new(output/'index.json',{'registration':registration,'detector':detector_ref,'records':rows,'summary':asset(output/'summary.json')})
    write_new(output/'preservation.json',{'original_identities_verified':len(refs),'all_unchanged':True})
    progress(output/'progress.json',{'state':'completed','records':15,'elapsed_s':time.monotonic()-started})
