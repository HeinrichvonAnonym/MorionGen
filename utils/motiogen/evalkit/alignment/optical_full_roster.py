"""Frozen 13-actor optical expansion; no exclusions, threshold, or certificate.

2274 retains its reviewed model. The other actors use their original two
calibration actions and the existing geometry objective, with the source-only
mask and repaired solver. Runtime initialization is the verified old-mask
causal policy; the long mask affects observations, never selects a solver.
"""
import csv
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read,progress
from .optical_sources import load_reliable_original
from .optical_pig import original
from .optical_pig_review import short_name
from .optical_articulated import calibration_indices
from .optical_long_anomalies import calibrate_source_geometry,source_geometry_mask
from .articulated import FixedSkeleton,compile_osim,NativeOSIM
from .fixed_tree_ik import forward,euler,calibrate_geometry
from .fixed_tree_ik_review import ReviewedFixedTreeIK,causal_analytic_initial,solve_review,TRACE_FIELDS
from .pig_tracking import tracking_frames,seed_geometry,initialize_axial_anchors,observability
from .optical_calibration_seed import available_seed_geometry
from .fixed_skeleton_features import build_mapping,evaluate as feature_values,rom_report,DENIALS
from .fixed_feature_validation import validate


def distribution(values):
    v=np.asarray(values).ravel();v=v[np.isfinite(v)]
    if not len(v):return {'n':0,**{k:None for k in ('rms','p50','p90','p95','p99','max')}}
    return {'n':len(v),'rms':float(np.sqrt(np.mean(v*v))),
        **dict(zip(('p50','p90','p95','p99'),map(float,np.percentile(v,[50,90,95,99])))),'max':float(v.max())}


def mask_actor(actor,cfg,folder):
    folder.mkdir(parents=True,exist_ok=False);groups={};cal=[]
    for n,s in cfg['markers'].items():groups.setdefault(s['body'],[]).append(n)
    for row in actor['records']:
        if row['role']=='calibration':
            _,p,t,names,_,_=load_reliable_original(row);cal.append({'id':row['member'],'points':p,'times':t})
    detector=calibrate_source_geometry(cal,names,groups,cfg['long_detector'])
    detector_ref=write_new(folder/'detector.json',detector);rows=[]
    for i,row in enumerate(actor['records']):
        r,p,t,names,raw,old=load_reliable_original(row);out=source_geometry_mask(raw,t,names,old,detector)
        dest=folder/f'record_{i:02d}';dest.mkdir();repair=out['repair'];modeled=[names.index(n) for n in cfg['markers']]
        if repair['imputed'][out['long_protected']].any():raise ValueError('Long repair forbidden')
        # Raw coordinates remain referenced once; store only repaired values at
        # their explicit indices instead of duplicating every source point.
        np.savez_compressed(dest/'mask.npz',names=names,times=t,reasons=out['reasons'],added=out['added'],
            long_protected=out['long_protected'],imputed=repair['imputed'],
            repaired_values_m=repair['points'][repair['imputed']],ambiguous=out['ambiguous'])
        ref=write_new(dest/'result.json',{'source':row['result'],'member':row['member'],'role':row['role'],
            'mask':asset(dest/'mask.npz'),'detector':detector_ref,'repair_spans':repair['spans'],'episodes':out['episodes'],
            'counts':{'frames':len(p),'raw_43_samples':old.size,'raw_42_samples':len(p)*42,
                'old_42_retained':int((old[:,modeled]==0).sum()),'new_42_retained':int((out['reasons'][:,modeled]==0).sum()),
                'newly_flagged_42':int(out['added'][:,modeled].sum()),'repairs_43':int(repair['imputed'].sum()),
                'unrepaired_43':int(repair['unresolved'].sum()),'ambiguous_43':int(out['ambiguous'].sum())},
            'raw_values_changed':False,'repaired_samples_used':0,'IK_used_for_mask':False})
        rows.append({**row,'mask_result':ref})
    return rows


def masked_original(row,cfg):
    rec,old,t,names,raw,reasons,order=original(row,cfg);mr=read(row['mask_result']);verify_asset(mr['mask'])
    with np.load(mr['mask']['path']) as z:
        if names!=z['names'].tolist() or not np.array_equal(t,z['times']):raise ValueError('Mask identity changed')
        new=z['reasons']
    if np.any((reasons!=0)&(new==0)):raise ValueError('Old bad point restored')
    p=old.copy();p[new[:,order]!=0]=np.nan
    return old,p,t,mr


def causal_seed(ik,frames,points,times,age):
    """Preserve empty frames explicitly; no pose or point recovery is claimed."""
    good=np.isfinite(points).all(-1).any(1);ids=np.flatnonzero(good)
    q=np.broadcast_to(np.eye(3),frames.shape).copy();root=np.zeros((len(points),3))
    source=np.full(frames.shape[:2],-1,int)
    if len(ids):
        q[ids],root[ids],s=causal_analytic_initial(ik,frames[ids],points[ids],times[ids],age)
        valid=s>=0;translated=np.full_like(s,-1);translated[valid]=ids[s[valid]];source[ids]=translated
    return q,root,source


def solve_with_missing(ik,p,init,root,t,cfg,pulse):
    good=np.isfinite(p).all(-1).any(1)
    if good.all():
        return solve_review(ik,p,init,root,t,cfg['ik'],final_gradient_check=True,causal_history=True,
            history_max_age_s=cfg['history_max_age_s'],block_frames=cfg['causal_block_frames'],
            baseline_failures=np.zeros(len(p),bool),log_error_m=cfg['logging_error_m'],progress=pulse)
    # Missing runs are not solved or interpolated. Start the next observed run
    # from its bounded analytic seed; no unobserved state seeds a later frame.
    q=init.copy();r=root.copy();pred=ik.evaluate(q,r);status=np.full(len(p),-1,np.int8);its=np.zeros(len(p),int)
    grad=np.full(len(p),np.nan);reclass=np.zeros(len(p),bool);history=np.full(len(p),-1,int);traces=[]
    edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
    for start,stop in edges.reshape(-1,2):
        sl=slice(start,stop)
        result=solve_review(ik,p[sl],q[sl],r[sl],t[sl],cfg['ik'],final_gradient_check=True,causal_history=True,
            history_max_age_s=cfg['history_max_age_s'],block_frames=cfg['causal_block_frames'],
            baseline_failures=np.zeros(stop-start,bool),log_error_m=cfg['logging_error_m'],progress=lambda n:pulse(start+n))
        q[sl],r[sl],pred[sl],status[sl],its[sl]=result[:5];d=result[5]
        grad[sl]=d['final_gradient_inf'];reclass[sl]=d['final_check_reclassified']
        history[sl]=np.where(d['history_source']>=0,d['history_source']+start,-1)
        trace=d['trace'].copy();trace[:,1]+=start;traces.append(trace)
    return q,r,pred,status,its,{'trace':np.concatenate(traces) if traces else np.empty((0,len(TRACE_FIELDS))),
        'final_gradient_inf':grad,'final_check_reclassified':reclass,'history_source':history}


def calibrate_new(actor,rows,cfg,anthro,folder):
    folder.mkdir(parents=True,exist_ok=False);records=[];names=list(cfg['markers'])
    for row in rows:
        if row['role']!='calibration':continue
        _,p,t,_=masked_original(row,cfg);ix=calibration_indices(t,cfg['calibration_interval_s']);records.append((row,p,t,ix))
    if len(records)!=2:raise ValueError('Original two actions required')
    inter=float(np.mean([np.nanmean(np.linalg.norm(p[ix,names.index('LASI')]-p[ix,names.index('RASI')],axis=-1)) for _,p,t,ix in records]))
    analytic=[tracking_frames(p[ix],names,anthro,inter,cfg) for _,p,t,ix in records]
    analytic,functional=initialize_axial_anchors(analytic,cfg)
    sk,owners,sites,coverage=available_seed_geometry([(p[ix],a[0],a[1]) for (_,p,t,ix),a in zip(records,analytic)],cfg)
    prior_offsets,prior_sites=sk.offsets_m.copy(),sites.copy();initial=[]
    # Bound analytic borrowing on the original clock before taking the existing
    # calibration grid. Never borrow a future frame or bridge separate motions.
    ik=ReviewedFixedTreeIK(sk,owners,sites)
    for row,p,t,ix in records:
        R,_,_=tracking_frames(p,names,anthro,inter,cfg)
        q,r,_=causal_seed(ik,R,p,t,cfg['history_max_age_s']);initial.append((q[ix],r[ix]))
    local=np.concatenate([x[0] for x in initial]);root=np.concatenate([x[1] for x in initial])
    points=np.concatenate([p[ix] for _,p,t,ix in records])
    weights=np.concatenate([np.full(len(ix),1/(2*len(ix))) for _,p,t,ix in records]);history=[];stable=False
    for iteration in range(cfg['calibration_max_iterations']):
        ik=ReviewedFixedTreeIK(sk,owners,sites);pred=np.empty_like(points);status=np.empty(len(points),np.int8)
        for start in range(0,len(points),cfg['ik']['chunk_frames']):
            sl=slice(start,start+cfg['ik']['chunk_frames'])
            result=ik.solve_diagnosed_batch(points[sl],local[sl],root[sl],cfg['ik'])
            local[sl],root[sl],pred[sl],status[sl]=result[:4]
        offsets,newsites=calibrate_geometry(sk,owners,local,root,points,weights,prior_offsets,prior_sites,cfg['calibration_objective'])
        delta=max(float(np.max(np.linalg.norm(offsets-sk.offsets_m,axis=1))),float(np.max(np.linalg.norm(newsites-sites,axis=1))))
        history.append({'iteration':iteration+1,'geometry_change_max_m':delta,'pose_failure_frames':int((status<=0).sum()),'errors_m':distribution(np.linalg.norm(pred-points,axis=-1))})
        sk=FixedSkeleton(sk.names,sk.parents,offsets,sk.orders);sites=newsites;stable=delta<=cfg['geometry_stop_m']
        progress(folder/'progress.json',{'state':'calibrating','iteration':iteration+1,'geometry_stable':stable})
        if stable:break
    landmarks={b:{n:sites[j].tolist() for j,n in enumerate(names) if cfg['markers'][n]['body']==b} for b in sk.names}
    receipt=compile_osim(sk,folder/'actor.osim',actor_id=actor['natural_actor_id']+':optical',
        geometry_evidence={'status':'pending_engineering_review','reference_origin':'optical_PiG_measurement_calibration',
            'calibration_sources':[r['result'] for r,_,_,_ in records],'equal_action_weighting':True,'geometry_stable':stable,
            'anatomical_truth':False},diagnostic_candidate=True,world_up=cfg['world_up'],landmarks=landmarks)
    return write_new(folder/'calibration.json',{'schema':'andy-PiG-full-roster-calibration-v1',
        'natural_actor_id':actor['natural_actor_id'],'modality':'optical','model':receipt['model'],
        'actor_receipt':asset(folder/'actor.actor.json'),'geometry':sk.as_dict(),'model_family':cfg['model_family'],
        'local_sites_m':dict(zip(names,sites.tolist())),'attachments':cfg['markers'],'anthropometry':anthro,
        'inter_ASIS_calibrated_m':inter,'calibration_sources':[r['result'] for r,_,_,_ in records],
        'calibration_masks':[r['mask_result'] for r,_,_,_ in records],'calibration_frame_indices':[ix.tolist() for _,p,t,ix in records],
        'equal_action_weighting':True,'calibration_history':history,'geometry_stable':stable,
        'functional_anchor_initialization':functional,'original_reliable_seed_counts':coverage,
        'initial_offsets_m':prior_offsets.tolist(),'initial_sites_m':dict(zip(names,prior_sites.tolist())),
        'parameter_provenance':{'structure':'authorized pure PiG 17-body tracking prior',
            'dimensions':'source participant table, shared bilateral sizes',
            'offsets_and_sites':'regularized full-tree calibration on original reliable points; gauges inherited from PiG measurement seed',
            'zero_and_axes':'declared fixed tracking convention, not independently measured bone axes'},
        'body_observability':observability(cfg),'uses_IMU':False,'fit_uses_validation':False,
        'repaired_samples_used':0,'A_qualified':False,**DENIALS})


def prepare_actor(actor_ref,cfg,anthro,folder):
    actor=read(actor_ref);folder.mkdir(parents=True,exist_ok=False)
    rows=mask_actor(actor,cfg,folder/'source_masks')
    if actor['natural_actor_id']=='andy/2274':
        calibration=cfg['frozen_2274_calibration'];verify_asset(calibration)
        mode='reuse ec3b481-reviewed v3 model exactly; historical calibration unchanged'
    else:
        calibration=calibrate_new(actor,rows,cfg,anthro,folder/'calibration')
        mode='original two calibration actions; source mask; repaired solver; unchanged PiG geometry objective'
    c=read(calibration);sk=FixedSkeleton.from_dict(c['geometry']);mapping=build_mapping(sk,c['model'],'pig17',c['local_sites_m'])
    feature_ref=write_new(folder/'public_features.json',mapping)
    probe=validate(sk,mapping,read(c['actor_receipt']));probe_ref=write_new(folder/'feature_probes.json',probe)
    if probe['status']!='passed':raise ValueError('Public feature numerical validation failed')
    return write_new(folder/'prepared.json',{'actor_id':actor['natural_actor_id'],'source':actor_ref,'records':rows,
        'calibration':calibration,'calibration_mode':mode,'public_features':feature_ref,'feature_probes':probe_ref,
        'A_qualified':False,**DENIALS})


def evaluate_record(row,prepared,cfg,folder):
    start=time.monotonic();folder.mkdir(parents=True,exist_ok=False);prep=read(prepared);cal=read(prep['calibration'])
    sk=FixedSkeleton.from_dict(cal['geometry']);names=list(cfg['markers']);mapping=read(prep['public_features'])
    owners=np.array([sk.names.index(cfg['markers'][n]['body']) for n in names]);sites=np.array([cal['local_sites_m'][n] for n in names])
    old,p,t,mr=masked_original(row,cfg)
    R,_,_=tracking_frames(old,names,cal['anthropometry'],cal['inter_ASIS_calibrated_m'],cfg)
    ik=ReviewedFixedTreeIK(sk,owners,sites);init,root,source=causal_seed(ik,R,old,t,cfg['history_max_age_s'])
    last=[0.]
    def pulse(n):
        if time.monotonic()-last[0]>5:
            progress(folder/'progress.json',{'state':'solving','frames_done':int(n),'frames':len(p)});last[0]=time.monotonic()
    tick=time.monotonic()
    local,root,pred,status,iterations,diag=solve_with_missing(ik,p,init,root,t,cfg,pulse)
    solve_s=time.monotonic()-tick;angles=euler(sk,local);progress(folder/'progress.json',{'state':'native_OSIM_readback','frames':len(p)})
    T=NativeOSIM(read(cal['actor_receipt'])).evaluate(angles,root)
    native=T[...,:3,3][:,owners]+np.einsum('tmij,mj->tmi',T[...,:3,:3][:,owners],sites)
    world,_=forward(sk,local,root);pgap=float(np.max(np.linalg.norm(native-pred,axis=-1)));rgap=float(np.max(abs(world-T[...,:3,:3])))
    if pgap>cfg['numerical_FK_bound_m'] or rgap>cfg['numerical_rotation_matrix_bound']:raise ValueError('Native FK mismatch')
    values=feature_values(sk,T,mapping);rom=rom_report(values,mapping,read(cfg['ROM_contract_asset']))
    rom_ref=write_new(folder/'ROM.json',rom);err=np.linalg.norm(native-p,axis=-1);old_err=np.linalg.norm(native-old,axis=-1)
    if np.isfinite(err).sum()!=mr['counts']['new_42_retained']:raise ValueError('Retained original observations lost')
    np.savez_compressed(folder/'states.npz',time=t,marker_names=names,marker_residual_m=err,old_mask_marker_residual_m=old_err,
        rotations_rad=angles,root_translation_m=root,solver_status=status,solver_iterations=iterations,
        final_gradient_inf=diag['final_gradient_inf'],final_check_reclassified=diag['final_check_reclassified'],
        initial_analytic_source=source,initial_history_source=diag['history_source'],**{'feature_'+k:v for k,v in values.items()})
    np.savez_compressed(folder/'iterations.npz',fields=TRACE_FIELDS,records=diag['trace'])
    regions={b:distribution(err[:,owners==i]) for i,b in enumerate(sk.names)}
    result={'actor_id':prep['actor_id'],'member':row['member'],'motion':short_name(row['member']),'role':row['role'],
        'frames':len(p),'source':row['result'],'source_mask':row['mask_result'],'calibration':prep['calibration'],'model':cal['model'],
        'public_features':prep['public_features'],'ROM':rom_ref,'counts':mr['counts'],
        'fit_errors_m':distribution(err),'old_mask_errors_m':distribution(old_err),'regions_m':regions,
        'converged_frames':int((status>0).sum()),'failed_frames':int((status<=0).sum()),
        'empty_observation_frames':int((status==-1).sum()),
        'empty_state_policy':'unobserved placeholder, not recovered motion; retained in full convergence denominator; no IK or interpolation, history reset at missing runs',
        'status_counts':{str(s):int((status==s).sum()) for s in np.unique(status)},
        'native_FK_max_m':pgap,'native_matrix_max':rgap,'solve_elapsed_s':solve_s,'elapsed_s':time.monotonic()-start,
        'states':asset(folder/'states.npz'),'iterations':asset(folder/'iterations.npz'),
        'repaired_samples_used':0,'A_qualified':False,'engineering_threshold':None,**DENIALS}
    ref=write_new(folder/'result.json',result);progress(folder/'progress.json',{'state':'completed','elapsed_s':result['elapsed_s']});return ref


def pool_results(pool,pending,output,total,stage,started):
    rows=[]
    while pending:
        done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
        for future in done:
            label=pending.pop(future)
            try:ref=future.result()
            except BaseException:
                # Terminate without cancelling Future objects that the process
                # manager still owns; preserve the original failure cleanly.
                for worker in list(pool._processes.values()):worker.terminate()
                raise
            rows.append((label,ref));print(json.dumps({'stage':stage,'done':len(rows),'total':total,'label':label}),flush=True)
        progress(output/'progress.json',{'state':stage,'completed':len(rows),'total':total,'elapsed_s':time.monotonic()-started})
    return rows


def run(config,output,root):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());output.mkdir(parents=True,exist_ok=False)
    base=read(asset(root/cfg['base_config']));full={**base,**cfg};full['ik']={**base['ik'],'max_iterations':120}
    full['ROM_contract_asset']=asset(root/base['ROM_contract'])
    roster=read(asset(root/base['quality_index']))['actors']
    if len(roster)!=13 or sum(len(read(r['result'])['records']) for r in roster)!=195:raise ValueError('Original roster changed')
    refs=[asset(config),asset(root/cfg['base_config']),asset(root/base['quality_index']),asset(base['participant_table']),full['ROM_contract_asset'],full['frozen_2274_calibration']]
    frozen_cal=read(full['frozen_2274_calibration']);refs += [frozen_cal['model'],frozen_cal['actor_receipt']]
    rom=read(full['ROM_contract_asset'])['rom'];refs.append({'path':rom['npz'],'sha256':rom['npz_sha256']})
    # Freeze actual dependency code before any experiment. New unrelated modules
    # may be developed later, but no listed dependency can change mid-run.
    paths=list((root/'utils/motiogen/evalkit/alignment').glob('*.py'))+list((root/'utils/motiogen/evalkit/rom').glob('*.py'))
    paths += [root/'python/scripts/osim_optical_full_roster.py',root/'python/scripts/osim_alignment.py']
    for p in paths:
        refs.append(asset(p));dst=output/'implementation'/p.relative_to(root);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    for actor in roster:
        refs.append(actor['result'])
        for row in read(actor['result'])['records']:
            r=read(row['result']);refs.extend([row['result'],r['decoded'],r['quality']])
    for ref in refs:verify_asset(ref)
    env=environment();registration=write_new(output/'registration.json',{'config':full,'identities':refs,'environment':env,
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'roster':roster,'historical_exposure':'All development-exposed; no blind validation claim',
        'source_disposition_changes':False,'A_qualified':False,**DENIALS})
    with open(base['participant_table']) as f:table={r['ID']:r for r in csv.DictReader(f)}
    started=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=full['validation_workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(prepare_actor,r['result'],full,table[r['actor_id'].split('/')[-1]],output/r['actor_id'].replace('/','_')):r['actor_id'] for r in roster}
            prepared=pool_results(pool,pending,output,13,'models_and_source_masks',started)
            write_new(output/'prepared_index.json',{'actors':[{'actor_id':a,'prepared':r} for a,r in prepared],'registration':registration})
            pending={}
            for actor,ref in prepared:
                for i,row in enumerate(read(ref)['records']):
                    folder=output/actor.replace('/','_')/f'record_{i:02d}'
                    pending[pool.submit(evaluate_record,row,ref,full,folder)]=(actor,row['member'],row['role'])
            results=pool_results(pool,pending,output,195,'full_motion_IK',started)
        actor_rows=[]
        for actor,prep in sorted(prepared):
            records=[{'member':label[1],'role':label[2],'result':ref} for label,ref in results if label[0]==actor]
            rr=write_new(output/actor.replace('/','_')/'result.json',{'actor_id':actor,'prepared':prep,'records':sorted(records,key=lambda r:r['member']),
                'A_qualified':False,**DENIALS});actor_rows.append({'actor_id':actor,'result':rr})
        for ref in refs:verify_asset(ref)
        if environment()!=env:raise ValueError('Environment changed')
        write_new(output/'index.json',{'actors':actor_rows,'registration':registration,'elapsed_s':time.monotonic()-started,
            'identity_preservation_passed':True,'A_qualified':False,**DENIALS})
        progress(output/'progress.json',{'state':'completed','actors':13,'motions':195,'elapsed_s':time.monotonic()-started})
    except BaseException as exc:
        progress(output/'progress.json',{'state':'failed','error':repr(exc),'elapsed_s':time.monotonic()-started});raise
