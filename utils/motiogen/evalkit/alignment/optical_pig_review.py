"""Paired solver/source experiments on one immutable PiG actor, no recalibration."""
import json
import multiprocessing
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read,progress
from .optical_pig import original,rom_report
from .optical_articulated import distribution
from .articulated import FixedSkeleton,NativeOSIM
from .fixed_tree_ik import forward,euler
from .fixed_tree_ik_review import ReviewedFixedTreeIK,causal_analytic_initial,solve_review,TRACE_FIELDS
from .pig_tracking import tracking_frames,initial_states
from .optical_pig_diagnostics import source_initial_indices


def short_name(member):
    seq,trial=re.search(r'Seq_(\d+)_Trial_(\d+)',member).groups()
    return f'S{seq}T{trial}'


def evaluate(row,registration,arm,folder,mask_ref=None):
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=False)
    reg=read(registration);cfg=reg['frozen_config'];review=reg['review_config'];cal=read(reg['calibration']);old=read(row['result'])
    sk=FixedSkeleton.from_dict(cal['geometry']);names=list(cfg['markers'])
    owners=np.array([sk.names.index(cfg['markers'][n]['body']) for n in names]);sites=np.array([cal['local_sites_m'][n] for n in names])
    record,old_p,t,raw_names,raw,old_reasons,order=original({'result':old['raw_source']},cfg)
    verify_asset(old['states'])
    with np.load(old['states']['path']) as z:
        old_status=z['solver_status'];old_iterations=z['solver_iterations'];old_native=z['native_FK_positions_m']
        if not np.array_equal(t,z['time']) or names!=z['marker_names'].tolist():raise ValueError('Clock or named field identity changed')
        old_error=z['marker_residual_m']
    if not np.array_equal(np.isfinite(old_p).all(-1),np.isfinite(old_error)):raise ValueError('Original denominator changed')
    p=old_p.copy();fit_reasons=old_reasons.copy()
    if mask_ref:
        mask_record=read(mask_ref);verify_asset(mask_record['mask'])
        with np.load(mask_record['mask']['path']) as z:
            if z['names'].tolist()!=raw_names or not np.array_equal(z['times'],t):raise ValueError('New mask clock/fields differ')
            fit_reasons=z['reasons']
        if np.any((old_reasons!=0)&(fit_reasons==0)):raise ValueError('Old missing/bad point restored')
        p[fit_reasons[:,order]!=0]=np.nan
    # Source-mask experiment deliberately keeps the old-mask initialization.
    R,O,_=tracking_frames(old_p,names,cal['anthropometry'],cal['inter_ASIS_calibrated_m'],cfg)
    ik=ReviewedFixedTreeIK(sk,owners,sites)
    if arm['causal_history']:
        initial,root,source=causal_analytic_initial(ik,R,old_p,t,review['history_max_age_s'])
    else:
        initial,root,_=initial_states(sk,R,O);source,_,_=source_initial_indices(R,O,t)
    name=short_name(row['member']);settings={**cfg['ik'],'max_iterations':arm['max_iterations']};last_progress=[0.]
    def pulse(n):
        now=time.monotonic()
        if now-last_progress[0]>=2 or n==len(p):
            progress(folder/'progress.json',{'state':'solving','frames_completed':n,'frames':len(p),'elapsed_s':now-started});last_progress[0]=now
    solve_start=time.monotonic()
    local,root,pred,status,iterations,diagnostic=solve_review(ik,p,initial,root,t,settings,
        final_gradient_check=arm['final_gradient_check'],causal_history=arm['causal_history'],
        history_max_age_s=review['history_max_age_s'],block_frames=review['causal_block_frames'],
        baseline_failures=old_status<=0,log_error_m=reg['logging_error_m'],
        always_log_frames=review['known_cases'].get(name,[]),progress=pulse)
    solve_s=time.monotonic()-solve_start
    progress(folder/'progress.json',{'state':'native_OSIM_readback','elapsed_s':time.monotonic()-started})
    export_start=time.monotonic();angles=euler(sk,local);native=NativeOSIM(read(cal['actor_receipt']))
    transforms=native.evaluate(angles,root);native_points=transforms[...,:3,3][:,owners]+np.einsum('tmij,mj->tmi',transforms[...,:3,:3][:,owners],sites)
    world,_=forward(sk,local,root);position_gap=float(np.max(np.linalg.norm(native_points-pred,axis=-1)))
    rotation_gap=float(np.max(abs(transforms[...,:3,:3]-world)))
    if position_gap>cfg['numerical_FK_bound_m'] or rotation_gap>cfg['numerical_rotation_matrix_bound']:raise ValueError('Frozen native OSIM FK disagrees')
    features,rom=rom_report(sk,transforms,read(reg['ROM_contract']));rom_ref=write_new(folder/'ROM.json',rom);export_s=time.monotonic()-export_start
    error=np.linalg.norm(native_points-p,axis=-1);error_old=np.linalg.norm(native_points-old_p,axis=-1)
    if arm['name']=='legacy_replay':
        if not np.array_equal(status,old_status) or not np.array_equal(iterations,old_iterations):raise ValueError('Legacy replay status differs')
        if np.max(abs(native_points-old_native))>cfg['numerical_FK_bound_m']:raise ValueError('Legacy replay pose differs')
    np.savez_compressed(folder/'states.npz',time=t,marker_names=names,marker_residual_m=error,
        old_mask_marker_residual_m=error_old,native_FK_positions_m=native_points,rotations_rad=angles,
        root_translation_m=root,solver_status=status,solver_iterations=iterations,
        final_gradient_inf=diagnostic['final_gradient_inf'],final_check_reclassified=diagnostic['final_check_reclassified'],
        initial_analytic_source=source,initial_history_source=diagnostic['history_source'],
        old_mask=np.isfinite(old_p).all(-1),fit_mask=np.isfinite(p).all(-1),
        feature_names=list(features),anatomical_features_deg=np.stack(list(features.values()),1))
    np.savez_compressed(folder/'iterations.npz',fields=TRACE_FIELDS,records=diagnostic['trace'])
    cases=[]
    for i in review['known_cases'].get(name,[]):
        finite=np.isfinite(error_old[i]);worst=int(np.nanargmax(error_old[i]))
        cases.append({'frame_zero_based':i,'status':int(status[i]),'iterations':int(iterations[i]),
            'fit_marker_count':int(np.isfinite(error[i]).sum()),'old_marker_count':int(finite.sum()),
            'old_mask_max_error_m':float(error_old[i,worst]),'old_mask_worst_marker':names[worst],
            'fit_max_error_m':float(np.nanmax(error[i])),'final_gradient_inf':float(diagnostic['final_gradient_inf'][i]),
            'initial_history_frame':int(diagnostic['history_source'][i]),
            'marker_old_error_m':{n:float(error_old[i,k]) if finite[k] else None for k,n in enumerate(names)},
            'newly_excluded_markers':[n for k,n in enumerate(names) if finite[k] and not np.isfinite(error[i,k])]})
    result={'member':row['member'],'motion':name,'frames':len(p),'old_source':old['raw_source'],'mask_override':mask_ref,
        'calibration':reg['calibration'],'model':cal['model'],'arm':arm,'settings':settings,
        'raw_42_denominator':len(p)*42,'raw_43_denominator':len(p)*43,
        'old_observations':int(np.isfinite(error_old).sum()),'fit_observations':int(np.isfinite(error).sum()),
        'fit_errors':distribution(error),'old_mask_errors':distribution(error_old),
        'status_counts':{str(s):int(np.sum(status==s)) for s in np.unique(status)},
        'final_check_reclassified':int(diagnostic['final_check_reclassified'].sum()),
        'cases':cases,'native_FK_max_m':position_gap,'native_rotation_max':rotation_gap,'ROM':rom_ref,
        'states':asset(folder/'states.npz'),'iteration_trace':asset(folder/'iterations.npz'),
        'solve_elapsed_s':solve_s,'export_elapsed_s':export_s,'elapsed_s':time.monotonic()-started,
        'A_qualified':False,'K_allowed':False,'engineering_threshold':None}
    ref=write_new(folder/'result.json',result)
    progress(folder/'progress.json',{'state':'completed','frames':len(p),'elapsed_s':result['elapsed_s']})
    return ref


def summarize(rows,calibration):
    cal=read(calibration);names=list(cal['attachments']);errors=[];old_errors=[];statuses=[];reclassified=0;motions=[]
    for ref in rows:
        r=read(ref)
        with np.load(r['states']['path']) as z:
            errors.append(z['marker_residual_m']);old_errors.append(z['old_mask_marker_residual_m']);statuses.append(z['solver_status'])
        reclassified+=r['final_check_reclassified'];motions.append(r)
    e=np.concatenate(errors);old=np.concatenate(old_errors);s=np.concatenate(statuses)
    return {'frames':len(s),'old_observations':int(np.isfinite(old).sum()),'fit_observations':int(np.isfinite(e).sum()),
        'raw_42_denominator':len(s)*42,'raw_43_denominator':len(s)*43,
        'fit_errors':distribution(e),'old_mask_errors':distribution(old),
        'converged_fit_errors':distribution(e[s>0]),'converged_old_mask_errors':distribution(old[s>0]),
        'converged_frames':int(np.sum(s>0)),'failed_frames':int(np.sum(s<=0)),
        'status_counts':{str(k):int(np.sum(s==k)) for k in np.unique(s)},'final_check_reclassified':reclassified,
        'regions':{body:{'fit':distribution(e[:,[i for i,n in enumerate(names) if cal['attachments'][n]['body']==body]]),
            'old_mask':distribution(old[:,[i for i,n in enumerate(names) if cal['attachments'][n]['body']==body]])} for body in cal['geometry']['names']},
        'summed_solver_s':sum(r['solve_elapsed_s'] for r in motions),'summed_export_s':sum(r['export_elapsed_s'] for r in motions),
        'motions':motions,'A_qualified':False,'engineering_threshold':None}


def run(config,output,root,mask_index=None):
    from osim_alignment import environment
    config=config.resolve();output=output.resolve();mask_index=mask_index.resolve() if mask_index else None
    cfg=json.loads(config.read_text());output.mkdir(parents=True,exist_ok=False)
    if cfg['actor']!='andy/2274':raise ValueError('Only 2274 authorized')
    index=read(asset(root/cfg['frozen_run']/'index.json'));old_reg=read(index['registration']);actor=read(index['actors'][0]['result'])
    cal=read(actor['calibration']);rows=[r for r in actor['records'] if r['role']!='calibration'];frozen=list(old_reg['identities'])
    frozen += [asset(p) for p in sorted((root/cfg['frozen_run']).rglob('*')) if p.is_file()]
    errors=[]
    for row in rows:
        r=read(row['result'])
        with np.load(r['states']['path']) as z:errors.append(z['marker_residual_m'].ravel())
    errors=np.concatenate(errors);observations=int(np.isfinite(errors).sum())
    if observations!=cfg['expected_observations'] or sum(read(r['result'])['frames'] for r in rows)!=cfg['expected_frames']:raise ValueError('Original extent differs')
    masks={};arms=cfg['arms']
    if mask_index:
        mask_doc=read(asset(mask_index));masks={r['member']:r['result'] for r in mask_doc['records'] if r['role']!='calibration'}
        if set(masks)!={r['member'] for r in rows}:raise ValueError('Mask roster differs')
        frozen += [asset(mask_index),mask_doc['registration']]+list(masks.values())
        for ref in masks.values():frozen.append(read(ref)['mask'])
        arm=next(a for a in arms if a['name']=='stop_fix');arms=[{**arm,'name':'source_mask','factor':'new source mask only versus stop_fix; old-mask initialization held fixed'}]
    paths=[config,root/'python/scripts/osim_optical_pig_review.py',root/'python/scripts/osim_alignment.py']
    paths += [root/'utils/motiogen/evalkit/alignment'/n for n in ('optical_pig_review.py','fixed_tree_ik_review.py','optical_pig_diagnostics.py')]
    for path in paths:
        target=output/'implementation'/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    frozen += [asset(p) for p in paths]
    for ref in frozen:verify_asset(ref)
    env=environment();reg=write_new(output/'registration.json',{'review_config':cfg,'frozen_config':old_reg['config'],
        'calibration':actor['calibration'],'ROM_contract':asset(root/old_reg['config']['ROM_contract']),
        'identities':frozen,'environment':env,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'logging_error_m':float(np.nanquantile(errors,.99)),'mask_index':asset(mask_index) if mask_index else None,
        'model_recalibrated':False,'new_acceptance_threshold':False,'arms':arms})
    results=[];started=time.monotonic()
    try:
        for arm in arms:
            folder=output/arm['name'];folder.mkdir();arm_start=time.monotonic();refs=[]
            with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
                pending={pool.submit(evaluate,row,reg,arm,folder/short_name(row['member']),masks.get(row['member'])):row for row in rows}
                while pending:
                    ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                    for future in ready:
                        row=pending.pop(future)
                        try:refs.append(future.result())
                        except BaseException:
                            for f in pending:f.cancel()
                            for worker in list(pool._processes.values()):worker.terminate()
                            raise
                    progress(output/'progress.json',{'state':'running','arm':arm['name'],'completed_motions':len(refs),'total_motions':len(rows),
                        'arm_elapsed_s':time.monotonic()-arm_start,'elapsed_s':time.monotonic()-started})
            summary=summarize(sorted(refs,key=lambda x:read(x)['member']),actor['calibration']);summary['arm']=arm
            summary['wall_elapsed_s']=time.monotonic()-arm_start
            if summary['frames']!=cfg['expected_frames'] or summary['old_observations']!=cfg['expected_observations']:raise ValueError('Old denominator changed')
            if not masks and summary['fit_observations']!=cfg['expected_observations']:raise ValueError('Solver arm dropped observations')
            result=write_new(folder/'summary.json',summary);results.append({'arm':arm['name'],'summary':result})
            for ref in frozen:verify_asset(ref)
        if environment()!=env:raise ValueError('Environment changed during experiment')
        write_new(output/'index.json',{'registration':reg,'arms':results,'model':cal['model'],'A_qualified':False,'K_allowed':False})
        write_new(output/'preservation.json',{'identities_verified':len(frozen),'unchanged':True,'model':cal['model']})
        progress(output/'progress.json',{'state':'completed','arms':len(results),'elapsed_s':time.monotonic()-started})
    except BaseException as exc:
        progress(output/'progress.json',{'state':'failed','error':repr(exc),'elapsed_s':time.monotonic()-started});raise
