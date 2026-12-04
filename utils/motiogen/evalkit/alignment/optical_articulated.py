"""Optical-only actor calibration and cross-action whole-body IK diagnostics."""
from pathlib import Path
import csv
import json
import shutil
import subprocess
import time
import numpy as np
from scipy.optimize import lsq_linear
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read, progress
from .optical_sources import load_reliable_original
from . import optical_articulated_model as native


def distribution(values):
    v=np.asarray(values);v=v[np.isfinite(v)]
    if not len(v):return {'n':0,'rms_m':None,'p50_m':None,'p95_m':None,'p99_m':None,'max_m':None}
    return dict(n=int(len(v)),rms_m=float(np.sqrt(np.mean(v*v))),
        **dict(zip(('p50_m','p95_m','p99_m','max_m'),map(float,np.quantile(v,[.5,.95,.99,1])))))


def calibration_indices(times,interval):
    # Fixed time grid across each complete registered calibration recording.
    return np.unique(np.minimum(np.searchsorted(times,np.arange(times[0],times[-1]+1e-7,interval)),len(times)-1))


def geometry_step(template,cfg,factors,prior_factors,local_prior,mass,labels,qs,points,weights,names):
    """Joint fixed scales and marker-local locations at current articulated poses.

    The native body-origin derivatives couple all descendant markers to their
    ancestors. No body placement is independently estimated. Priors fix sparse
    calibration gauges; they are declared assumptions, not measured anatomy.
    """
    groups=cfg['scale_groups'];bodies=list(dict.fromkeys(cfg['markers'][n]['body'] for n in names))
    columns=[bodies.index(cfg['markers'][n]['body']) for n in names]
    base=native.scaled(template,groups,factors,mass)
    rotation,origin=native.body_frames(base,labels,qs,bodies);R=rotation[:,columns];o=origin[:,columns]
    derivatives=[];delta=cfg['scale_derivative_step']
    for k in range(len(factors)):
        s=np.array(factors);s[k]+=delta
        model=native.scaled(template,groups,s,mass)
        r2,o2=native.body_frames(model,labels,qs,bodies)
        if np.max(np.abs(r2-rotation))>1e-7:raise ValueError('Uniform body scaling unexpectedly changed joint rotations')
        derivatives.append((o2[:,columns]-o)/delta)
    H=np.einsum('tmji,tmjk->tmik',R,np.stack(derivatives,-1))
    y=np.einsum('tmji,tmj->tmi',R,points-o)+np.einsum('tmik,k->tmi',H,factors)
    G=len(factors);size=G+3*len(names);A=np.zeros((size,size));b=np.zeros(size)
    sigma=cfg['calibration_objective']['marker_scale_m'];ps=cfg['calibration_objective']['relative_scale_prior'];pm=cfg['calibration_objective']['local_attachment_prior_m']
    A[:G,:G]=np.diag(1/(prior_factors*ps)**2);b[:G]=prior_factors/(prior_factors*ps)**2
    local_prior=np.array([local_prior[n] for n in names])
    for j in range(len(names)):
        good=np.isfinite(y[:,j]).all(1);w=weights[good]/sigma**2;h=H[good,j];v=y[good,j];sl=slice(G+3*j,G+3*j+3)
        A[:G,:G]+=np.einsum('tik,til,t->kl',h,h,w)
        block=np.einsum('tik,t->ki',h,w);A[:G,sl]=block;A[sl,:G]=block.T
        A[sl,sl]=np.eye(3)*(w.sum()+1/pm**2)
        b[:G]+=np.einsum('tik,ti,t->k',h,v,w);b[sl]=(v*w[:,None]).sum(0)+local_prior[j]/pm**2
    L=np.linalg.cholesky(A);design=L.T;target=np.linalg.solve(L,b)
    bound=cfg['calibration_objective']['maximum_local_prior_offset_m']
    low=np.r_[prior_factors*cfg['relative_scale_bounds'][0],(local_prior-bound).ravel()]
    high=np.r_[prior_factors*cfg['relative_scale_bounds'][1],(local_prior+bound).ravel()]
    fit=lsq_linear(design,target,bounds=(low,high),tol=1e-9,max_iter=200)
    if not fit.success:raise RuntimeError('Joint geometry/attachment calibration failed: '+fit.message)
    return fit.x[:G],dict(zip(names,fit.x[G:].reshape(-1,3))),{
        'linear_optimality':float(fit.optimality),'active_bounds':int(np.count_nonzero(fit.active_mask)),
        'scale_step_max':float(np.max(np.abs(fit.x[:G]-factors))),
        'identifiability':'Regularized solution; sparse/STA marker observations do not uniquely identify anatomy',
        'native_connected_tree_used':True}


def calibrate(actor,cfg,template,height_prior,anthro,folder):
    folder.mkdir(parents=True,exist_ok=False);names=list(cfg['markers']);mass=float(anthro['body_mass']);height=float(anthro['body_height'])/100
    prior=np.full(len(cfg['scale_groups']),height/height_prior);factors=prior.copy()
    base=native.scaled(template,cfg['scale_groups'],prior,mass)
    local_prior={n:native.vector(base.getMarkerSet().get(n).get_location()) for n in names};local=local_prior.copy()
    records=[]
    for row in actor['records']:
        if row['role']!='calibration':continue
        record,p,t,columns,raw,reasons=load_reliable_original(row);ix=calibration_indices(t,cfg['calibration_interval_s'])
        records.append((row,p[ix][:,[columns.index(n) for n in names]]@np.asarray(cfg['source_to_OSIM_world']).T,t[ix],ix))
    if len(records)!=2:raise ValueError('The two previously registered calibration recordings must be preserved')
    history=[]
    for iteration in range(cfg['calibration_iterations']):
        qs=[];observations=[];weights=[];stats=[]
        for i,(row,p,t,ix) in enumerate(records):
            model=native.scaled(template,cfg['scale_groups'],factors,mass,local)
            labels,q,pred,legal=native.solve(model,p,t,names,folder/f'iteration_{iteration:02d}'/str(i),cfg)
            if not np.isfinite(q).all():raise ValueError('Nonfinite calibration IK coordinates')
            qs.append(q);observations.append(p);weights.extend([1/(len(records)*len(p))]*len(p));stats.append(distribution(np.linalg.norm(pred-p,axis=-1)))
        factors,local,step=geometry_step(template,cfg,factors,prior,local_prior,mass,labels,np.concatenate(qs),np.concatenate(observations),np.array(weights),names)
        history.append({'iteration':iteration,'before_geometry_update':stats,'joint_geometry_update':step,'scales':factors.tolist()})
        progress(folder/'progress.json',{'state':'calibrating','iteration':iteration+1,'total_iterations':cfg['calibration_iterations'],'last':history[-1]})
    model=native.scaled(template,cfg['scale_groups'],factors,mass,local)
    model.setName(actor['natural_actor_id'].replace('/','_')+'_optical_articulated');path=folder/'actor.osim';model.printToXML(str(path))
    params={'schema':'optical-articulated-calibration-v1','natural_actor_id':actor['natural_actor_id'],'modality':'optical',
        'pose_solver':'global_articulated_OSIM_IK','model':asset(path),'template':asset(template),
        'anthropometry':anthro,'height_initialization_m':height,'template_height_proxy_m':height_prior,
        'scales':dict(zip(cfg['scale_groups'],map(float,factors))),'local_sites_m':{n:v.tolist() for n,v in local.items()},
        'attachments':cfg['markers'],'calibration_sources':[r[0]['result'] for r in records],
        'calibration_frame_indices':[r[3].tolist() for r in records],'calibration_history':history,
        'calibration_sampling':'Fixed time grid across whole registered actions; equal action objective weights',
        'parameter_provenance':{'body_height_mass':'source participant table','body_axes_joint_laws_couplers':cfg['template_prior_citation'],
            'segment_scales_marker_local_points':'joint regularized optical calibration; not uniquely identified bone anatomy',
            'sparse_dofs':'connected chain and declared priors; not independent axial rotation measurements'},
        'uses_IMU':False,'repaired_samples_used':False,'K_used':False,'fit_uses_validation':False,'A_qualified':False}
    return write_new(folder/'calibration.json',params)


def evaluate_record(row,model_ref,cfg,folder):
    import opensim as osim
    osim.Logger.setLevelString('error')
    started=time.monotonic();record,p,t,columns,raw,reasons=load_reliable_original(row)
    names=list(cfg['markers']);order=[columns.index(n) for n in names];p=p[:,order]@np.asarray(cfg['source_to_OSIM_world']).T
    model=osim.Model(model_ref['path']);verify_asset(model_ref)
    labels,q,pred,legal=native.solve(model,p,t,names,folder,cfg)
    error=np.linalg.norm(pred-p,axis=-1)
    np.savez_compressed(folder/'states.npz',time=t,coordinate_names=labels,q_rad_m=q,marker_names=names,
        marker_residual_m=error,native_FK_positions_m=pred)
    groups={g:[names.index(n) for n,s in cfg['markers'].items() if s['region']==g] for g in sorted({s['region'] for s in cfg['markers'].values()})}
    pair_distance={}
    for group,js in groups.items():
        for a,j in enumerate(js):
            for k in js[a+1:]:
                d=np.linalg.norm(p[:,j]-p[:,k],axis=1);finite=d[np.isfinite(d)]
                pair_distance[names[j]+'/'+names[k]]={'n':int(len(finite)),
                    'median_m':float(np.median(finite)) if len(finite) else None,
                    'within_motion_absolute_deviation':distribution(np.abs(finite-np.median(finite))) if len(finite) else distribution([])}
    verify_asset(model_ref)
    result={'member':row['member'],'role':row['role'],'frames':len(p),'raw_source':row['result'],'model':model_ref,
        'solver':'global_articulated_OSIM_IK','all_frame_original_reliable_reconstruction':distribution(error),
        'regions':{g:distribution(error[:,js]) for g,js in groups.items()},
        'markers':{n:distribution(error[:,j]) for j,n in enumerate(names)},'point_distance_variation':pair_distance,
        'counts':{'original_samples':int(reasons.size),'original_reliable_samples':int((reasons==0).sum()),
            'original_bad_or_missing_samples':int((reasons!=0).sum()),'repaired_samples_used':0,
            'finite_reconstruction_samples':int(np.isfinite(error).sum())},
        'coordinate_checks':legal,'states':asset(folder/'states.npz'),'elapsed_s':time.monotonic()-started,
        'engineering_acceptance':'pending_user_confirmation_after_distributions','A_qualified':False,
        'independent_joint_pose_accuracy_claim':False,'cross_action_reference':'Original noncalibration markers; q is inferred by global IK, not an independent pose reference'}
    return write_new(folder/'result.json',result)


def run(config,output,root,actor_id=None):
    from osim_alignment import environment
    cfg=json.loads(Path(config).read_text());output=Path(output);output.mkdir(parents=True,exist_ok=False)
    identities=[asset(config),asset(root/cfg['policy']),asset(cfg['template']),asset(cfg['participant_table']),asset(root/cfg['quality_index'])]
    if asset(cfg['template'])['sha256']!=cfg['template_sha256']:raise ValueError('Registered skeletal prior changed')
    paths=[root/'utils/motiogen/evalkit/alignment'/n for n in ('optical_articulated.py','optical_articulated_model.py','optical_rom_binding.py','articulated_ik.py','optical_sources.py','optical_pipeline.py','object_registry.py','artifacts.py')]
    paths += [root/'utils/motiogen/evalkit/k'/n for n in ('constraints.py','fixed_geometry.py')]
    paths += [root/'utils/motiogen/evalkit/rom/gold.py',root/'python/scripts/osim_optical_articulated.py',root/'python/scripts/osim_alignment.py']
    identities += [asset(p) for p in paths]
    if cfg.get('scalar_ROM_binding'):
        identities.append(asset(cfg['scalar_ROM_binding']['contract']))
        identities.append(asset(json.load(open(cfg['scalar_ROM_binding']['contract']))['provenance']['file']))
    index=read(asset(root/cfg['quality_index']));actors=[read(r['result']) for r in index['actors']]
    if actor_id:actors=[a for a in actors if a['natural_actor_id']==actor_id]
    if not actors:raise ValueError('Requested original actor is absent')
    for actor in actors:
        for r in actor['records']:
            identities.append(r['result']);v=read(r['result']);identities.extend([v['decoded'],v['quality']])
    for ref in identities:verify_asset(ref)
    for path in [Path(config),*paths]:
        target=output/'implementation'/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    env=environment();registration=write_new(output/'registration.json',{'config':cfg,'identities':identities,'environment':env,
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'actor_ids':[a['natural_actor_id'] for a in actors],'original_roster_actors':13,'original_roster_motions':195,
        'input_scope':'Complete existing actor records; no newly defined development window','uses_IMU':False,'K_used':False,
        'historical_exposure':'All records have historical development exposure; held-out from this calibration only, not blind'})
    template,height=native.prepare(cfg['template'],output/'template',cfg)
    with open(cfg['participant_table']) as f:table={r['ID']:r for r in csv.DictReader(f)}
    started=time.monotonic();done=[]
    try:
        for actor in sorted(actors,key=lambda a:a['natural_actor_id']):
            aid=actor['natural_actor_id'];folder=output/aid.replace('/','_');folder.mkdir()
            calibration=calibrate(actor,cfg,template,height,table[aid.split('/')[-1]],folder/'calibration')
            model=read(calibration)['model'];records=[]
            with ProcessPoolExecutor(max_workers=cfg.get('validation_workers',1),mp_context=multiprocessing.get_context('spawn')) as pool:
                pending={pool.submit(evaluate_record,row,model,cfg,folder/f'record_{i:02d}'):row for i,row in enumerate(actor['records'])}
                while pending:
                    ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                    for future in ready:
                        row=pending.pop(future)
                        try:result=future.result()
                        except BaseException:
                            for f in pending:f.cancel()
                            # Python 3.11 has no public terminate_workers(); do not leave
                            # the executor context waiting through unrelated whole motions.
                            for worker in list(pool._processes.values()):worker.terminate()
                            raise
                        records.append({'member':row['member'],'role':row['role'],'result':result})
                    progress(output/'progress.json',{'state':'running','actor':aid,'completed_records':len(records),'actor_records':len(actor['records']),
                        'elapsed_s':time.monotonic()-started,'actor_model':model})
            records.sort(key=lambda r:r['member'])
            result=write_new(folder/'result.json',{'natural_actor_id':aid,'modality':'optical','pose_solver':'global_articulated_OSIM_IK',
                'calibration':calibration,'model':model,'records':records,'uses_IMU':False,'A_qualified':False})
            done.append({'actor_id':aid,'result':result})
        for ref in identities:verify_asset(ref)
        if environment()!=env:raise ValueError('Registered environment changed during IK')
        write_new(output/'index.json',{'registration':registration,'actors':done,'A_qualified':False,'K_allowed':False})
        progress(output/'progress.json',{'state':'completed','actors':len(done),'elapsed_s':time.monotonic()-started})
    except BaseException as exc:
        progress(output/'progress.json',{'state':'failed','error':repr(exc),'actors_completed':len(done),'elapsed_s':time.monotonic()-started})
        raise
