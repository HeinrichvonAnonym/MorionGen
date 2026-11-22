"""Complete-original optical-only root trajectory with whole-marker holdout.

No force, residual or X score is an input. Spatial holdout cannot identify
coherent soft-tissue motion; neither the discrepancy budget nor CV is a claim
of anatomical accuracy or an independent uncertainty bound.
"""
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.spatial.transform import Rotation

from .common import ROOT,save_json,sha256,stamp
from .solver import quadrature
from .temporal_optics import local_residuals

CONFIG=ROOT/'config/evalkit_x_20261122/reference_root_trajectory.json'


def rigid_fit(local,observed,relative_minimum=1e-6):
    """Batch Kabsch for complete noncollinear point sets; preserve proper SO(3)."""
    local=np.asarray(local,float);observed=np.asarray(observed,float)
    if local.ndim!=2 or local.shape[1]!=3 or len(local)<3 or observed.ndim!=3 or observed.shape[1:]!=local.shape or not np.isfinite(local).all()or not np.isfinite(observed).all():raise ValueError('Complete finite optical cluster required')
    a=local-local.mean(axis=0);b=observed-observed.mean(axis=1,keepdims=True)
    sa=np.linalg.svd(a,compute_uv=False);sb=np.linalg.svd(b,compute_uv=False)
    if sa[1]<=relative_minimum*sa[0]or np.any(sb[:,1]<=relative_minimum*sb[:,0]):raise ValueError('Unobservable optical rigid cluster')
    u,_,vt=np.linalg.svd(np.einsum('mi,tmj->tij',a,b));v=np.swapaxes(vt,-1,-2)
    v[:,:,-1]*=np.where(np.linalg.det(v@np.swapaxes(u,-1,-2))<0,-1.,1.)[:,None]
    rotations=v@np.swapaxes(u,-1,-2);origins=observed.mean(axis=1)-np.einsum('tij,j->ti',rotations,local.mean(axis=0))
    predicted=np.einsum('tij,mj->tmi',rotations,local)+origins[:,None]
    return rotations,origins,predicted


def correlation_time(residuals,times):
    values=np.asarray(residuals,float);times=np.asarray(times,float)
    if len(times)<20 or len(values)!=len(times)or not np.isfinite(values).all()or not np.allclose(np.diff(times),np.median(np.diff(times)),rtol=1e-7,atol=1e-10):raise ValueError('Complete uniform static optical residuals required')
    centered=values-values.mean(axis=0);acf=[]
    for lag in range(1,len(values)//4+1):
        a,b=centered[:-lag],centered[lag:];denominator=np.sqrt(np.sum(a*a)*np.sum(b*b))
        if denominator<=0:raise ValueError('No measured static optical variation for correlation')
        acf.append(float(np.sum(a*b)/denominator))
    crossing=next((i+1 for i,c in enumerate(acf)if c<=np.exp(-1)),None)
    if crossing is None:raise ValueError('Static correlation-time crossing unresolved; no invented smoothing scale')
    return crossing*float(np.median(np.diff(times))),dict(first_one_over_e_lag=crossing,static_samples=len(values),maximum_lag=len(acf),autocorrelation=acf)


def smooth_points(times,points,tau):
    times=np.asarray(times,float);points=np.asarray(points,float)
    if len(times)<5 or len(points)!=len(times)or np.any(np.diff(times)<=0)or tau<0 or not np.isfinite(points).all():raise ValueError('Finite complete optical series and nonnegative time scale required')
    if tau==0:return points.copy()
    # Physical quadrature makes the same objective meaningful across sample
    # densities. A common scalar operator preserves rigid-frame equivariance.
    return make_smoothing_spline(times,points.reshape(len(times),-1),w=quadrature(times),lam=tau**4,axis=0)(times).reshape(points.shape)


def fit_optical(local,observed,times,static,static_times,settings,progress=None):
    local=np.asarray(local,float);observed=np.asarray(observed,float);static=np.asarray(static,float);times=np.asarray(times,float)
    if len(local)<4 or not np.isfinite(observed).all()or not np.isfinite(static).all():raise ValueError('All primary pelvis markers must remain observed for this initial control')
    threshold=settings['cluster_second_singular_relative_minimum'];sr,_,_=rigid_fit(local,static,threshold)
    sres=local_residuals(local,static,sr,np.ones(len(static),bool));tcorr,corr=correlation_time(sres,static_times)
    weighted=quadrature(times)/(times[-1]-times[0]);block=int(np.ceil(tcorr/np.median(np.diff(times))));rows=[];fits={}
    for multiplier in settings['tau_correlation_multipliers']:
        tau=float(multiplier*tcorr);smoothed=smooth_points(times,observed,tau);folds=[];squared_errors=[]
        for held in range(len(local)):
            train=np.arange(len(local))!=held;raw_r,_,raw_p=rigid_fit(local[train],observed[:,train],threshold)
            r,p,fit_p=rigid_fit(local[train],smoothed[:,train],threshold)
            tr,_,_=rigid_fit(local[train],static[:,train],threshold)
            sd=local_residuals(local[train],static[:,train],tr,np.ones(len(static),bool));dd=local_residuals(local[train],observed[:,train],raw_r,np.ones(len(times),bool))
            sigma=float(np.sqrt(np.mean(sd**2)+np.mean(dd**2)))
            if sigma<=0 or not np.isfinite(sigma):raise ValueError('No measured optical discrepancy for root budget')
            displacement=float(np.sqrt(weighted@np.mean((fit_p-raw_p)**2,axis=(1,2))))
            prediction=np.einsum('tij,j->ti',r,local[held])+p
            se=np.sum((prediction-observed[:,held])**2,axis=1);squared_errors.append(se)
            folds.append(dict(held_marker_index=held,held_vector_rmse_m=float(np.sqrt(weighted@se)),
                training_discrepancy_coordinate_rms_m=sigma,root_marker_change_coordinate_rms_m=displacement,
                uncertainty_budget_pass=displacement<=settings['uncertainty_budget_multiplier']*sigma+1e-12))
        all_se=np.array(squared_errors).mean(axis=0)
        blocks=[dict(first_frame=i,last_frame=min(i+block,len(times))-1,mean_squared_error_m2=float(np.mean(all_se[i:i+block])))for i in range(0,len(times),block)]
        row=dict(tau_s=tau,multiplier=multiplier,eligible=all(f['uncertainty_budget_pass']for f in folds),
            held_marker_vector_rmse_m=float(np.sqrt(weighted@all_se)),folds=folds,time_blocks=blocks)
        rows.append(row);fits[tau]=smoothed
        if progress:progress(dict(completed_taus=len(rows),registered_taus=len(settings['tau_correlation_multipliers']),last=row))
    eligible=[r for r in rows if r['eligible']]
    if not eligible:raise ValueError('No optical root candidate meets the registered discrepancy budget')
    selected=min(eligible,key=lambda r:(r['held_marker_vector_rmse_m'],r['tau_s']));smooth=fits[selected['tau_s']]
    r,p,fit_p=rigid_fit(local,smooth,threshold);rr,rp,raw_p=rigid_fit(local,observed,threshold)
    dres=local_residuals(local,observed,rr,np.ones(len(times),bool));sigma=float(np.sqrt(np.mean(sres**2)+np.mean(dres**2)))
    change=float(np.sqrt(weighted@np.mean((fit_p-raw_p)**2,axis=(1,2))));budget=change<=settings['uncertainty_budget_multiplier']*sigma+1e-12
    result=dict(static_correlation_time_s=tcorr,static_correlation=corr,cv_time_block_samples=block,candidates=rows,
        selected_tau_s=selected['tau_s'],selected_multiplier=selected['multiplier'],selected_held_marker_vector_rmse_m=selected['held_marker_vector_rmse_m'],
        selected_grid_endpoint=selected['multiplier']in [min(settings['tau_correlation_multipliers']),max(settings['tau_correlation_multipliers'])],
        final_discrepancy_coordinate_rms_m=sigma,final_root_marker_change_coordinate_rms_m=change,final_uncertainty_budget_pass=budget,
        coherent_error_identifiable=False,formal_reference_qualification=False)
    return result,dict(rotations=r,origins=p,smoothed_points=smooth,raw_rotations=rr,raw_origins=rp,predicted_points=fit_p)


def optical_run(input_ik,output,config_path=CONFIG):
    """Root-only optical CV/pose output, before any model or load diagnostic."""
    input_ik,output,config_path=map(Path,(input_ik,output,config_path));tick=time.monotonic()
    if output.exists():raise FileExistsError('Preserve prior optical root fits and CV results')
    meta=json.loads((input_ik/'reference.json').read_text());calibration=Path(meta['calibration']);cal=json.loads((calibration/'calibration.json').read_text());cfg=json.loads(config_path.read_text())
    if meta['model_sha256']!=sha256(calibration/'calibrated_model.osim'):raise ValueError('Original mechanical model changed')
    with np.load(input_ik/'optical_reference_audit.npz')as d:
        names=d['names'].tolist();ids=[i for i,n in enumerate(names)if cal['marker_bodies'][n]=='pelvis'];observed=d['observed'][:,ids];times=d['times']
    if len(times)!=meta['frames']or meta.get('window_only',False):raise ValueError('Root optical selection must use a complete original, not a diagnostic crop')
    local=np.array([cal['marker_locations_body_m'][names[i]]for i in ids])
    with np.load(calibration/'static_calibration.npz')as d:sn=d['names'].tolist();static=d['observations'][:,[sn.index(names[i])for i in ids]];st=d['times']
    output.mkdir(parents=True)
    registration=dict(time=stamp(),status='optical_root_rules_registered_before_CV',input_ik=str(input_ik),input_receipt_sha256=sha256(input_ik/'reference.json'),
        optical_arrays_sha256=sha256(input_ik/'optical_reference_audit.npz'),static_arrays_sha256=sha256(calibration/'static_calibration.npz'),
        config_sha256=sha256(config_path),source_sha256=meta['source_sha256'],model_sha256=meta['model_sha256'],
        implementation_sha256={str(p.relative_to(ROOT)):sha256(p)for p in [Path(__file__),Path(__file__).with_name('temporal_optics.py')]},
        no_force_or_X_error_read=True,all_primary_pelvis_markers=[names[i]for i in ids],complete_original_frames=len(times))
    save_json(output/'registration.json',registration)
    result,arrays=fit_optical(local,observed,times,static,st,cfg,progress=lambda d:save_json(output/'progress.json',dict(completed_taus=d['completed_taus'],registered_taus=d['registered_taus'],elapsed_s=time.monotonic()-tick)))
    np.savez_compressed(output/'root_optical_fit.npz',times=times,marker_names=np.array([names[i]for i in ids]),local_marker_positions=local,observed=observed,**arrays)
    result.update(time=stamp(),input_ik=str(input_ik),frames=len(times),marker_names=[names[i]for i in ids],registration_sha256=sha256(output/'registration.json'),
        arrays_sha256=sha256(output/'root_optical_fit.npz'),no_force_or_X_error_read=True,elapsed_s=time.monotonic()-tick)
    save_json(output/'optical_cv.json',result);return result
