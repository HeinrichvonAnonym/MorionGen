"""Source-only trajectory IK, fixed optical root and original mechanics."""
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares

from .common import ROOT,save_json,sha256,identity
from .storage import write_motion
from .temporal_fk import OpticalModel
from .temporal_objective import OpticalTrajectoryObjective
from .temporal_optics import marker_noise,rigid_rotations,angle_noise,correlated_optical_scales

CONFIG=ROOT/'config/evalkit_x_20261122/reference_temporal.json'


def prepare(input_ik,first,last,initialization='raw',config_path=CONFIG):
    input_ik=Path(input_ik);config_path=Path(config_path);meta=json.loads((input_ik/'reference.json').read_text());calibration=Path(meta['calibration']);cal=json.loads((calibration/'calibration.json').read_text());config=json.loads(config_path.read_text())
    if meta.get('root_pose_policy')not in ('optical_cluster','optical_uncertainty_trajectory') or sha256(calibration/'calibrated_model.osim')!=meta['model_sha256']:raise ValueError('Bound approved optical-root reference and unchanged model required')
    with np.load(input_ik/'optical_reference_audit.npz') as d:
        full_times=d['times'];names=d['names'].tolist();full_observed=d['observed'];labels=d['coordinate_names'].tolist();full_q=d['coordinates_rad_m']
    if last is None:last=len(full_times)-1
    if not 0<=first<last<len(full_times) or last-first<4:raise ValueError('At least five retained source frames required')
    sl=slice(first,last+1);times=full_times[sl];observed=full_observed[sl];seed=full_q[sl].copy()
    if initialization in ['before','after']:
        pick=first if initialization=='before' else last
        for j,name in enumerate(labels):
            if not name.startswith('pelvis_'):seed[:,j]=full_q[pick,j]
    elif initialization!='raw':raise ValueError('Registered source-only initializations: raw/before/after')
    with np.load(calibration/'static_calibration.npz') as d:
        static=d['observations'];static_names=d['names'].tolist();static_times=d['times']
    static_rate=1/np.median(np.diff(static_times));sigma=marker_noise(static);bodies=[];obs_r=[];valid_r=[];scales=[];diagnostics=[];groups=[]
    increment_scales=config.get('scale_policy')=='correlated_optical_model_discrepancy'
    for body in sorted(set(cal['marker_bodies'].values())-{'pelvis'}):
        group=[n for n in names if cal['marker_bodies'][n]==body]
        if len(group)<3:
            diagnostics.append(dict(body=body,status='orientation_unobservable_fewer_than_three_markers',markers=group));continue
        local=np.array([cal['marker_locations_body_m'][n] for n in group]);idx=[names.index(n)for n in group];si=[static_names.index(n)for n in group]
        sr,sv,sres=rigid_rotations(local,static[:,si],config['cluster_second_singular_relative_minimum'])
        if sv.sum()<5:
            diagnostics.append(dict(body=body,status='static_rotation_unobservable',markers=group));continue
        scale,noise=angle_noise(local,sr,sv,sigma)
        source_points=full_observed[:,idx] if increment_scales else observed[:,idx]
        full_rr,full_rv,full_res=rigid_rotations(local,source_points,config['cluster_second_singular_relative_minimum'])
        rr,rv,res=(full_rr[sl],full_rv[sl],full_res[sl]) if increment_scales else (full_rr,full_rv,full_res)
        bodies.append(body);obs_r.append(rr);valid_r.append(rv);scales.append(scale)
        groups.append((local,source_points,full_rr,full_rv,static[:,si],sr,sv))
        diagnostics.append(dict(body=body,status='rotation_rate_observation_available',markers=group,angle_sigma_rad=scale,noise=noise,
            valid_frames=int(rv.sum()),missing_frames=int((~rv).sum()),dynamic_cluster_rms_m=float(np.sqrt(np.nanmean(res**2))) if rv.any()else None))
    if not bodies:raise ValueError('No observable rotation-rate cluster; do not silently fall back to framewise IK')
    scale_diagnostics=None
    if increment_scales:
        sigma,scales,scale_diagnostics=correlated_optical_scales(groups)
        for body,detail in zip(bodies,scale_diagnostics):
            next(d for d in diagnostics if d['body']==body).update(correlated_uncertainty=detail)
    rotations=np.moveaxis(np.array(obs_r),0,1);valid=np.moveaxis(np.array(valid_r),0,1)
    model=OpticalModel(calibration/'calibrated_model.osim',names,bodies,labels,seed)
    objective=OpticalTrajectoryObjective(model,observed,times,rotations,valid,np.array(scales),sigma,static_rate,config['continuity_weight'],increment_scales=increment_scales)
    x=np.clip(seed[:,model.cols],model.lower+1e-10,model.upper-1e-10).ravel()
    return objective,x,dict(input_ik=str(input_ik),meta=meta,calibration=str(calibration),first=first,last=last,names=names,labels=labels,seed=seed,times=times,observed=observed,
        marker_sigma_m=sigma,static_rate_hz=static_rate,rotation_bodies=bodies,rotation_observations=rotations,rotation_valid=valid,cluster_diagnostics=diagnostics,config=config,config_path=str(config_path),scale_diagnostics=scale_diagnostics)


def run(input_ik,output,first=0,last=None,initialization='raw',config_path=CONFIG,warm_start=None):
    import opensim as osim
    osim.Logger.removeFileSink();output=Path(output)
    if output.exists():raise FileExistsError('Preserve all temporal initializations, failures and framewise references')
    output.mkdir(parents=True);tick=time.monotonic();objective,x0,info=prepare(input_ik,first,last,initialization,config_path)
    meta=info['meta'];config=info['config'];model=objective.model
    if warm_start is not None:
        warm_start=Path(warm_start);wm=json.loads((warm_start/'reference.json').read_text());wr=json.loads((warm_start/'registration.json').read_text())
        if wm['source_sha256']!=meta['source_sha256']or wm['model_sha256']!=meta['model_sha256']or wr['first_frame']!=first or wr['last_frame']!=info['last']:raise ValueError('Numerical continuation input binding mismatch')
        if wr.get('physical_objective_config_sha256',wr['config_sha256'])!=config.get('physical_objective_config_sha256',sha256(config_path)):raise ValueError('Numerical continuation must preserve the physical objective configuration')
        with np.load(warm_start/'optical_reference_audit.npz')as d:
            if not np.array_equal(d['times'],info['times'])or d['coordinate_names'].tolist()!=info['labels']:raise ValueError('Continuation clock/coordinate mismatch')
            x0=d['coordinates_rad_m'][:,model.cols].ravel()
    registration=dict(identity=identity(),status='source_only_temporal_reference_pilot',input_reference=str(input_ik),config_path=info['config_path'],config_sha256=sha256(config_path),input_reference_receipt_sha256=sha256(Path(input_ik)/'reference.json'),
        source_sha256=meta['source_sha256'],model_sha256=meta['model_sha256'],first_frame=info['first'],last_frame=info['last'],initialization=initialization,
        marker_sigma_m=info['marker_sigma_m'],static_rate_hz=info['static_rate_hz'],rotation_clusters=info['cluster_diagnostics'],no_force_or_X_error_read=True,reference_qualification=False,
        uncertainty_statistics_use_full_original_optics=config.get('scale_policy')=='correlated_optical_model_discrepancy',
        numerical_warm_start=str(warm_start)if warm_start else None,
        physical_objective_config_sha256=config.get('physical_objective_config_sha256',sha256(config_path)),
        implementation_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(__file__).with_name('temporal_fk.py'),Path(__file__).with_name('temporal_objective.py'),Path(__file__).with_name('temporal_optics.py')]})
    save_json(output/'registration.json',registration);initial=objective.costs(x0)
    if config['optimizer']=='sparse_projected_LM':
        from .temporal_optimizer import solve
        fit=solve(objective,x0,config,progress=lambda d:save_json(output/'optimizer_progress.json',dict(d,elapsed_s=time.monotonic()-tick,source_frames=objective.n,no_force_or_X_read=True,reference_qualification=False)))
    else:
        fit=least_squares(objective.residual,x0,jac=objective.jacobian,bounds=(np.tile(model.lower,objective.n),np.tile(model.upper,objective.n)),method='trf',tr_solver='lsmr',
            x_scale='jac',max_nfev=config['max_nfev'],ftol=config['ftol'],xtol=config['xtol'],gtol=config['gtol'])
    costs=objective.costs(fit.x)
    if not np.isfinite(fit.x).all() or costs['total_cost_m2']>initial['total_cost_m2']+1e-10:raise RuntimeError('Temporal objective did not descend; preserve failed pilot')
    q=info['seed'].copy();rotations=[];all_rotations=[]
    for frame,row in enumerate(fit.x.reshape(objective.n,objective.q)):
        model.set_pose(frame,row);q[frame]=[model.coords.get(n).getValue(model.state)for n in info['labels']]
        _,r=model.values(frame,row);rotations.append(r)
        ar,_=model.full_body_values(frame,row);all_rotations.append(ar)
    root_cols=[i for i,n in enumerate(info['labels'])if n.startswith('pelvis_')]
    if not np.array_equal(q[:,root_cols],info['seed'][:,root_cols]):raise RuntimeError('Temporal solver altered the fixed optical root')
    if sha256(Path(info['calibration'])/'calibrated_model.osim')!=meta['model_sha256']:raise RuntimeError('Original model changed')
    p,_=objective.values(fit.x);errors=np.linalg.norm(p-info['observed'],axis=-1);head=np.array([n.startswith('head_')for n in info['names']]);r=np.array(rotations)
    angle=np.arccos(np.clip((np.trace(np.swapaxes(r[:-1],-1,-2)@r[1:],axis1=-2,axis2=-1)-1)/2,-1,1))
    write_motion(output/'kinematics_raw.mot',info['times'],info['labels'],q)
    np.savez_compressed(output/'optical_reference_audit.npz',times=info['times'],names=np.array(info['names']),observed=info['observed'],marker_valid=np.isfinite(info['observed']).all(-1),marker_error_m=errors,coordinate_names=np.array(info['labels']),coordinates_rad_m=q)
    all_rotations=np.array(all_rotations);all_steps=np.arccos(np.clip((np.trace(np.swapaxes(all_rotations[:-1],-1,-2)@all_rotations[1:],axis1=-2,axis2=-1)-1)/2,-1,1))
    np.savez_compressed(output/'temporal_rotation_audit.npz',times=info['times'],body_names=np.array(info['rotation_bodies']),model_rotations=r,optical_rotations=info['rotation_observations'],optical_rotation_valid=info['rotation_valid'],all_body_names=np.array(model.body_names),all_model_rotations=all_rotations)
    with np.load(Path(input_ik)/'optical_root_audit.npz')as d:
        keys={'times','root_coordinates_rad_m','exported_root_coordinates_rad_m','cluster_error_m','cluster_singular_values_m','raw_observed_root_coordinates_rad_m','raw_observed_cluster_error_m'}
        root_data={key:d[key][info['first']:info['last']+1]if key in keys else d[key]for key in d.files}
    np.savez_compressed(output/'optical_root_audit.npz',**root_data)
    result=dict(meta,status='temporal_optical_reference_diagnostic_not_qualified',frames=objective.n,motion_sha256=sha256(output/'kinematics_raw.mot'),
        physical_clock=dict(meta['physical_clock'],first_frame_index=int(round(info['times'][0]/np.median(np.diff(info['times']))))),
        root_pose_policy=meta['root_pose_policy']+'_temporal_remaining_joints',solver='All valid optical markers + physical rotation-error-rate trajectory IK; approved optical root held after its independent construction, original model and couplers',
        all_marker_rms_m=float(np.sqrt(np.nanmean(errors**2))),body_marker_rms_m=float(np.sqrt(np.nanmean(errors[:,~head]**2))),head_in_torso_marker_rms_m=float(np.sqrt(np.nanmean(errors[:,head]**2))),maximum_marker_error_m=float(np.nanmax(errors)),
        temporal_config_sha256=sha256(config_path),temporal_registration_sha256=sha256(output/'registration.json'),initial_costs=initial,final_costs=costs,
        optimizer_success=bool(fit.success),optimizer_status=int(fit.status),optimizer_message=str(fit.message),nfev=int(fit.nfev),njev=int(fit.njev),optimality=float(fit.optimality),
        optimizer_history=fit.get('history',[]),identity=identity(),missing_marker_samples=int(np.sum(~np.isfinite(info['observed']).all(-1))),
        maximum_all_body_rotation_step_rad=float(all_steps.max()),all_body_rotation_count=len(model.body_names),
        root_cluster_rms_m=float(np.sqrt(np.nanmean(root_data['cluster_error_m']**2))),root_cluster_audit_sha256=sha256(output/'optical_root_audit.npz'),
        filtering='Raw temporal IK; no additional filter or changed scoring bandwidth',
        maximum_observed_body_rotation_step_rad=float(angle.max()),initialization=initialization,window_only=first!=0 or objective.n!=meta['frames'],
        no_force_read=True,no_K_fit=True,mechanical_model_unchanged=True,formal_qualification=False,elapsed_s=time.monotonic()-tick)
    if meta['root_pose_policy']=='optical_uncertainty_trajectory':
        result.pop('root_only_remaining_coordinates_unchanged',None)
        result.update(remaining_joint_refit_performed=True,root_trajectory_held_unchanged_during_joint_refit=True)
    save_json(output/'reference.json',result);return result
