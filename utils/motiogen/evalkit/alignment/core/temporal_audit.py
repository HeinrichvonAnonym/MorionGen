"""Offline diagnostics only: never imported by the causal solver.

Lag scans and central differences intentionally inspect complete frozen output
trajectories. None of these values may enter the initializer or objective.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .actor_projection import IDS
from .actor_projection_v2 import bend
from .certification import distribution


def audit_history(ledger,config):
    time=ledger['time'];dt=np.diff(time);status=ledger['solver_status'];warm=ledger['warm_start']
    if np.any(dt<=0):raise ValueError('Nonmonotonic native clock')
    expected=np.r_[False,(status[:-1]==1)&(dt>0)&(dt<=config['single_candidate']['history_max_age_s'])]
    if not np.array_equal(warm,expected):raise ValueError('Incorrect causal history eligibility')
    if not np.isnan(ledger['previous_time'][0]) or not np.array_equal(ledger['previous_time'][1:],time[:-1]):raise ValueError('Future/non-immediate predecessor')
    if not np.array_equal(ledger['history_dt'][1:],dt):raise ValueError('Changed native clock')
    if not np.all(ledger['initializations']==1) or np.max(ledger['solver_iterations'])>120:raise ValueError('Candidate or iteration budget changed')
    if np.any(ledger['temporal_objective'][~warm]!=0):raise ValueError('Temporal loss on fallback frame')
    return dict(frames=len(time),warm_frames=int(warm.sum()),first_frame_fallback=1,
        previous_not_converged=int((status[:-1]!=1).sum()),clock_gap_fallback=int(((status[:-1]==1)&(dt>.1)).sum()),
        warm_fraction=float(warm.mean()),one_initialization_per_frame=True,no_future_predecessors=True)


def rotation_steps(rotations):
    return np.degrees(Rotation.from_matrix(rotations[:-1].transpose(0,2,1)@rotations[1:]).magnitude())


def movement_audit(ledger,source,baseline_unlocked):
    names=ledger['coordinate_names'].tolist();old_names=baseline_unlocked['coordinate_names'].tolist();t=ledger['time'];dt=np.diff(t)
    if not np.array_equal(t,baseline_unlocked['time']):raise ValueError('Pairing clock mismatch')
    result={}
    for side,label in [('l','L'),('r','R')]:
        angle=np.degrees(ledger['q'][:,names.index('subtalar_angle_'+side)]);step=abs(np.diff(angle))
        old=np.degrees(baseline_unlocked['q'][:,old_names.index('subtalar_angle_'+side)]);fixed=abs(np.diff(old))>5
        j=IDS[label+'Foot'];target=rotation_steps(ledger['target_transforms'][:,j,:3,:3]);valid=source['rotation_valid'][:-1,j]&source['rotation_valid'][1:,j]
        A=source['frames'][:,j,:3,:3];observed=np.full(len(step),np.nan)
        observed[valid]=np.degrees(Rotation.from_matrix(A[:-1][valid].transpose(0,2,1)@A[1:][valid]).magnitude())
        result[side]=dict(adjacent_pairs=len(step),subtalar_over_5deg_pairs=int((step>5).sum()),foot_world_over_5deg_pairs=int((target>5).sum()),
            subtalar_velocity_abs_max_deg_s=float(np.max(step/dt)),foot_world_velocity_abs_max_deg_s=float(np.max(target/dt)),
            source_world_over_5deg_pairs=int((observed>5).sum()),source_observed_pairs=int(valid.sum()),
            fixed_c9_unlocked_jump_pairs=int(fixed.sum()),fixed_pair_source_foot_step_deg=distribution(observed[fixed]),
            fixed_pair_target_foot_step_deg=distribution(target[fixed]),all_target_foot_step_deg=distribution(target))
    return result


def _interpolate_valid(time,values,valid,query):
    hi=np.searchsorted(time,query,side='left');in_range=(query>=time[0])&(query<=time[-1]);hi=np.clip(hi,0,len(time)-1);lo=np.maximum(hi-1,0)
    exact=query==time[hi];span=time[hi]-time[lo];fraction=np.divide(query-time[lo],span,out=np.zeros(len(query)),where=span>0)
    v=values[lo]+fraction[:,None]*(values[hi]-values[lo]);v[exact]=values[hi[exact]]
    ok=in_range&np.where(exact,valid[hi],valid[lo]&valid[hi]&(span>0)&(span<=.1))
    return v,ok


def lag_audit(ledger,source,protocol):
    t=ledger['time'];A=source['frames'][...,:3,3];K=ledger['target_transforms'][...,:3,3];pv=source['position_valid'];channels={}
    if not np.array_equal(t,source['time']):raise ValueError('Lag audit source clock mismatch')
    channels['pelvis_root_xyz']=(A[:,0],K[:,0],pv[:,0])
    for side,label in [('left','L'),('right','R')]:
        ids=[IDS[label+k] for k in ('Thigh','Shank','Foot')]
        a=bend(*(A[:,i] for i in ids));k=bend(*(K[:,i] for i in ids));ok=pv[:,ids].all(1)&np.isfinite(a)&np.isfinite(k)
        channels[side+'_geometric_knee']=(a[:,None],k[:,None],ok)
    result={};lags=protocol['scan_ms']
    for name,(a,k,valid) in channels.items():
        shifted=[];masks=[]
        for lag in lags:
            values,ok=_interpolate_valid(t,a,valid,t-lag/1000);shifted.append(values);masks.append(ok)
        mask=valid&np.isfinite(k).all(1)&np.logical_and.reduce(masks);costs=[]
        for values in shifted:
            delta=k[mask]-values[mask];delta-=delta.mean(0) if len(delta) else 0
            costs.append(float(np.mean(np.sum(delta*delta,axis=1))) if len(delta) else None)
        if not mask.any():result[name]=dict(frames=0,best_lag_ms=None,costs=costs);continue
        best=min(range(len(lags)),key=lambda i:(costs[i],abs(lags[i]),lags[i]));zero=costs[lags.index(0)]
        improvement=(zero-costs[best])/zero if zero>1e-24 else 0.
        result[name]=dict(frames=int(mask.sum()),best_lag_ms=lags[best],evidenced_lag_ms=lags[best] if improvement>=protocol['nontrivial_min_improvement_fraction'] else 0,
            relative_improvement_vs_zero=improvement,lags_ms=lags,costs=costs,units='m2' if name=='pelvis_root_xyz' else 'deg2',
            main_scores_shifted=False,source_motion_variation_rms=float(np.sqrt(np.mean(np.sum((a[mask]-a[mask].mean(0))**2,axis=1)))))
    return result


def grid_warning_occupancy(q,names,curves,support):
    """Nearest-cell lookup is a proxy, never an all-frame native path proof."""
    knees=np.array([0.,60.,120.]);ankles=np.array([-25.,0.,25.]);subs=np.arange(-35.,35.125,.25);result={}
    for side in ('l','r'):
        table=np.zeros((3,3,len(subs)),bool);seen=set()
        for row in curves:
            if row['side']!=side:continue
            key=(int(np.where(knees==row['knee_deg'])[0][0]),int(np.where(ankles==row['ankle_deg'])[0][0]))
            if key in seen or np.shape(row['warnings'])!=(len(subs),):raise ValueError('Invalid frozen warning grid')
            seen.add(key);table[key]=row['warnings']
        if len(seen)!=9:raise ValueError('Incomplete frozen warning grid')
        k,a,s=[np.degrees(q[:,names.index(prefix+side)]) for prefix in ('knee_angle_','ankle_angle_','subtalar_angle_')]
        if not np.isfinite([k,a,s]).all() or np.any(abs(s)>35+1e-10):raise ValueError('Nonfinite or out-of-domain trajectory')
        ki=np.argmin(abs(k[:,None]-knees),axis=1);ai=np.argmin(abs(a[:,None]-ankles),axis=1);si=np.clip(np.rint((s+35)/.25).astype(int),0,len(subs)-1)
        flag=table[ki,ai,si];local=(abs(k-knees[ki])<=support['knee_distance_deg'])&(abs(a-ankles[ai])<=support['ankle_distance_deg'])&(abs(s-subs[si])<=support['subtalar_distance_deg'])
        result[side]=dict(frames=len(q),nearest_cell_warning_frames=int(flag.sum()),nearest_cell_warning_fraction=float(flag.mean()),
            local_support_frames=int(local.sum()),unsupported_frames=int((~local).sum()),local_warning_frames=int((flag&local).sum()),
            local_warning_fraction_all_frames=float((flag&local).mean()),local_warning_fraction_supported=float(flag[local].mean()) if local.any() else None,
            actual_all_frame_derivative_failure_rate_proved=False)
    return result
