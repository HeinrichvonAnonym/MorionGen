"""Fixed targets; censored events remain missing, never fabricated zeros."""
import numpy as np
from .s8_core2a_math import wrench_components,runs

TARGETS={'foot_force_vector_rmse_bw':.10,'foot_cop_planar_rmse_m':.02,
         'foot_free_moment_vector_rmse_bwh':.002,'foot_vertical_peak_error_bw':.15,
         'foot_impulse_error_per_bw_duration':.05}


def events(active,valid,quiet,family):
    result=[];n=len(valid)
    if family in ('walk','jump'):
        for foot in range(2):
            for lo,hi in runs(active[:,foot]):
                full=lo>0 and hi<n and valid[lo:hi].all()
                result.append(dict(foot=foot,start=int(lo),end=int(hi),complete=bool(full),kind='optical_contact_bout'))
    elif family=='squat':
        holds=[(lo,hi) for lo,hi in runs(quiet) if hi-lo>=250]
        if len(holds)>=2:
            lo,hi=holds[0][1]-1,holds[-1][0]+1
            for foot in range(2):result.append(dict(foot=foot,start=int(lo),end=int(hi),complete=bool(valid[lo:hi].all()),kind='quasistatic_endpoints'))
    else:
        for lo,hi in runs(quiet):
            if hi-lo<250:continue
            for foot in range(2):result.append(dict(foot=foot,start=int(lo),end=int(hi),complete=bool(valid[lo:hi].all()),kind='whole_optical_quiet_interval'))
    return result


def score(pred,gold,t,valid,mass,height,event_rows,extra_mask=None):
    bw=mass*9.80665;mask=valid.copy()
    if extra_mask is not None:mask&=extra_mask
    finite=np.isfinite(pred).all((1,2))&np.isfinite(gold).all((1,2));mask&=finite
    failed=int(np.sum(valid&~finite))
    p,pc,pm=wrench_components(pred);g,gc,gm=wrench_components(gold)
    foot=[]
    for k in range(2):
        force=np.linalg.norm(p[mask,k]-g[mask,k],axis=1)/bw
        copmask=mask&(g[:,k,1]>.05*bw)
        undefined=int(np.sum(copmask&~np.isfinite(pc[:,k]).all(1)))
        coperror=np.linalg.norm((pc[:,k]-gc[:,k])[:,[0,2]],axis=1)
        momenterror=np.linalg.norm(pm[:,k]-gm[:,k],axis=1)/(bw*height)
        peaks=[];impulses=[]
        for ev in event_rows:
            if ev['foot']!=k or not ev['complete']:continue
            lo,hi=ev['start'],ev['end']
            if hi-lo<2 or not mask[lo:hi].all():continue
            peaks.append(abs(p[lo:hi,k,1].max()-g[lo:hi,k,1].max())/bw)
            diff=np.trapezoid(p[lo:hi,k]-g[lo:hi,k],t[lo:hi],axis=0)
            impulses.append(np.linalg.norm(diff)/(bw*(t[hi-1]-t[lo])))
        partial_peaks=[];partial_impulses=[]
        for lo,hi in runs(mask):
            if hi-lo<2:continue
            partial_peaks.append(abs(p[lo:hi,k,1].max()-g[lo:hi,k,1].max())/bw)
            partial_impulses.append(np.linalg.norm(np.trapezoid(p[lo:hi,k]-g[lo:hi,k],t[lo:hi],axis=0))/(bw*(t[hi-1]-t[lo])))
        foot.append(dict(force_rmse=float(np.sqrt(np.mean(force**2))) if len(force) else None,
            cop_rmse=float(np.sqrt(np.mean(coperror[copmask]**2))) if copmask.any() and not undefined else None,
            free_rmse=float(np.sqrt(np.mean(momenterror[copmask]**2))) if copmask.any() and not undefined else None,
            cop_frames=int(copmask.sum()),undefined_predicted_cop=undefined,
            event_peak=max(peaks,default=None),event_impulse=max(impulses,default=None),complete_events=len(peaks),
            censored_segment_peak=max(partial_peaks,default=None),censored_segment_impulse=max(partial_impulses,default=None)))
    def maximum(key):return max((f[key] for f in foot if f[key] is not None),default=None)
    values=dict(foot_force_vector_rmse_bw=maximum('force_rmse'),foot_cop_planar_rmse_m=maximum('cop_rmse'),
        foot_free_moment_vector_rmse_bwh=maximum('free_rmse'),foot_vertical_peak_error_bw=maximum('event_peak'),
        foot_impulse_error_per_bw_duration=maximum('event_impulse'))
    undefined=sum(f['undefined_predicted_cop'] for f in foot)
    event_complete=all(f['complete_events']>0 for f in foot)
    passed=bool(mask.any() and failed==0 and not undefined and event_complete and all(values[k] is not None and values[k]<=v for k,v in TARGETS.items()))
    dif=(pred-gold).sum(1)[mask]
    norm=[values[k]/v for k,v in TARGETS.items() if values[k] is not None]
    return dict(frames=int(mask.sum()),failed_frames=failed,values=values,per_foot=foot,record_pass=passed,
        event_coverage_complete=event_complete,
        normalized_error=float(np.mean(norm)) if mask.any() and norm and not undefined and not failed else None,
        total_force_rmse_bw=float(np.sqrt(np.mean(np.sum(dif[:,:3]**2,axis=1)))/bw) if len(dif) else None,
        total_moment_rmse_bwh=float(np.sqrt(np.mean(np.sum(dif[:,3:]**2,axis=1)))/(bw*height)) if len(dif) else None,
        pairwise_foot_force_rmse_bw=float(np.sqrt(np.mean(np.sum((pred[mask,:,:3]-gold[mask,:,:3])**2,axis=2)))/bw) if mask.any() else None)


def rank_records(records):
    """Alias group unit, then worst action family; missingness stays failure."""
    groups={}
    for r in records:groups.setdefault((r['actor_id'],r['original_group']),[]).append(r)
    families={};errors=[]
    for rows in groups.values():
        s=[r['score'] for r in rows];family=rows[0]['family']
        families.setdefault(family,[]).append(all(a['record_pass'] for a in s))
        errors.append(max(a['normalized_error'] for a in s) if all(a['normalized_error'] is not None for a in s) else None)
    failure={f:1-float(np.mean(v)) for f,v in families.items()}
    return dict(groups=len(groups),family_failure=failure,worst_family_failure=max(failure.values(),default=1.),
        normalized_error=float(np.mean(errors)) if errors and all(x is not None for x in errors) else None)
