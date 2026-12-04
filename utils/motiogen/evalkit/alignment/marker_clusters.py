"""One frozen marker-cluster geometry across actions, independent of K fitting.

Three declared support markers define observable segment placement. Other
markers test the frozen geometry without participating in validation placement.
This validates surface-cluster rigidity, not anatomical joint-centre truth.
"""
from __future__ import annotations
import numpy as np


def distance_profile(points, names):
    """Rigid-shape invariants, independent of any fitted pose or template.

    Quantiles describe the observations; they are never measurement error
    bounds or an automatic admission rule. Sorted pair distances additionally
    test whether a mere relabeling could explain the observed shape changes.
    """
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(len(names),3) or len(names)<3 or not len(p):
        raise ValueError('Named multi-point source trajectories required')
    quantiles=[0.,.01,.05,.5,.95,.99,1.];pairs=[];distances=[]
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            d=np.linalg.norm(p[:,i]-p[:,j],axis=-1);valid=np.isfinite(d);ids=np.flatnonzero(valid)
            values=d[valid];distances.append(d)
            if len(values):
                q=np.quantile(values,quantiles);step=abs(np.diff(d));finite=np.isfinite(step)
                pair={'markers':[names[i],names[j]],'valid_frames':len(values),'total_frames':len(p),
                      'distance_quantiles_m':q.tolist(),'max_distance_frame':int(ids[np.argmax(values)]),
                      'min_distance_frame':int(ids[np.argmin(values)]),
                      'maximum_adjacent_distance_change_m':float(step[finite].max()) if finite.any() else None,
                      'any_fixed_shape_endpoint_error_lower_bound_m':float((q[-1]-q[0])/4),
                      'central_98_percent_endpoint_lower_bound_m':float((q[-2]-q[1])/4)}
            else:pair={'markers':[names[i],names[j]],'valid_frames':0,'total_frames':len(p)}
            pairs.append(pair)
    d=np.stack(distances,-1);valid=np.isfinite(d).all(-1);sorted_d=np.sort(d[valid],axis=-1)
    permutation_invariant=None
    if len(sorted_d):
        q=np.quantile(sorted_d,quantiles,axis=0)
        permutation_invariant={'complete_frames':len(sorted_d),'distance_rank_quantiles_m':q.tolist(),
            'endpoint_error_lower_bound_m':float(np.max(q[-1]-q[0])/4),
            'central_98_percent_endpoint_lower_bound_m':float(np.max(q[-2]-q[1])/4)}
    return {'quantile_probabilities':quantiles,'pairs':pairs,'permutation_invariant':permutation_invariant,
            'missing_frames_preserved':True,'threshold_fitted':False,'k_fit_used':False,
            'qualification':'diagnostic only; no independent measurement uncertainty supplied'}


def direct_frames(points, support):
    p=np.asarray(points,float);a,b,c=support
    if len(set(support))!=3 or min(support)<0 or max(support)>=p.shape[1]:
        raise ValueError('Three distinct named support markers required')
    u=p[:,b]-p[:,a];v=p[:,c]-p[:,a]
    length=np.linalg.norm(u,axis=-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        x=u/length[:,None];v=v-(v*x).sum(-1)[:,None]*x
        span=np.linalg.norm(v,axis=-1);y=v/span[:,None];z=np.cross(x,y)
    valid=np.isfinite(p[:,support]).all((1,2))&(length>0)&(span>1e-8)
    frames=np.full((len(p),4,4),np.nan)
    frames[valid]=np.eye(4);frames[valid,:3,:3]=np.stack([x,y,z],axis=-1)[valid]
    frames[valid,:3,3]=p[valid,a]
    return frames,valid


def calibrate(recordings,support):
    if len(recordings)<2 or len({r['recording_id'] for r in recordings})!=len(recordings):
        raise ValueError('Distinct calibration actions required')
    means=[];counts=[]
    for row in recordings:
        p=np.asarray(row['points']);f,valid=direct_frames(p,support)
        local=np.einsum('tji,tkj->tki',f[:,:3,:3],p-f[:,None,:3,3]);local[~valid]=np.nan
        count=np.isfinite(local).all(-1).sum(0)
        # A missing target cannot silently be supplied from another actor or pose.
        if np.any(count==0):raise ValueError('Calibration action has an entirely unobserved required cluster marker')
        means.append(np.nanmean(local,axis=0));counts.append(count.tolist())
    template=np.mean(means,axis=0)
    return {'template_m':template.tolist(),'support_indices':list(support),
            'calibration_recordings':[r['recording_id'] for r in recordings],
            'valid_counts':counts,'weighting':'Equal action means; no action may silently lose a required marker',
            'geometry_origin':'Raw optical surface-marker cluster; anatomical axes and centres not inferred',
            'k_fit_used':False}


def track(points,calibration,recording_id):
    if recording_id in calibration['calibration_recordings']:
        role='calibration_reconstruction'
    else:role='held_out_marker_reconstruction'
    p=np.asarray(points,float);template=np.asarray(calibration['template_m']);ids=calibration['support_indices']
    if p.shape[1:]!=template.shape:raise ValueError('Marker semantics/shape differs from frozen cluster')
    _,valid=direct_frames(p,ids);frames=np.full((len(p),4,4),np.nan)
    a=template[ids];center=a.mean(0);a=a-center
    if np.linalg.svd(a,compute_uv=False)[1]<=1e-8:raise ValueError('Cluster orientation unidentifiable')
    observed=p[valid][:,ids];origin=observed.mean(1);b=observed-origin[:,None]
    u,_,vh=np.linalg.svd(np.einsum('mi,tmj->tij',a,b))
    correction=np.broadcast_to(np.eye(3),(len(observed),3,3)).copy()
    correction[:,2,2]=np.linalg.det(vh.swapaxes(-1,-2)@u.swapaxes(-1,-2))
    rotation=vh.swapaxes(-1,-2)@correction@u.swapaxes(-1,-2)
    frames[valid]=np.eye(4);frames[valid,:3,:3]=rotation
    frames[valid,:3,3]=origin-np.einsum('tij,j->ti',rotation,center)
    prediction=np.einsum('tij,mj->tmi',frames[:,:3,:3],template)+frames[:,None,:3,3]
    error=np.linalg.norm(prediction-p,axis=-1)
    withheld=[i for i in range(len(template)) if i not in ids]
    rows=[]
    for i in range(len(template)):
        finite=np.isfinite(error[:,i]);values=error[finite,i]
        rows.append({'marker_index':i,'used_for_placement':i in ids,'valid':int(finite.sum()),'total':len(p),
                     'maximum_error_m':float(values.max()) if len(values) else None,
                     'median_error_m':float(np.median(values)) if len(values) else None})
    return frames,{'recording_id':recording_id,'role':role,'frames':len(p),'placed_frames':int(valid.sum()),
                   'held_out_marker_indices':withheld,'markers':rows,'qualification':'unqualified_without_independent_measurement_bound',
                   'withheld_markers_used_for_validation_pose':False,'k_fit_used':False}
