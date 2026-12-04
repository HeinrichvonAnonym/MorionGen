"""One least-squares rigid calibration, with no validation-based selection."""
from __future__ import annotations
import numpy as np
from .marker_clusters import direct_frames,track
from .transforms import inverse


def calibration_placements(points,template):
    p=np.asarray(points,float);valid=np.isfinite(p).all(-1);weights=valid.astype(float)
    count=weights.sum(-1);safe=np.where(valid[...,None],p,0)
    ca=weights@template/np.maximum(count,1)[:,None]
    cb=safe.sum(1)/np.maximum(count,1)[:,None]
    a=template[None]-ca[:,None];b=np.where(valid[...,None],p-cb[:,None],0)
    covariance=np.einsum('tmi,tmj,tm->tij',a,b,weights)
    u,s,vh=np.linalg.svd(covariance);good=(count>=3)&(s[:,1]>1e-16)
    sign=np.broadcast_to(np.eye(3),(len(p),3,3)).copy();sign[:,2,2]=np.linalg.det(vh.swapaxes(-1,-2)@u.swapaxes(-1,-2))
    r=vh.swapaxes(-1,-2)@sign@u.swapaxes(-1,-2)
    f=np.full((len(p),4,4),np.nan);f[good]=np.eye(4);f[good,:3,:3]=r[good]
    f[good,:3,3]=cb[good]-np.einsum('tij,tj->ti',r[good],ca[good])
    return f


def shared_shape(records,initial,support,*,maximum_iterations=20,convergence_m=1e-10):
    """Equal-action generalized Procrustes; every raw reliable sample contributes.

    Auxiliary calibration placements may use all observed cluster points. The
    noncalibration placement rule uses only the preregistered support triad.
    No robust/residual mask or frame rejection is introduced by this optimizer.
    """
    template=np.array(initial,float,copy=True);history=[]
    if not np.isfinite(template).all():raise ValueError('Initial identifiable optical geometry required')
    for step in range(maximum_iterations):
        means=[]
        for points in records:
            f=calibration_placements(points,template)
            local=np.einsum('tji,tmj->tmi',f[:,:3,:3],points-f[:,None,:3,3])
            mean=np.full_like(template,np.nan)
            for marker in range(len(template)):
                good=np.isfinite(local[:,marker]).all(-1)
                if good.any():mean[marker]=local[good,marker].mean(0)
            means.append(mean)
        means=np.asarray(means);count=np.isfinite(means).all(-1).sum(0)
        if np.any(count==0):raise ValueError('Required calibration point is unobserved')
        candidate=np.nansum(means,axis=0)/count[:,None]
        gauge,good=direct_frames(candidate[None],support)
        if not good[0]:raise ValueError('Calibration support became unidentifiable')
        inv=inverse(gauge[0]);candidate=candidate@inv[:3,:3].T+inv[:3,3]
        change=float(np.linalg.norm(candidate-template,axis=-1).max());history.append(change);template=candidate
        if change<=convergence_m:break
    return template,{'algorithm':'equal_action_generalized_procrustes','iterations':len(history),
        'maximum_iterations':maximum_iterations,'convergence_m':convergence_m,'parameter_change_m':history,
        'residual_based_sample_mask':False,'validation_used':False,'independent_reference_from_auxiliary_pose':False}


def support_placement(points,local,support):
    return track(points,{'template_m':np.asarray(local).tolist(),'support_indices':support,
                         'calibration_recordings':[]},'noncalibration_observation')[0]


def complementary_reference(local,support,held):
    """Freeze the best spatial conditioning using calibration geometry only."""
    local=np.asarray(local);choices=[]
    for replaced in range(3):
        ids=list(support);ids[replaced]=held
        centered=local[ids]-local[ids].mean(0);s=np.linalg.svd(centered,compute_uv=False)
        choices.append({'replace_index':replaced,'support_indices':ids,'second_singular_value_m':float(s[1])})
    best=max(choices,key=lambda r:r['second_singular_value_m'])
    return {'selected_replace_index':best['replace_index'],'candidates':choices,
        'selection':'largest second singular value of frozen calibration geometry; no motion-validation residual',
        'validation_points_removed':False}
