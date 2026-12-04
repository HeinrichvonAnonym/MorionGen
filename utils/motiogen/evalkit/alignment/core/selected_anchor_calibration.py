"""Additive selected-anchor calibration; old solver and interfaces stay untouched.

The outer algorithm is the shared fixed_tree_solver.calibrate, reproduced with
only its geometry update dispatched to an explicit prior mask. Empty mask is
regression-tested against that original entry. It is NOT a new IK algorithm.
"""
import numpy as np
from .fixed_tree_solver import DEFAULT_IK, ReviewedFixedTreeIK, causal_analytic_initial
from .optical_prescreen import require_prescreen
from ..fixed_tree_ik import forward, calibrate_geometry


def conditional_monitor_sites(skeleton, owners, observations, local, root, weights):
    """One-way attachment estimates at frozen primary geometry/poses; no pose update."""
    world, origin=forward(skeleton,local,root)
    observed=np.asarray(observations);owners=np.asarray(owners)
    relative=np.einsum('tmji,tmj->tmi',world[:,owners],observed-origin[:,owners])
    valid=np.isfinite(relative).all(-1);w=np.asarray(weights)[:,None]*valid
    if np.any(w.sum(0)<=0):
        raise ValueError('Each monitoring point needs original calibration observations')
    sites=(np.where(valid[...,None],relative,0.)*w[...,None]).sum(0)/w.sum(0)[:,None]
    return sites,valid.sum(0)


def selected_anchor_geometry(skeleton, owners, local, root, observations, weights,
                             prior_offsets, prior_sites, config, free_offset_bodies=()):
    """Remove only named offset priors; attachment/other-offset priors are unchanged."""
    names=tuple(free_offset_bodies)
    if len(set(names))!=len(names) or any(n not in skeleton.names[1:] for n in names):
        raise ValueError('Unique non-root offset body names required')
    if not names:
        return calibrate_geometry(skeleton,owners,local,root,observations,weights,
                                  prior_offsets,prior_sites,config)
    world,_=forward(skeleton,local,root)
    n,m=len(skeleton.names),len(owners);size=3*(n-1+m)
    prior=np.r_[prior_offsets[1:].ravel(),prior_sites.ravel()]
    sigma=np.r_[np.full(3*(n-1),config['offset_prior_m']),
                np.full(3*m,config['local_attachment_prior_m'])]
    for name in names:
        j=skeleton.names.index(name);sigma[3*(j-1):3*j]=np.inf
    A=np.diag(1/sigma**2);b=prior/sigma**2
    for k,owner in enumerate(owners):
        good=np.isfinite(observations[:,k]).all(-1)
        design=np.zeros((good.sum(),3,size))
        design[:,:,3*(n-1+k):3*(n+k)]=world[good,owner]
        j=owner
        while j>0:
            parent=skeleton.parents[j];design[:,:,3*(j-1):3*j]=world[good,parent];j=parent
        w=weights[good]/config['marker_scale_m']**2;y=observations[good,k]-root[good]
        A+=np.einsum('tid,tie,t->de',design,design,w,optimize=True)
        b+=np.einsum('tid,ti,t->d',design,y,w,optimize=True)
    result=np.linalg.solve(A,b)
    return np.vstack([np.zeros(3),result[:3*(n-1)].reshape(-1,3)]),result[3*(n-1):].reshape(-1,3)


def calibrate_selected_anchors(skeleton, marker_names, owners, sites, calibration, prescreen, *,
              analytic_world_rotations, settings=None, interval_s=.5,
              maximum_iterations=100, geometry_stop_m=.0001,
              geometry_objective=None, history_max_age_s=.1, progress=None,
              free_offset_bodies=(), return_quadrature_poses=False):
    """Additive public entry for the existing equal-action geometry calibration.

    Source adapters provide explicit tracking seeds, not a fitted reference.
    The previous generic geometry least-squares and reviewed pose solver are
    reused unchanged. A time-only grid is an optimization quadrature; all
    original calibration frames remain in the later full IK/acceptance scope.
    No validation record, repaired observation or future analytic seed enters.
    """
    from .osim_compiler import FixedSkeleton
    if (len(calibration)!=2 or len(analytic_world_rotations)!=2
            or any(r.role!='calibration' for r in calibration)
            or len({r.actor for r in calibration})!=1
            or not 0<=history_max_age_s<=.1 or interval_s<=0
            or maximum_iterations<1 or geometry_stop_m<=0):
        raise ValueError('Two original calibration actions and fixed positive policy required')
    settings=dict(DEFAULT_IK if settings is None else settings)
    objective=dict(geometry_objective or dict(marker_scale_m=.01,
        offset_prior_m=.02,local_attachment_prior_m=.03))
    initial_offsets=skeleton.offsets_m.copy();initial_sites=np.array(sites,copy=True)
    ik=ReviewedFixedTreeIK(skeleton,owners,sites)
    selected=[];observations=[];locals_=[];roots=[];weights=[];seed_sources=[]
    for raw,frames in zip(calibration,analytic_world_rotations):
        require_prescreen(prescreen,raw)
        p=raw.original_only()[:,[raw.names.index(n) for n in marker_names]]
        frames=np.asarray(frames,float)
        if frames.shape!=(len(p),len(skeleton.names),3,3):
            raise ValueError('One current-frame analytic rotation per original clock row required')
        # Initialize on the FULL original clock before selecting the time grid.
        good=np.isfinite(p).all(-1).any(1);q=np.broadcast_to(np.eye(3),frames.shape).copy()
        root=np.zeros((len(p),3));source=np.full((len(p),len(skeleton.names)),-1,int)
        edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
        for start,stop in edges.reshape(-1,2):
            q[start:stop],root[start:stop],s=causal_analytic_initial(
                ik,frames[start:stop],p[start:stop],raw.times[start:stop],history_max_age_s)
            source[start:stop]=np.where(s>=0,s+start,-1)
        target=np.arange(raw.times[0],raw.times[-1]+1e-12,interval_s)
        ix=np.unique(np.minimum(np.searchsorted(raw.times,target),len(p)-1))
        if not good[ix].any():raise ValueError('No original observations on fixed calibration quadrature')
        selected.append(ix);observations.append(p[ix]);locals_.append(q[ix]);roots.append(root[ix])
        weights.append(np.full(len(ix),1/(2*len(ix))));seed_sources.append(source[ix])
    p=np.concatenate(observations);local=np.concatenate(locals_);root=np.concatenate(roots)
    weight=np.concatenate(weights);history=[];stable=False
    for iteration in range(maximum_iterations):
        ik=ReviewedFixedTreeIK(skeleton,owners,sites)
        status=np.empty(len(p),np.int8);prediction=np.empty_like(p)
        for start in range(0,len(p),settings['chunk_frames']):
            sl=slice(start,start+settings['chunk_frames'])
            result=ik.solve_diagnosed_batch(p[sl],local[sl],root[sl],settings,final_gradient_check=True)
            local[sl],root[sl],prediction[sl],status[sl]=result[:4]
        offsets,new_sites=selected_anchor_geometry(skeleton,owners,local,root,p,weight,
            initial_offsets,initial_sites,objective,free_offset_bodies)
        change=max(float(np.linalg.norm(offsets-skeleton.offsets_m,axis=1).max()),
                   float(np.linalg.norm(new_sites-sites,axis=1).max()))
        error=np.linalg.norm(prediction-p,axis=-1);finite=error[np.isfinite(error)]
        history.append({'iteration':iteration+1,'geometry_change_max_m':change,
            'pose_failure_frames':int((status<=0).sum()),
            'before_geometry_update_RMS_m':float(np.sqrt(np.mean(finite**2)))})
        skeleton=FixedSkeleton(skeleton.names,skeleton.parents,offsets,skeleton.orders)
        sites=new_sites;stable=change<=geometry_stop_m
        if progress:progress(history[-1])
        if stable:break
    metadata={'history':history,'geometry_stable':stable,
        'original_calibration_frames':[len(r.times) for r in calibration],
        'calibration_frame_indices':[ix.tolist() for ix in selected],
        'initial_analytic_source':[s.tolist() for s in seed_sources],
        'calibration_interval_s':interval_s,'calibration_max_iterations':maximum_iterations,
        'geometry_stop_m':geometry_stop_m,'geometry_objective':objective,
        'equal_action_weighting':True,'repaired_samples_used':0,'validation_records_used':0,
        'time_grid_does_not_reduce_full_IK_or_acceptance_denominator':True,
        'initial_offsets_m':initial_offsets.tolist(),'initial_sites_m':initial_sites.tolist(),
        'anatomical_accuracy_claim':False,'k2_0_allowed':False}
    metadata['free_offset_bodies']=list(free_offset_bodies)
    if return_quadrature_poses:
        return skeleton,sites,metadata,{'local_rotations':local,'root_translation_m':root,'weights':weight}
    return skeleton,sites,metadata
