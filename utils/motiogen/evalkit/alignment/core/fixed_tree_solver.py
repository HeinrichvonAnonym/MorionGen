"""One deterministic fixed-tree policy, independent of source marker names.

The numerical implementation is the frozen ReviewedFixedTreeIK, not a fork.
Only causal initialization and missing-run orchestration are exposed here.
Prescreened original observations are the sole fitting/scoring input.
"""
import numpy as np
from ..fixed_tree_ik_review import (ReviewedFixedTreeIK, causal_analytic_initial,
                                  solve_review, TRACE_FIELDS)
from ..fixed_tree_ik import euler
from .optical_prescreen import require_prescreen

DEFAULT_IK = dict(max_iterations=120, gradient_tolerance=1e-6,
    relative_cost_tolerance=1e-6, step_tolerance=1e-6, initial_damping=.001,
    maximum_rotation_step_rad=.35, chunk_frames=256)


def solve(skeleton, marker_names, owners, sites, raw, prescreen, *,
          analytic_world_rotations=None, settings=None, history_max_age_s=.1,
          block_frames=8, log_error_m=.029653552787807513, offset_frame='parent', progress=None):
    """Return all frames, including missing/budget failures; never select methods.

    Optional analytic frames must be current-frame source constructions, not
    frames filled from the future. The bounded look-back is performed here.
    Settings are explicit run inputs. The logging threshold is the frozen
    reviewed trace threshold only; it has no effect on search or qualification.
    """
    require_prescreen(prescreen, raw)
    if offset_frame!='parent':
        raise ValueError('This reviewed solver requires parent-fixed joint offsets')
    if not 0 <= history_max_age_s <= .1 or not isinstance(block_frames, int) or block_frames<1:
        raise ValueError('Causal history must be bounded by 100 ms')
    settings = dict(DEFAULT_IK if settings is None else settings)
    if settings['max_iterations']<1:
        raise ValueError('Positive fixed iteration budget required')
    if len(set(marker_names))!=len(marker_names) or len(owners)!=len(marker_names):
        raise ValueError('Explicit one-to-one marker ordering required')
    p = raw.original_only()[:, [raw.names.index(n) for n in marker_names]]
    t, n, joints = np.asarray(raw.times), len(p), len(skeleton.names)
    frames = (np.full((n,joints,3,3), np.nan) if analytic_world_rotations is None
              else np.asarray(analytic_world_rotations,float))
    if frames.shape!=(n,joints,3,3):
        raise ValueError('One current analytic frame per body and original clock row')
    finite=np.isfinite(frames).all((-1,-2))
    f=frames[finite]
    if len(f) and (not np.allclose(f.swapaxes(-1,-2)@f,np.eye(3),atol=1e-10,rtol=0)
                   or not np.allclose(np.linalg.det(f),1.,atol=1e-10,rtol=0)):
        raise ValueError('Analytic source frames must be proper rotations')
    ik = ReviewedFixedTreeIK(skeleton, owners, sites)
    local=np.broadcast_to(np.eye(3),(n,joints,3,3)).copy(); root=np.zeros((n,3))
    status=np.full(n,-1,np.int8); iterations=np.zeros(n,int); gradient=np.full(n,np.nan)
    reclassified=np.zeros(n,bool); history=np.full(n,-1,int); seeds=np.full((n,joints),-1,int)
    traces=[]; good=np.isfinite(p).all(-1).any(1)
    edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
    for start,stop in edges.reshape(-1,2):
        sl=slice(start,stop)
        q,r,source=causal_analytic_initial(ik,frames[sl],p[sl],t[sl],history_max_age_s)
        seeds[sl]=np.where(source>=0,source+start,-1)
        result=solve_review(ik,p[sl],q,r,t[sl],settings,final_gradient_check=True,
            causal_history=True,history_max_age_s=history_max_age_s,block_frames=block_frames,
            baseline_failures=np.zeros(stop-start,bool),log_error_m=log_error_m,
            progress=(lambda count:progress(start+count)) if progress else None)
        local[sl],root[sl],_,status[sl],iterations[sl]=result[:5]
        d=result[5];gradient[sl]=d['final_gradient_inf'];reclassified[sl]=d['final_check_reclassified']
        history[sl]=np.where(d['history_source']>=0,d['history_source']+start,-1)
        trace=d['trace'].copy();trace[:,1]+=start;traces.append(trace)
    predictions=ik.evaluate(local,root)
    residual=np.linalg.norm(predictions-p,axis=-1)
    return {'rotations_rad':euler(skeleton,local),'local_rotations':local,
        'root_translation_m':root,'predictions_m':predictions,'marker_residual_m':residual,
        'solver_status':status,'solver_iterations':iterations,'final_gradient_inf':gradient,
        'final_check_reclassified':reclassified,'initial_history_source':history,
        'initial_analytic_source':seeds,'trace':np.concatenate(traces) if traces else np.empty((0,len(TRACE_FIELDS))),
        'trace_fields':TRACE_FIELDS,'frames':n,'original_reliable_points':int(np.isfinite(residual).sum()),
        'repaired_samples_used':0,'settings':settings,'history_max_age_s':history_max_age_s,
        'block_frames':block_frames,'prescreen':prescreen,'k2_0_allowed':False}


def calibrate(skeleton, marker_names, owners, sites, calibration, prescreen, *,
              analytic_world_rotations, settings=None, interval_s=.5,
              maximum_iterations=100, geometry_stop_m=.0001,
              geometry_objective=None, history_max_age_s=.1, progress=None):
    """Additive public entry for the existing equal-action geometry calibration.

    Source adapters provide explicit tracking seeds, not a fitted reference.
    The previous generic geometry least-squares and reviewed pose solver are
    reused unchanged. A time-only grid is an optimization quadrature; all
    original calibration frames remain in the later full IK/acceptance scope.
    No validation record, repaired observation or future analytic seed enters.
    """
    from ..fixed_tree_ik import calibrate_geometry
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
        offsets,new_sites=calibrate_geometry(skeleton,owners,local,root,p,weight,
            initial_offsets,initial_sites,objective)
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
    return skeleton,sites,{'history':history,'geometry_stable':stable,
        'original_calibration_frames':[len(r.times) for r in calibration],
        'calibration_frame_indices':[ix.tolist() for ix in selected],
        'initial_analytic_source':[s.tolist() for s in seed_sources],
        'calibration_interval_s':interval_s,'calibration_max_iterations':maximum_iterations,
        'geometry_stop_m':geometry_stop_m,'geometry_objective':objective,
        'equal_action_weighting':True,'repaired_samples_used':0,'validation_records_used':0,
        'time_grid_does_not_reduce_full_IK_or_acceptance_denominator':True,
        'initial_offsets_m':initial_offsets.tolist(),'initial_sites_m':initial_sites.tolist(),
        'anatomical_accuracy_claim':False,'k2_0_allowed':False}
