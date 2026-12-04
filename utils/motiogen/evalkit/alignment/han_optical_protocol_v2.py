"""Han v2: frozen D numerical calibration and approved 89/6 source roles.

Numerical functions below are byte-for-byte extracted from b0ddb2fd D.
Their historical-role metadata describes the frozen source-mask registration;
the production protocol separately registers three unique calibration actions.
No free chest translation is exposed by this production adapter.
"""
import numpy as np
from .core import selected_anchor_calibration as selected
from .core import osim_compiler as compiler
from .core.fixed_tree_solver import ReviewedFixedTreeIK, causal_analytic_initial
from .core.optical_prescreen import require_prescreen
from . import native_optical_tracking as native
from .han_anchor_pilot import MONITORS, primary_names, monitoring_sites, initialization


def select_added_action(actor):
    """Select a new action by source name, independent of any fitted residual."""
    original=set(actor['calibration_motions'])
    for action in ('squat','chair'):
        candidates=sorted((r for r in actor['records']
            if r['source']['action']==action and r['motion'] not in original),key=lambda r:r['motion'])
        if candidates:return candidates[0],action=='chair'
    raise ValueError('No additional retained squat or chair; explicit review required')


def prepare_inputs(actor,cfg,oldprep,read):
    """The original two-action seed and source masks are unchanged from D."""
    oldcal=read(oldprep['calibration'])
    original=[native.load_motion(r,cfg) for r in actor['records'] if r['role']=='calibration']
    sk,owners,sites,frames,seed=native.han_seed(original,cfg)
    assert np.array_equal(sk.offsets_m,np.array(oldcal['calibration']['initial_offsets_m']))
    assert np.array_equal(sites,np.array(oldcal['calibration']['initial_sites_m']))
    by={r.motion:(r,a) for r,a in zip(original,frames)}
    added=next(r for r in actor['records'] if r['motion']==actor['production_calibration_motions'][-1])
    raw=native.load_motion(added,cfg);by[raw.motion]=(raw,native.han_frames(raw,cfg,seed['dimensions'])[0])
    raws=[by[n][0] for n in actor['production_calibration_motions']]
    analytic=[by[n][1] for n in actor['production_calibration_motions']]
    return sk,owners,sites,raws,analytic,seed


def geometry_update(sk,owners,local,root,p,weights,prior_offsets,prior_sites,objective,free_offsets,free_sites):
    """Original linear geometry objective, with explicitly removed site priors."""
    world,_=selected.forward(sk,local,root);n=len(sk.names);m=len(owners);size=3*(n-1+m)
    prior=np.r_[prior_offsets[1:].ravel(),prior_sites.ravel()]
    precision=np.r_[np.full(3*(n-1),1/objective['offset_prior_m']**2),
                    np.full(3*m,1/objective['local_attachment_prior_m']**2)]
    for b in free_offsets:
        j=sk.names.index(b);assert j>0;precision[3*(j-1):3*j]=0
    for k,owner in enumerate(owners):
        if sk.names[owner] in free_sites:precision[3*(n-1+k):3*(n+k)]=0
    A=np.diag(precision);rhs=prior*precision
    for k,owner in enumerate(owners):
        good=np.isfinite(p[:,k]).all(-1);design=np.zeros((good.sum(),3,size))
        design[:,:,3*(n-1+k):3*(n+k)]=world[good,owner];j=owner
        while j>0:
            parent=sk.parents[j];design[:,:,3*(j-1):3*j]=world[good,parent];j=parent
        w=weights[good]/objective['marker_scale_m']**2;y=p[good,k]-root[good]
        A+=np.einsum('tid,tie,t->de',design,design,w,optimize=True)
        rhs+=np.einsum('tid,ti,t->d',design,y,w,optimize=True)
    spectrum=np.linalg.eigvalsh(A)
    if spectrum[0]<=np.finfo(float).eps*size*spectrum[-1]:raise ValueError('Numerically rank-deficient geometry objective')
    x=np.linalg.solve(A,rhs);sites=x[3*(n-1):].reshape(-1,3)
    for b in free_sites:
        v=sites[np.asarray(owners)==sk.names.index(b)]
        if len(v)<3 or np.linalg.svd(v-v.mean(0),compute_uv=False)[1]<=1e-10:
            raise ValueError('Selected body template became collinear')
    return np.vstack([np.zeros(3),x[:3*(n-1)].reshape(-1,3)]),sites,float(spectrum[-1]/spectrum[0])


def calibrate_three(sk,names,owners,sites,raws,prescreen,frames,*,cfg,calibration_ids,progress=None):
    """Three equal-action calibration; original raw roles/masks stay untouched."""
    if len(raws)!=3 or [r.motion for r in raws]!=list(calibration_ids):raise ValueError('Preregistered three actions required')
    if sum(r.role=='calibration' for r in raws)!=2 or len({r.actor for r in raws})!=1:
        raise ValueError('Exactly two original calibrations plus one approved diagnostic action')
    settings=cfg['ik'];initial_offsets=sk.offsets_m.copy();initial_sites=np.array(sites,copy=True)
    selected_ids=[];observations=[];locals_=[];roots=[];weights=[];seed_sources=[]
    for raw,analytic in zip(raws,frames):
        require_prescreen(prescreen,raw)
        p=raw.original_only()[:,[raw.names.index(n) for n in names]]
        good=np.isfinite(p).all(-1).any(1);q=np.broadcast_to(np.eye(3),analytic.shape).copy();root=np.zeros((len(p),3))
        source=np.full((len(p),len(sk.names)),-1,int);ik=ReviewedFixedTreeIK(sk,owners,sites)
        edges=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
        for start,stop in edges.reshape(-1,2):
            q[start:stop],root[start:stop],sources=causal_analytic_initial(ik,analytic[start:stop],p[start:stop],raw.times[start:stop],cfg['history_max_age_s'])
            source[start:stop]=np.where(sources>=0,sources+start,-1)
        target=np.arange(raw.times[0],raw.times[-1]+1e-12,cfg['calibration_interval_s'])
        ids=np.unique(np.minimum(np.searchsorted(raw.times,target),len(p)-1))
        if not good[ids].any():raise ValueError('No original reliable observations on time quadrature')
        selected_ids.append(ids);observations.append(p[ids]);locals_.append(q[ids]);roots.append(root[ids])
        weights.append(np.full(len(ids),1/(3*len(ids))));seed_sources.append(source[ids])
    p=np.concatenate(observations);local=np.concatenate(locals_);root=np.concatenate(roots);weight=np.concatenate(weights)
    history=[];stable=False;free=('Thorax','LThigh','RThigh')
    for iteration in range(cfg['calibration_max_iterations']):
        ik=ReviewedFixedTreeIK(sk,owners,sites);status=np.empty(len(p),np.int8);prediction=np.empty_like(p)
        for start in range(0,len(p),settings['chunk_frames']):
            sl=slice(start,start+settings['chunk_frames'])
            result=ik.solve_diagnosed_batch(p[sl],local[sl],root[sl],settings,final_gradient_check=True)
            local[sl],root[sl],prediction[sl],status[sl]=result[:4]
        offsets,new_sites,condition=geometry_update(sk,owners,local,root,p,weight,initial_offsets,initial_sites,cfg['calibration_objective'],free,free)
        change=max(float(np.linalg.norm(offsets-sk.offsets_m,axis=1).max()),float(np.linalg.norm(new_sites-sites,axis=1).max()))
        error=np.linalg.norm(prediction-p,axis=-1);finite=error[np.isfinite(error)]
        history.append(dict(iteration=iteration+1,geometry_change_max_m=change,pose_failure_frames=int((status<=0).sum()),
            before_geometry_update_RMS_m=float(np.sqrt(np.mean(finite**2))),geometry_normal_condition=condition))
        sk=compiler.FixedSkeleton(sk.names,sk.parents,offsets,sk.orders);sites=new_sites
        stable=change<=cfg['geometry_stop_m']
        if progress:progress(history[-1])
        if stable:break
    metadata=dict(history=history,geometry_stable=stable,initial_offsets_m=initial_offsets.tolist(),initial_sites_m=initial_sites.tolist(),
        calibration_frame_indices=[v.tolist() for v in selected_ids],initial_analytic_source=[v.tolist() for v in seed_sources],
        original_calibration_frames=[len(r.times) for r in raws],calibration_ids=list(calibration_ids),original_roles=[r.role for r in raws],
        calibration_interval_s=cfg['calibration_interval_s'],calibration_max_iterations=cfg['calibration_max_iterations'],geometry_stop_m=cfg['geometry_stop_m'],
        free_offset_bodies=list(free),free_attachment_prior_bodies=list(free),geometry_objective=cfg['calibration_objective'],equal_action_weighting=True,
        action_weight_sums=[float(w.sum()) for w in weights],repaired_samples_used=0,original_validation_records_used=1,diagnostic_holdout_records_used=0,
        formal_calibration_registration_changed=False)
    return sk,sites,metadata,dict(local_rotations=local,root_translation_m=root,weights=weight)
