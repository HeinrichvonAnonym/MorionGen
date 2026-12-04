"""Experimental Han C/D source adapter. No production architecture changes.

C analytically eliminates exactly three unconstrained chest translations at
EVERY objective/Jacobian evaluation. The reviewed 120-step LM, causal policy,
and stopping checks are copied unchanged except those evaluation call sites.
D changes only the registered diagnostic calibration selection/site priors.
This module is registered and hashed in the external run, never certifiable.
"""
from pathlib import Path
import copy, json, xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .alignment.core import fixed_tree_solver as solver
from .alignment.core import selected_anchor_calibration as selected
from .alignment.core import osim_compiler as compiler
from .alignment.core import certification as cert
from .alignment.core.optical_prescreen import require_prescreen

ReviewedFixedTreeIK=solver.ReviewedFixedTreeIK
causal_analytic_initial=solver.causal_analytic_initial
solve_review=solver.solve_review
TRACE_FIELDS=solver.TRACE_FIELDS
DEFAULT_IK=solver.DEFAULT_IK
euler=solver.euler


class ProjectedThoraxIK(ReviewedFixedTreeIK):
    def __init__(self,skeleton,owners,sites):
        super().__init__(skeleton,owners,sites)
        self.chest=skeleton.names.index('Thorax')
        self.upper_markers=self.descendants[self.chest]

    def projected(self,local,root,points,jacobian=False):
        value=super().evaluate(local,root,jacobian)
        pred,J=value if jacobian else (value,None)
        valid=np.isfinite(points).all(-1)&self.upper_markers[None,:]
        count=valid.sum(1);den=np.maximum(count,1)
        delta=np.where(valid[...,None],points-pred,0.).sum(1)/den[:,None]
        pred[:,self.upper_markers]+=delta[:,None]
        if not jacobian:return pred
        mean=np.where(valid[...,None,None],J,0.).sum(1)/den[:,None,None]
        J[:,self.upper_markers]-=mean[:,None]
        return pred,J

    def released_translation(self,local,root,points):
        base=super().evaluate(local,root)
        valid=np.isfinite(points).all(-1)&self.upper_markers[None,:]
        count=valid.sum(1)
        delta=np.where(valid[...,None],points-base,0.).sum(1)/np.maximum(count,1)[:,None]
        return delta,count

    def solve_diagnosed_batch(self, points, local, root, config, *, final_gradient_check=True):
        """Same v3 steps. Only the final stopping check changes solver behavior.

        Phase 0 logs each attempted step; phase 1 is the final-state gradient.
        Trace selection happens afterwards and never affects the search.
        """
        p=np.asarray(points,float);local=np.array(local,copy=True);root=np.array(root,copy=True)
        if not np.isfinite(local).all() or not np.isfinite(root).all():raise ValueError('Nonfinite initial state')
        valid=np.isfinite(p).all(-1)
        if np.isinf(p).any():raise ValueError('Infinite observations')
        status=np.zeros(len(p),np.int8);status[~valid.any(1)]=-1
        iterations=np.zeros(len(p),int);damping=np.full(len(p),config['initial_damping']);active=status==0;trace=[]
        for iteration in range(config['max_iterations']):
            ix=np.flatnonzero(active)
            if not len(ix):break
            pred,J=self.projected(local[ix],root[ix],p[ix],True)
            residual=np.where(valid[ix,:,None],pred-p[ix],0.);J*=valid[ix,:,None,None]
            flat=J.reshape(len(ix),-1,J.shape[-1]);gradient=np.einsum('tmd,tm->td',flat,residual.reshape(len(ix),-1))
            A=np.swapaxes(flat,-1,-2)@flat;cost=(residual**2).sum((1,2));gmax=np.max(np.abs(gradient),axis=1)
            iterations[ix]=iteration+1;stationary=gmax<=config['gradient_tolerance']
            status[ix[stationary]]=1;active[ix[stationary]]=False
            diagonal=np.diagonal(A,axis1=-2,axis2=-1).copy()
            rotation_scale=diagonal[:,:3*self.n].reshape(-1,self.n,3).mean(-1)
            diagonal[:,:3*self.n]=np.repeat(rotation_scale,3,axis=1);diagonal=np.maximum(diagonal,1e-8)
            before_damping=damping[ix].copy()
            A[:,np.arange(A.shape[-1]),np.arange(A.shape[-1])]+=damping[ix,None]*diagonal
            step=np.linalg.solve(A,-gradient[...,None])[...,0]
            rotations=step[:,:3*self.n].reshape(-1,self.n,3)
            # The original implementation clips a view into step. Preserve that
            # behavior, including its use in the local-model agreement estimate.
            scale=np.minimum(1.,config['maximum_rotation_step_rad']/np.maximum(np.linalg.norm(rotations,axis=-1),1e-15))
            clipped=np.any(scale<1.,axis=1);rotations*=scale[...,None]
            candidate=local[ix]@Rotation.from_rotvec(rotations.reshape(-1,3)).as_matrix().reshape(local[ix].shape)
            candidate_root=root[ix]+step[:,-3:];trial=self.projected(candidate,candidate_root,p[ix])
            newcost=(np.where(valid[ix,:,None],trial-p[ix],0.)**2).sum((1,2))
            predicted=cost-np.sum((residual.reshape(len(ix),-1)+np.einsum('tmd,td->tm',flat,step))**2,axis=1)
            agreement=np.divide(cost-newcost,predicted,out=np.zeros_like(cost),where=predicted>0)
            trustworthy=(~clipped)&(damping[ix]<=config['initial_damping'])&(agreement>.25)
            accept=(newcost<cost)&~stationary;good=ix[accept]
            local[good],root[good]=candidate[accept],candidate_root[accept]
            damping[good]=np.maximum(damping[good]/3.,1e-9);damping[ix[~accept]]=np.minimum(damping[ix[~accept]]*10.,1e12)
            small_cost=accept&trustworthy&((cost-newcost)<=config['relative_cost_tolerance']*np.maximum(cost,1e-20))
            small_step=accept&trustworthy&(np.max(np.abs(step),axis=1)<=config['step_tolerance'])
            status[ix[small_cost]]=2;status[ix[small_step]]=3;active[ix[small_cost|small_step]]=False
            after=np.where(accept,newcost,cost)
            trace.append(np.column_stack([np.full(len(ix),iteration+1),ix,np.zeros(len(ix)),before_damping,gmax,
                cost/2,newcost/2,after/2,(cost-after)/2,np.max(np.abs(step),axis=1),
                np.max(np.linalg.norm(rotations,axis=-1),axis=1),np.max(np.abs(step[:,-3:]),axis=1),
                agreement,clipped,accept,status[ix]]))
        pred,J=self.projected(local,root,p,True);residual=np.where(valid[...,None],pred-p,0.);J*=valid[...,None,None]
        gmax=np.max(np.abs(np.einsum('tmid,tmi->td',J,residual)),axis=1)
        repaired=(status==0)&(gmax<=config['gradient_tolerance'])
        if final_gradient_check:status[repaired]=1
        cost=np.sum(residual**2,axis=(1,2))/2
        trace.append(np.column_stack([iterations,np.arange(len(p)),np.ones(len(p)),damping,gmax,cost,cost,cost,
            np.zeros((len(p),7)),status]))
        return local,root,pred,status,iterations,{'trace':np.concatenate(trace),'final_gradient_inf':gmax,
            'final_check_reclassified':repaired if final_gradient_check else np.zeros(len(p),bool)}


def solve_translation_release(skeleton, marker_names, owners, sites, raw, prescreen, *,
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
    ik = ProjectedThoraxIK(skeleton, owners, sites)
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
    predictions=ik.projected(local,root,p)
    residual=np.linalg.norm(predictions-p,axis=-1)
    return {'rotations_rad':euler(skeleton,local),'local_rotations':local,
        'root_translation_m':root,'predictions_m':predictions,'marker_residual_m':residual,
        'solver_status':status,'solver_iterations':iterations,'final_gradient_inf':gradient,
        'final_check_reclassified':reclassified,'initial_history_source':history,
        'initial_analytic_source':seeds,'trace':np.concatenate(traces) if traces else np.empty((0,len(TRACE_FIELDS))),
        'trace_fields':TRACE_FIELDS,'frames':n,'original_reliable_points':int(np.isfinite(residual).sum()),
        'repaired_samples_used':0,'settings':settings,'history_max_age_s':history_max_age_s,
        'block_frames':block_frames,'prescreen':prescreen,'k2_0_allowed':False,
        'thorax_translation_world_m':ik.released_translation(local,root,p)[0],
        'translation_observed_primary_points':ik.released_translation(local,root,p)[1]}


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


def export_translation_probe(original_receipt,output,asset,write):
    """New diagnostic OSIM: only three Thorax translation coordinates are added."""
    cert.verify_asset(original_receipt['model']);output=Path(output)
    if output.exists():raise FileExistsError(output)
    tree=ET.parse(original_receipt['model']['path']);joint=tree.find('.//CustomJoint[@name="joint_Thorax"]')
    labels=[]
    for k,axis in enumerate('xyz',1):
        name='Thorax_t'+axis;labels.append(name)
        c=ET.SubElement(joint.find('coordinates'),'Coordinate',name=name)
        for tag,value in [('default_value','0'),('range','-100 100'),('clamped','false'),('locked','false')]:ET.SubElement(c,tag).text=value
        transform=joint.find('SpatialTransform/TransformAxis[@name="translation'+str(k)+'"]')
        transform.find('coordinates').text=name;transform.remove(transform.find('Constant'))
        ET.SubElement(ET.SubElement(transform,'LinearFunction',name='function'),'coefficients').text='1 0'
    tree.write(output,encoding='utf-8',xml_declaration=True)
    receipt=copy.deepcopy(original_receipt);receipt['model']=asset(output);receipt['diagnostic_candidate']=True
    receipt['extra_translation_coordinates']=labels;receipt['certifiable']=False;receipt['source_frozen_model']=original_receipt['model']
    receipt['actor_id']+=':translation_release_C'
    write(output.with_suffix('.actor.json'),receipt);compiler.audit_model(receipt)
    return receipt


class TranslationProbeNative(compiler.NativeOSIM):
    def evaluate(self,rotations_rad,root_translation_m,thorax_translation_parent_m):
        q=np.asarray(rotations_rad);root=np.asarray(root_translation_m);extra=np.asarray(thorax_translation_parent_m)
        assert q.shape==(len(root),len(self.names),3) and extra.shape==root.shape==(len(q),3)
        assert all(np.isfinite(v).all() for v in (q,root,extra))
        coords=[self.cs.get(n) for n in self.receipt['extra_translation_coordinates']]
        result=np.tile(np.eye(4),(len(q),len(self.names),1,1))
        for t in range(len(q)):
            for values,cs in zip(q[t],self.rotations):
                for c,v in zip(cs,values):c.setValue(self.state,float(v),False)
            for cs,values in [(self.translations,root[t]),(coords,extra[t])]:
                for c,v in zip(cs,values):c.setValue(self.state,float(v),False)
            self.model.realizePosition(self.state)
            for j,body in enumerate(self.bodies):
                frame=body.getTransformInGround(self.state)
                result[t,j,:3,:3]=[[frame.R().get(a,b) for b in range(3)] for a in range(3)]
                result[t,j,:3,3]=[frame.p().get(a) for a in range(3)]
        return result
