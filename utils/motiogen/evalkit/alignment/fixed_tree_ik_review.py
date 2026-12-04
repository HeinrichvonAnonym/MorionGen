"""Versioned solver repair and diagnostics; the frozen v3 implementation stays intact."""
import numpy as np
from scipy.spatial.transform import Rotation
from .fixed_tree_ik import FixedTreeIK, local_rotations

TRACE_FIELDS = ('iteration','frame','phase','damping','gradient_inf','objective_before',
    'objective_trial','objective_after','objective_decrease','step_max','rotation_step_max',
    'translation_step_max','agreement','clipped','accepted','status')


class ReviewedFixedTreeIK(FixedTreeIK):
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
            pred,J=self.evaluate(local[ix],root[ix],True)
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
            candidate_root=root[ix]+step[:,-3:];trial=self.evaluate(candidate,candidate_root)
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
        pred,J=self.evaluate(local,root,True);residual=np.where(valid[...,None],pred-p,0.);J*=valid[...,None,None]
        gmax=np.max(np.abs(np.einsum('tmid,tmi->td',J,residual)),axis=1)
        repaired=(status==0)&(gmax<=config['gradient_tolerance'])
        if final_gradient_check:status[repaired]=1
        cost=np.sum(residual**2,axis=(1,2))/2
        trace.append(np.column_stack([iterations,np.arange(len(p)),np.ones(len(p)),damping,gmax,cost,cost,cost,
            np.zeros((len(p),7)),status]))
        return local,root,pred,status,iterations,{'trace':np.concatenate(trace),'final_gradient_inf':gmax,
            'final_check_reclassified':repaired if final_gradient_check else np.zeros(len(p),bool)}


def causal_analytic_initial(ik, frames, points, times, max_age_s):
    """Current/past analytic rotations only, bounded in time; fixed rest fallback.

    No future observation is borrowed. Translation is initialized from current
    observed points and the fixed tree, so missing ASIS cannot borrow a future root.
    This is an initial guess, never point imputation or an extra model parameter.
    """
    if max_age_s<0 or np.any(np.diff(times)<=0):raise ValueError('Invalid causal clock or age')
    n,joints=frames.shape[:2];world=np.empty_like(frames);source=np.full((n,joints),-1,int)
    current=np.isfinite(frames).all((2,3));indices=np.arange(n)
    for j,parent in enumerate(ik.skeleton.parents):
        last=np.maximum.accumulate(np.where(current[:,j],indices,-1))
        usable=(last>=0)&(times-times[np.maximum(last,0)]<=max_age_s)
        world[:,j]=np.eye(3) if parent<0 else world[:,parent]
        world[usable,j]=frames[last[usable],j];source[usable,j]=last[usable]
    local=local_rotations(ik.skeleton,world);root=np.zeros((n,3));pred=ik.evaluate(local,root)
    good=np.isfinite(points).all(-1);count=good.sum(1)
    if not np.all(count):raise ValueError('No current observation for root initialization')
    root=np.where(good[...,None],points-pred,0).sum(1)/count[:,None]
    return local,root,source


def solve_review(ik, points, initial, root, times, settings, *, final_gradient_check,
                 causal_history, history_max_age_s, block_frames, baseline_failures,
                 log_error_m, always_log_frames=(), progress=None):
    """One fixed policy per arm, no candidate ranking or residual-based fallback.

    Causal blocks start only from a numerically converged state in a completed
    earlier block, within the registered age. Initialization never reads a
    later frame's solution. Blocks do not alter the per-frame objective.
    """
    n=len(points);local=np.empty_like(initial);translation=np.empty_like(root)
    predictions=np.empty_like(points);status=np.empty(n,np.int8);iterations=np.empty(n,int)
    gradient=np.empty(n);reclassified=np.zeros(n,bool);history_source=np.full(n,-1,int);last=-1;traces=[]
    forced=np.zeros(n,bool);forced[list(always_log_frames)]=True;forced|=baseline_failures
    block=block_frames if causal_history else settings['chunk_frames']
    for start in range(0,n,block):
        stop=min(n,start+block);ids=np.arange(start,stop);q=initial[ids].copy();r=root[ids].copy()
        if causal_history and last>=0:
            usable=times[ids]-times[last]<=history_max_age_s
            q[usable]=local[last]
            if usable.any():
                pred=ik.evaluate(q[usable],np.zeros((int(usable.sum()),3)))
                observed=points[ids[usable]];good=np.isfinite(observed).all(-1)
                r[usable]=np.where(good[...,None],observed-pred,0).sum(1)/good.sum(1)[:,None]
                history_source[ids[usable]]=last
        value=ik.solve_diagnosed_batch(points[ids],q,r,settings,final_gradient_check=final_gradient_check)
        local[ids],translation[ids],predictions[ids],status[ids],iterations[ids]=value[:5]
        diagnostic=value[5];gradient[ids]=diagnostic['final_gradient_inf'];reclassified[ids]=diagnostic['final_check_reclassified']
        error=np.linalg.norm(predictions[ids]-points[ids],axis=-1)
        log=(status[ids]<=0)|(np.nanmax(error,axis=1)>=log_error_m)|forced[ids]
        trace=diagnostic['trace'];trace=trace[log[trace[:,1].astype(int)]].copy();trace[:,1]+=start;traces.append(trace)
        good=np.flatnonzero(status[ids]>0)
        if len(good):last=int(ids[good[-1]])
        if progress:progress(stop)
    return local,translation,predictions,status,iterations,{'trace':np.concatenate(traces),
        'final_gradient_inf':gradient,'final_check_reclassified':reclassified,'history_source':history_source}
