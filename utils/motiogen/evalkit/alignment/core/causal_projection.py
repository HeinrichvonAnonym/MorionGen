"""One-candidate, current-frame-only bounded causal pose solver.

Independent motions may share a numerical batch. No row uses another row's
observation or history. The API never receives a whole motion or future frame.
The temporal loss is a diagonal addition to the unchanged data normal system.
"""
import numpy as np
from ._io import read


class CausalProjector:
    def __init__(self,projector,config_ref,group):
        self.p=projector;self.config_ref=config_ref;self.config=read(config_ref)
        cfg=self.config
        if cfg['schema']!='causal-two-development-final-review-v1' or group not in cfg['groups']:
            raise PermissionError('unregistered_causal_group')
        if cfg['single_candidate']['candidates']!=1 or cfg['single_candidate']['maximum_iterations']!=120:
            raise ValueError('Exactly one candidate and 120 iterations required')
        if self.p.freeze['variant']!=cfg['groups'][group]['variant']:raise ValueError('Wrong frozen model for group')
        self.group=group;self.history={};self.fk=self.p.fk
        self.scale=np.array([cfg['temporal']['translation_scale'] if n in ('pelvis_tx','pelvis_ty','pelvis_tz')
            else cfg['temporal']['rotation_scale_m_per_rad'] for n in self.fk.free])
        self.neutral=np.zeros(len(self.fk.free))
        if cfg['groups'][group]['neutral_prior']:
            for name in cfg['neutral']['coordinates']:self.neutral[self.fk.fi[name]]=cfg['neutral']['weight_m2_per_rad2']

    @staticmethod
    def subset(record,indices):
        return {key:record[key][indices] for key in ('time','frames','position_valid','rotation_valid')}

    def step(self,sequence_ids,current):
        """Exactly one newly arrived frame for each distinct sequence ID."""
        ids=tuple(sequence_ids);n=len(ids);fk=self.fk;cfg=self.config['single_candidate'];d=len(fk.free)
        if not n or len(set(ids))!=n or any(len(current[k])!=n for k in ('time','frames','position_valid','rotation_valid')):
            raise ValueError('One current frame per distinct sequence required')
        if not np.isfinite(current['time']).all():raise ValueError('Nonfinite native clock')
        x=np.empty((n,d));previous=np.empty_like(x);weights=np.zeros((n,d));warm=np.zeros(n,bool);dt=np.full(n,np.nan);parent=np.full(n,np.nan)
        for i,key in enumerate(ids):
            old=self.history.get(key)
            if old is None:continue
            dt[i]=float(current['time'][i])-old['time'];parent[i]=old['time']
            if dt[i]<=0:raise PermissionError('Noncausal or repeated frame')
            if old['status']==1 and dt[i]<=cfg['history_max_age_s']:
                warm[i]=True;x[i]=old['x'];previous[i]=old['x']
                weights[i]=(self.config['temporal']['time_scale_s']/dt[i])**2*self.scale**2
        cold=np.flatnonzero(~warm)
        if len(cold):x[cold]=self.p.initialize(self.subset(current,cold));previous[cold]=x[cold]
        damping=np.full(n,cfg['initial_damping']);iterations=np.zeros(n,int);active=np.ones(n,bool)
        def penalties(values,indices):
            return np.sum(weights[indices]*(values-previous[indices])**2+self.neutral*values**2,axis=1)
        for _ in range(cfg['maximum_iterations']):
            idx=np.flatnonzero(active)
            if not len(idx):break
            r=self.subset(current,idx);e,J=self.p.residual(x[idx],r,True)
            g=np.einsum('nki,nk->ni',J,e)+weights[idx]*(x[idx]-previous[idx])+self.neutral*x[idx]
            pg=np.max(abs(x[idx]-np.clip(x[idx]-g,fk.lo,fk.hi)),axis=1)
            done=pg<=cfg['projected_gradient_tolerance'];active[idx[done]]=False
            use=~done
            if not use.any():continue
            idx=idx[use];e=e[use];J=J[use];g=g[use];r=self.subset(current,idx)
            H=np.einsum('nki,nkj->nij',J,J)+np.eye(d)*(damping[idx,None,None]+weights[idx,None,:]+self.neutral[None,None,:])
            bound=((x[idx]<=fk.lo+1e-12)&(g>0))|((x[idx]>=fk.hi-1e-12)&(g<0));free=~bound
            H=H*free[:,:,None]*free[:,None,:]+np.eye(d)*bound[:,None,:]
            delta=np.linalg.solve(H,(-g*free)[...,None])[...,0];trial=np.clip(x[idx]+delta,fk.lo,fk.hi)
            trial_e=self.p.residual(trial,r)
            accept=np.sum(trial_e**2,1)+penalties(trial,idx)<np.sum(e**2,1)+penalties(x[idx],idx)
            x[idx[accept]]=trial[accept];iterations[idx]+=1
            damping[idx[accept]]=np.maximum(damping[idx[accept]]/3,1e-10)
            damping[idx[~accept]]=np.minimum(damping[idx[~accept]]*10,1e8)
        e,J=self.p.residual(x,current,True);data_g=np.einsum('nki,nk->ni',J,e)
        g=data_g+weights*(x-previous)+self.neutral*x;pg=np.max(abs(x-np.clip(x-g,fk.lo,fk.hi)),axis=1)
        observed=current['position_valid'].any(1)|current['rotation_valid'].any(1)
        status=np.where(~observed,-1,np.where(pg<=cfg['projected_gradient_tolerance'],1,0))
        rotations,positions=self.p.canonical(x,current['frames'][:,2,:3,:3]);T=np.broadcast_to(np.eye(4),(n,15,4,4)).copy()
        T[...,:3,:3]=rotations;T[...,:3,3]=positions
        for i,key in enumerate(ids):self.history[key]=dict(time=float(current['time'][i]),x=x[i].copy(),status=int(status[i]))
        return dict(q=fk.full_coordinates(x),target_transforms=T,solver_status=status,solver_iterations=iterations,
            projected_gradient=pg,data_projected_gradient=np.max(abs(x-np.clip(x-data_g,fk.lo,fk.hi)),axis=1),
            objective=np.sum(e**2,1)+penalties(x,np.arange(n)),data_objective=np.sum(e**2,1),
            temporal_objective=np.sum(weights*(x-previous)**2,1),neutral_objective=np.sum(self.neutral*x*x,1),
            warm_start=warm,previous_time=parent,history_dt=dt,initializations=np.ones(n,int))
