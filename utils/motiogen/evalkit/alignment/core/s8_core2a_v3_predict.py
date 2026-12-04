"""Interior offset-cone QP with the unchanged v2 total-output objectives.

The solver never filters its feasible output. Input demand is filtered before
the nonlinear cone by the calling workflow, on an explicitly shared support.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull
from .s8_core2a_predict import (FAMILIES, contact_cone, skew,
                              constraint_metrics)

WEIGHTS=(1e-4,1e-3,1e-2)
GRID=[('legacy',0.)]+[(f,w) for f in FAMILIES[1:] for w in WEIGHTS]
TAU0=.02


def temporal_factor(weight,dt):
    if dt is None or not np.isfinite(dt) or dt<=0:raise ValueError('positive_physical_dt_required')
    return np.sqrt(weight)*TAU0/dt


F_FLOOR=.005
FLOOR_GRID=(.001,.005,.01)


def offset_base(required,polygons,active,mass,f_floor=F_FLOOR):
    """Pure vertical interior lift at the specified arithmetic-mean point."""
    if not np.isfinite(f_floor) or f_floor<0:raise ValueError('nonnegative_finite_floor_required')
    base=np.zeros((2,6));count=int(np.count_nonzero(active))
    if count==0 or required[1]<=0:return base
    force=min(f_floor*mass*9.80665,max(0.,.25*required[1]/count))
    for foot in np.flatnonzero(active):
        point=np.mean(polygons[foot],axis=0)*[1,0,1]
        base[foot,1]=force;base[foot,3:]=np.cross(point,base[foot,:3])
    return base


def base_ray_coefficients(base,polygons,active,mass,mu,rays):
    """Nonnegative lift for the original legacy total-coefficient L2 penalty.

    Mean-value convex coordinates reproduce the requested arithmetic centroid
    on the hull; symmetric friction rays cancel shear and free moment. These
    coefficients only translate the existing coefficient penalty's RHS.
    """
    coefficients=[];bw=mass*9.80665
    for foot in np.flatnonzero(active):
        xy=polygons[foot][:,[0,2]];vertices=xy[ConvexHull(xy).vertices]
        if base[foot,1]==0:
            coefficients.extend(np.zeros(len(vertices)*rays));continue
        p=xy.mean(0);v=vertices-p;length=np.linalg.norm(v,axis=1);nxt=np.roll(v,-1,axis=0)
        cross=v[:,0]*nxt[:,1]-v[:,1]*nxt[:,0]
        half=cross/(length*np.roll(length,-1)+np.sum(v*nxt,axis=1))
        weights=(np.roll(half,1)+half)/length;weights/=weights.sum()
        if not np.isfinite(weights).all() or (weights<0).any():raise ValueError('invalid_interior_hull_coordinates')
        strength=base[foot,1]/bw*np.sqrt(1+mu*mu)/rays
        coefficients.extend(np.repeat(weights*strength,rays))
    return np.asarray(coefficients)


def solve(required,com,polygons,active,joint_moments,joint_points,foot_subtree,
          mass,height,family='physics',weight=0.,mu=.8,previous=None,dt=None,f_floor=F_FLOOR):
    if family not in (*FAMILIES,'physics'):raise ValueError('unknown_family')
    if family not in ('physics','legacy') and weight not in WEIGHTS:raise ValueError('unregistered_prior_weight')
    if family in ('physics','legacy') and weight!=0:raise ValueError('fixed_zero_weight_family')
    bw=mass*9.80665;scale=np.r_[np.full(3,bw),np.full(3,bw*height)]
    base=offset_base(required,polygons,active,mass,f_floor)
    if not np.any(active) or required[1]<=0:
        return np.zeros((2,6)),dict(kkt=0.,columns=0,zero_demand_safety=True)
    rays=4 if family=='legacy' else 8
    C=contact_cone(polygons,active,height,mu,rays)
    normalized_base=(base/scale).ravel()
    S=np.column_stack((np.eye(6),np.eye(6)));shift=np.eye(6)
    shift[3:,:3]=-skew(com)/height
    B=shift@S;target=shift@(required/scale)
    objective=[B];rhs_parts=[target]
    if family.startswith('minimum_contact_wrench'):
        P=np.eye(12)
        for foot in range(2):
            P[6*foot+3:6*foot+6,6*foot:6*foot+3]=-skew(np.mean(polygons[foot],axis=0)*[1,0,1])/height
        objective.append(np.sqrt(weight)*P);rhs_parts.append(np.zeros(12))
    elif family.startswith('minimum_joint_moment'):
        J=np.zeros((len(joint_points)*3,12))
        for k,p in enumerate(joint_points):
            for foot in range(2):
                if foot_subtree[k,foot]:J[3*k:3*k+3,6*foot:6*foot+6]=np.column_stack((-skew(p)/height,np.eye(3)))
        objective.append(np.sqrt(weight)*J)
        rhs_parts.append(np.sqrt(weight)*joint_moments.ravel()/(bw*height))
    if family.endswith('_temporal') and previous is not None:
        factor=temporal_factor(weight,dt)
        objective.append(factor*np.eye(12));rhs_parts.append(factor*(previous/scale).ravel())
    if family=='legacy':
        B[3:]*=10*height;target[3:]*=10*height
        cbase=base_ray_coefficients(base,polygons,active,mass,mu,rays)
        A=np.vstack((B@C,np.sqrt(1e-4)*np.eye(C.shape[1])))
        rhs=np.r_[target-B@normalized_base,-np.sqrt(1e-4)*cbase]
    else:
        O=np.vstack(objective);rhs=np.concatenate(rhs_parts)-O@normalized_base
        if len(O)>12:
            Q,R=np.linalg.qr(O,mode='reduced');A=R@C;rhs=Q.T@rhs
        else:A=O@C
    coeff,_=nnls(A,rhs,maxiter=max(1000,10*C.shape[1]))
    gradient=A.T@(A@coeff-rhs)
    kkt=float(max(np.max(abs(gradient[coeff>1e-10]),initial=0.),np.max(-gradient[coeff<=1e-10],initial=0.)))
    return base+(C@coeff).reshape(2,6)*scale,dict(kkt=kkt,columns=C.shape[1])


def key(family,weight):return family+'_'+format(weight,'g')


def predict_arrays(z,mass,height,configurations=GRID,mu=.8,polygons=None,f_floor=F_FLOOR):
    """Inputs must already be demand-matched; never accept measured forces."""
    allowed={'time','required','COM','joint_moments','joint_points','foot_subtree','polygons',
             'optical_contact','optical_valid','evaluation_support'}
    if set(z)-allowed:raise ValueError('prediction_input_contains_nonwhitelisted_field')
    t=z['time'];poly=z['polygons'] if polygons is None else polygons
    valid=z['evaluation_support']&z['optical_valid']&np.isfinite(z['required']).all(1)&np.isfinite(z['joint_moments']).all((1,2))
    outputs={key(f,w):np.full((len(t),2,6),np.nan) for f,w in configurations}
    failures={k:[] for k in outputs};counts={k:0 for k in outputs};kkt={k:0. for k in outputs}
    previous={k:None for k in outputs};last=-2
    for i in np.flatnonzero(valid):
        active=z['optical_contact'][i]
        if i!=last+1 or not np.array_equal(active,z['optical_contact'][last]):previous={k:None for k in outputs}
        for family,weight in configurations:
            name=key(family,weight)
            try:
                result,diag=solve(z['required'][i],z['COM'][i],poly[i],active,z['joint_moments'][i],
                    z['joint_points'][i],z['foot_subtree'],mass,height,family,weight,mu,previous[name],t[i]-t[last] if last>=0 else None,f_floor)
                outputs[name][i]=result;previous[name]=result;kkt[name]=max(kkt[name],diag['kkt'])
            except Exception as exc:
                previous[name]=None;counts[name]+=1
                if len(failures[name])<20:failures[name].append(dict(frame=int(i),reason=type(exc).__name__+': '+str(exc)))
        last=i
    return outputs,dict(kkt_max=kkt,failure_counts=counts,failure_examples=failures,prediction_frames=int(valid.sum()),output_filter_passes=0,f_floor=f_floor,zero_demand_safety_frames=int(np.sum(valid&(z['required'][:,1]<=0))),no_active_frames=int(np.sum(valid&~z['optical_contact'].any(1))))
