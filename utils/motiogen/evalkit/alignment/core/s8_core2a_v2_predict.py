"""Prefiltered-demand contact QP; small priors and a 20 ms temporal scale.

The solver never filters its feasible output. Input demand is filtered before
the nonlinear cone by the calling workflow, on an explicitly shared support.
"""
import numpy as np
from scipy.optimize import nnls
from .s8_core2a_predict import (FAMILIES, contact_cone, skew,
                              constraint_metrics, solve as legacy_solve)

WEIGHTS=(1e-4,1e-3,1e-2)
GRID=[('legacy',0.)]+[(f,w) for f in FAMILIES[1:] for w in WEIGHTS]
TAU0=.02


def temporal_factor(weight,dt):
    if dt is None or not np.isfinite(dt) or dt<=0:raise ValueError('positive_physical_dt_required')
    return np.sqrt(weight)*TAU0/dt


def solve(required,com,polygons,active,joint_moments,joint_points,foot_subtree,
          mass,height,family='physics',weight=0.,mu=.8,previous=None,dt=None):
    if family=='legacy':
        return legacy_solve(required,com,polygons,active,joint_moments,joint_points,
                            foot_subtree,mass,height,'legacy',0.,mu)
    if family not in (*FAMILIES,'physics'):raise ValueError('unknown_family')
    if family!='physics' and weight not in WEIGHTS:raise ValueError('unregistered_prior_weight')
    if family=='physics' and weight!=0:raise ValueError('physics_has_no_prior')
    bw=mass*9.80665;scale=np.r_[np.full(3,bw),np.full(3,bw*height)]
    C=contact_cone(polygons,active,height,mu,8)
    if not C.shape[1]:return np.zeros((2,6)),dict(kkt=0.,columns=0)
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
    O=np.vstack(objective);rhs=np.concatenate(rhs_parts)
    if len(O)>12:
        Q,R=np.linalg.qr(O,mode='reduced');A=R@C;rhs=Q.T@rhs
    else:A=O@C
    coeff,_=nnls(A,rhs,maxiter=max(1000,10*C.shape[1]))
    gradient=A.T@(A@coeff-rhs)
    kkt=float(max(np.max(abs(gradient[coeff>1e-10]),initial=0.),np.max(-gradient[coeff<=1e-10],initial=0.)))
    return (C@coeff).reshape(2,6)*scale,dict(kkt=kkt,columns=C.shape[1])


def key(family,weight):return family+'_'+format(weight,'g')


def predict_arrays(z,mass,height,configurations=GRID,mu=.8,polygons=None):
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
                    z['joint_points'][i],z['foot_subtree'],mass,height,family,weight,mu,previous[name],t[i]-t[last] if last>=0 else None)
                outputs[name][i]=result;previous[name]=result;kkt[name]=max(kkt[name],diag['kkt'])
            except Exception as exc:
                previous[name]=None;counts[name]+=1
                if len(failures[name])<20:failures[name].append(dict(frame=int(i),reason=type(exc).__name__+': '+str(exc)))
        last=i
    return outputs,dict(kkt_max=kkt,failure_counts=counts,failure_examples=failures,prediction_frames=int(valid.sum()),output_filter_passes=0)
