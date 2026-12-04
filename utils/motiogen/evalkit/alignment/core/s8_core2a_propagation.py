"""Frozen native-clock FK dynamics and label-blind rigid vertical defects."""
import numpy as np
from .s8_core2a_math import differentiate,interpolate_segments


def legal_derivatives(q,t,valid,breaks):
    d=np.full_like(q,np.nan);dd=d.copy();edge=np.zeros(len(t),bool)
    bounds=np.unique(np.r_[0,np.flatnonzero(breaks),len(t)])
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        d[lo:hi],dd[lo:hi],edge[lo:hi]=differentiate(q[lo:hi],t[lo:hi],valid[lo:hi])
    return d,dd,edge


def shoe_geometry(origin,rotation,local):
    # Native foot-body order: calcn_l, toes_l, calcn_r, toes_r.
    polygons=np.stack([np.einsum('nij,kj->nki',rotation[:,k],local[s])+origin[:,k,None]
                       for k,s in ((0,'l'),(2,'r'))],1)
    clearance=polygons[:,:,:,1].min(2)
    return polygons,clearance<=.02,clearance


def translate_inputs(inputs,delta_y):
    """Rigid-translation covariance, without changing velocities/accelerations.

    This transformation is identical for control and every signed amplitude;
    the estimator sees only transformed physical inputs, never a defect label.
    """
    shift=np.array([0.,delta_y,0.]);r=dict(inputs)
    r['required']=inputs['required'].copy()
    r['required'][:,3:]+=np.cross(shift,inputs['required'][:,:3])
    for k in ('COM','joint_points','polygons'):r[k]=inputs[k]+shift
    r['optical_contact']=r['polygons'][:,:,:,1].min(2)<=.02
    return r


def native_trajectory(engine,q,t,valid,breaks):
    d,dd,edge=legal_derivatives(q,t,valid,breaks);n=len(t);j=len(engine.joints)
    arrays=dict(time=t,required=np.full((n,6),np.nan),joint_moments=np.full((n,j,3),np.nan),
        joint_points=np.full((n,j,3),np.nan),COM=np.full((n,3),np.nan),generalized=np.full_like(q,np.nan),
        foot_origin=np.full((n,4,3),np.nan),foot_rotation=np.full((n,4,3,3),np.nan),
        foot_subtree=engine.foot_subtree,derivative_edges=edge,source_break=breaks)
    fi=[engine.bi[k] for k in ('calcn_l','toes_l','calcn_r','toes_r')];fail=[]
    for i in np.flatnonzero(valid&np.isfinite(dd).all(1)):
        try:
            r=engine.demand(q[i],d[i],dd[i],t[i])
            for key in ('required','joint_moments','joint_points','COM','generalized'):arrays[key][i]=r[key]
            arrays['foot_origin'][i]=r['origin'][fi];arrays['foot_rotation'][i]=r['rotation'][fi]
        except Exception as exc:fail.append(dict(frame=int(i),error=type(exc).__name__+': '+str(exc)))
    return arrays,fail


def resample(t,values,valid,breaks,target):
    out=np.full((len(target),)+values.shape[1:],np.nan)
    bounds=np.unique(np.r_[0,np.flatnonzero(breaks),len(t)])
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        part=interpolate_segments(t[lo:hi],values[lo:hi],valid[lo:hi],target)
        good=np.isfinite(part).reshape(len(part),-1).all(1);out[good]=part[good]
    return out
