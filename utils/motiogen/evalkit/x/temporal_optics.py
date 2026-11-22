"""Optical-only scales and rigid observations for reference trajectory IK."""
import numpy as np
from scipy.spatial.transform import Rotation


def robust_sigma(values):
    values=np.asarray(values,float)
    center=np.nanmedian(values,axis=0)
    return np.nanmedian(np.abs(values-center),axis=0)/.6744897501960817


def marker_noise(observations):
    values=np.asarray(observations,float)
    if values.ndim!=3 or values.shape[-1]!=3 or len(values)<5:raise ValueError('Static optical point sequence required')
    sigma=float(np.nanmedian(robust_sigma(np.diff(values,n=2,axis=0)))/np.sqrt(6))
    if not np.isfinite(sigma) or sigma<=0:raise ValueError('Static optical variation cannot be silently replaced by zero/noise floor')
    return sigma


def rigid_rotations(local,observed,relative_minimum=1e-6):
    local=np.asarray(local,float);observed=np.asarray(observed,float)
    if local.ndim!=2 or local.shape[1]!=3 or observed.shape[1:]!=local.shape:raise ValueError('Matching rigid-cluster points required')
    out=np.full((len(observed),3,3),np.nan);valid=np.zeros(len(observed),bool);rms=np.full(len(observed),np.nan)
    for t,points in enumerate(observed):
        mask=np.isfinite(points).all(axis=1)&np.isfinite(local).all(axis=1)
        if mask.sum()<3:continue
        a=local[mask];b=points[mask];ac=a-a.mean(0);bc=b-b.mean(0)
        sa=np.linalg.svd(ac,compute_uv=False);sb=np.linalg.svd(bc,compute_uv=False)
        if min(sa[1]/sa[0],sb[1]/sb[0])<=relative_minimum:continue
        u,_,vt=np.linalg.svd(ac.T@bc);v=vt.T
        if np.linalg.det(v@u.T)<0:v[:,-1]*=-1
        out[t]=v@u.T;valid[t]=True;rms[t]=np.sqrt(np.mean(np.sum((ac@out[t].T-bc)**2,axis=1)))
    return out,valid,rms


def angle_noise(local,static_rotations,static_valid,sigma_marker):
    centered=np.asarray(local)-np.mean(local,axis=0)
    information=sum(np.dot(p,p)*np.eye(3)-np.outer(p,p) for p in centered)
    weakest=float(np.linalg.eigvalsh(information)[0])
    if weakest<=0:raise ValueError('Unobservable static optical rotation')
    geometric=sigma_marker/np.sqrt(weakest)
    r=static_rotations;pair=static_valid[1:]&static_valid[:-1]
    increments=np.full((len(r)-1,3),np.nan)
    increments[pair]=Rotation.from_matrix(np.swapaxes(r[:-1][pair],-1,-2)@r[1:][pair]).as_rotvec()
    empirical=float(np.nanmedian(robust_sigma(np.diff(increments,axis=0)))/np.sqrt(6))
    if not np.isfinite(empirical):raise ValueError('Insufficient static optical rotation observations')
    return max(geometric,empirical),dict(geometry_noise_rad=geometric,empirical_noise_rad=empirical,weakest_axis_lever_squared_m2=weakest)


def local_residuals(local,observed,rotations,valid):
    """Rigid-motion-removed cluster deformation, retaining invalid points as NaN."""
    out=np.full_like(observed,np.nan,dtype=float)
    for t in np.flatnonzero(valid):
        mask=np.isfinite(observed[t]).all(axis=1)
        out[t,mask]=(observed[t,mask]-observed[t,mask].mean(0))@rotations[t]-(local[mask]-local[mask].mean(0))
    return out


def correlated_optical_scales(groups):
    """Separate optical-model discrepancy amplitude from incremental uncertainty.

    groups contain local points and dynamic/static cluster observations/rotations.
    These are optical approximation scales, not an independent sensor likelihood.
    No objective or force score enters their calculation.
    """
    dynamic=[];static=[];per_body=[]
    for local,observed,r,valid,sobserved,sr,svalid in groups:
        d=local_residuals(local,observed,r,valid);s=local_residuals(local,sobserved,sr,svalid)
        dynamic.append(d);static.append(s)
        information=sum(np.dot(p,p)*np.eye(3)-np.outer(p,p)for p in local-local.mean(0));weak=float(np.linalg.eigvalsh(information)[0])
        if weak<=0:raise ValueError('Unobservable cluster information')
        from scipy.spatial.transform import Rotation
        pair=svalid[1:]&svalid[:-1]
        angles=Rotation.from_matrix(np.swapaxes(sr[:-1][pair],-1,-2)@sr[1:][pair]).as_rotvec()
        static_angular=float(np.nanmedian(robust_sigma(angles)))
        sd=float(np.nanmedian(robust_sigma(np.diff(s,axis=0))))
        dd=float(np.nanmedian(robust_sigma(np.diff(d,axis=0)))) if np.sum(valid[1:]&valid[:-1])>=2 else None
        increment=max(static_angular,sd/np.sqrt(weak),dd/np.sqrt(weak) if dd is not None else 0.)
        if not np.isfinite(increment) or increment<=0:raise ValueError('No finite optical incremental uncertainty')
        per_body.append(dict(angle_increment_sigma_rad=increment,static_angular_increment_mad_rad=static_angular,
            static_local_point_increment_mad_m=sd,dynamic_local_point_increment_mad_m=dd,weakest_axis_lever_squared_m2=weak))
    ds=np.concatenate(dynamic,axis=1);ss=np.concatenate(static,axis=1)
    amplitude=float(np.sqrt(np.nanmean(ds**2)+np.nanmean(ss**2)))
    if not np.isfinite(amplitude) or amplitude<=0:raise ValueError('No finite optical/model discrepancy scale')
    return amplitude,np.array([row['angle_increment_sigma_rad']for row in per_body]),per_body
