"""Optical-only source masks and bounded, explicitly imputed Lie interpolation.

No OSIM residual, native inertial state, time registration or K output enters
quality decisions. Detector scales are frozen from calibration recordings.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation

MISSING=np.uint8(1)
COINCIDENT=np.uint8(2)
JUMP=np.uint8(4)


def coincident_mask(points):
    p=np.asarray(points,float);finite=np.isfinite(p).all(-1)
    order=np.lexsort((p[...,2],p[...,1],p[...,0]),axis=1)
    sorted_p=np.take_along_axis(p,order[...,None],axis=1)
    duplicate=np.all(sorted_p[:,1:]==sorted_p[:,:-1],axis=-1)&np.isfinite(sorted_p[:,1:]).all(-1)
    row,col=np.nonzero(duplicate);bad=np.zeros(finite.shape,bool)
    bad[row,order[row,col]]=True;bad[row,order[row,col+1]]=True
    return bad


def initial_reasons(points):
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[-1]!=3:raise ValueError('Named optical point triples required')
    result=np.where(np.isfinite(p).all(-1),0,MISSING).astype(np.uint8)
    result[coincident_mask(p)]|=COINCIDENT
    return result


def centre_innovation(points,times):
    p=np.asarray(points,float);t=np.asarray(times,float)
    if t.shape!=(len(p),) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Original strictly increasing clock required')
    fraction=(t[1:-1]-t[:-2])/(t[2:]-t[:-2])
    prediction=p[:-2]+fraction[:,None,None]*(p[2:]-p[:-2])
    error=np.full(p.shape[:2],np.nan);error[1:-1]=np.linalg.norm(p[1:-1]-prediction,axis=-1)
    return error


def calibrate_detector(recordings,names,groups,*,mad_multiplier=8.):
    if len(recordings)<2 or len({r['id'] for r in recordings})!=len(recordings):
        raise ValueError('Distinct registered optical calibration motions required')
    location=[];scale=[]
    for record in recordings:
        p=record['points'];reasons=initial_reasons(p);error=centre_innovation(p,record['times'])
        reliable=reasons==0;valid=reliable.copy();valid[1:-1]&=reliable[:-2]&reliable[2:];valid[[0,-1]]=False
        error[~valid]=np.nan
        centre=np.full(len(names),np.nan);spread=centre.copy()
        for j in range(len(names)):
            values=error[np.isfinite(error[:,j]),j]
            if len(values):centre[j]=np.median(values);spread[j]=np.median(abs(values-centre[j]))*1.4826
        location.append(centre);scale.append(spread)
    location=np.asarray(location);scale=np.asarray(scale);available=np.isfinite(location).sum(0)
    threshold=(np.nansum(location,axis=0)+mad_multiplier*np.nansum(scale,axis=0))/np.maximum(available,1)
    floor=64*np.finfo(float).eps*max(1.,max(np.nanmax(abs(r['points'])) for r in recordings))
    threshold=np.maximum(threshold,floor)
    peers={n:sorted(set(other for group in groups.values() if n in group for other in group if other!=n)) for n in names}
    return {'names':list(names),'innovation_threshold_m':[float(v) if available[i] else None for i,v in enumerate(threshold)],'peer_markers':peers,
        'calibration_records':[r['id'] for r in recordings],'weighting':'Equal calibration-action robust location and scale',
        'available_calibration_actions_per_marker':available.tolist(),
        'unidentified_markers':[n for i,n in enumerate(names) if not available[i]],
        'mad_multiplier':mad_multiplier,'scale_factor':1.4826,'arithmetic_floor_m':float(floor),
        'threshold_origin':'Source-only temporal innovation; engineering detector, not alignment tolerance or sensor accuracy',
        'uses_IMU':False,'uses_OSIM_residual':False}


def quality_mask(points,times,names,detector,*,maximum_endpoint_interval_s=.1):
    p=np.asarray(points,float);t=np.asarray(times,float)
    if list(names)!=detector['names']:raise ValueError('Frozen optical detector column identities differ')
    reasons=initial_reasons(p);base=reasons==0;error=centre_innovation(p,t)
    threshold=np.asarray([np.inf if v is None else v for v in detector['innovation_threshold_m']]);jump=np.zeros(base.shape,bool)
    # A candidate must return to reliable neighbours and disagree with its
    # own local time prediction while other markers on that segment remain
    # temporally consistent. A fast coherent rigid motion is not a bad frame.
    for marker,name in enumerate(names):
        peers=[names.index(n) for n in detector['peer_markers'][name]]
        if not peers:continue
        # True rigid rotation can accelerate one marker while peers on the
        # rotation axis remain stationary. Cartesian interpolation error alone
        # cannot distinguish this from a tracking spike. Pair distances supply
        # an additional independent necessary source inconsistency witness.
        distances=np.linalg.norm(p[:,marker,None]-p[:,peers],axis=-1)
        fraction=(t[1:-1]-t[:-2])/(t[2:]-t[:-2])
        pair_error=np.zeros_like(distances)
        pair_error[1:-1]=abs(distances[1:-1]-(distances[:-2]+fraction[:,None]*(distances[2:]-distances[:-2])))
        required_votes=min(2,len(peers))
        pair_votes=(pair_error>threshold[marker]+threshold[peers]).sum(-1)
        candidates=np.flatnonzero(base[:,marker]&(error[:,marker]>threshold[marker])&(pair_votes>=required_votes))
        candidate_times=t[np.minimum(candidates+1,len(p)-1)]
        for candidate_index,k in enumerate(candidates):
            if k==0 or k==len(p)-1:continue
            # Boundary impulses can delimit a short multi-frame excursion.
            stop=np.searchsorted(candidate_times,t[k-1]+maximum_endpoint_interval_s,side='right')
            last_candidates=candidates[candidate_index:stop]
            for last in last_candidates:
                left,right=k-1,last+1
                if right>=len(p) or t[right]-t[left]>maximum_endpoint_interval_s or not base[[left,right],marker].all():continue
                ids=np.arange(k,right);fraction=(t[ids]-t[left])/(t[right]-t[left])
                predicted=p[left,marker]+fraction[:,None]*(p[right,marker]-p[left,marker])
                deviation=np.linalg.norm(p[ids,marker]-predicted,axis=-1)
                if not (base[ids,marker].all() and np.all(deviation>threshold[marker])):continue
                peer_ok=[]
                for peer in peers:
                    reliable=base[ids,peer]&base[ids-1,peer]&base[ids+1,peer]&(error[ids,peer]<=threshold[peer])
                    endpoint_distance=np.linalg.norm(p[[left,right],marker]-p[[left,right],peer],axis=-1)
                    returned=(base[[left,right],peer].all() and
                              abs(endpoint_distance[1]-endpoint_distance[0])<=2*(threshold[marker]+threshold[peer]))
                    actual=np.linalg.norm(p[ids,marker]-p[ids,peer],axis=-1)
                    expected=np.linalg.norm(predicted-p[ids,peer],axis=-1)
                    distance_prediction=endpoint_distance[0]+fraction*(endpoint_distance[1]-endpoint_distance[0])
                    nonrigid_excursion=abs(actual-distance_prediction)>threshold[marker]+threshold[peer]
                    peer_ok.append(returned&reliable&nonrigid_excursion&(abs(actual-expected)>threshold[marker]+threshold[peer]))
                votes=np.asarray(peer_ok).sum(0)
                if np.all(votes>=required_votes):jump[ids,marker]=True
    reasons[jump]|=JUMP
    return reasons


def bounded_gaps(valid,times,maximum_endpoint_interval_s=.1):
    good=np.flatnonzero(valid);t=np.asarray(times,float)
    for left,right in zip(good[:-1],good[1:]):
        if right>left+1 and t[right]-t[left]<=maximum_endpoint_interval_s+8*np.finfo(float).eps*max(1.,abs(t[left]),abs(t[right])):
            yield int(left),int(right),(t[left+1:right]-t[left])/(t[right]-t[left])


def repair_positions(points,times,reasons,*,maximum_endpoint_interval_s=.1):
    p=np.asarray(points,float);out=p.copy();valid=np.asarray(reasons)==0;imputed=np.zeros(valid.shape,bool);spans=[]
    out[~valid]=np.nan
    for marker in range(p.shape[1]):
        for left,right,fraction in bounded_gaps(valid[:,marker],times,maximum_endpoint_interval_s):
            out[left+1:right,marker]=p[left,marker]+fraction[:,None]*(p[right,marker]-p[left,marker])
            imputed[left+1:right,marker]=True;spans.append({'marker_index':marker,'endpoints':[left,right],
                'duration_s':float(times[right]-times[left]),'method':'translation_group_interpolation'})
    return {'points':out,'observed':valid,'imputed':imputed,'unresolved':~valid&~imputed,'spans':spans}


def _skew(v):
    x,y,z=v;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def _left_jacobian(v):
    theta=float(np.linalg.norm(v));k=_skew(v)
    if theta<1e-5:
        a=.5-theta**2/24+theta**4/720;b=1/6-theta**2/120+theta**4/5040
    else:a=(1-np.cos(theta))/theta**2;b=(theta-np.sin(theta))/theta**3
    return np.eye(3)+a*k+b*k@k


def se3_interpolate(left,right,fraction):
    """T0 exp(s log(T0^-1 T1)), with principal SO(3) branch."""
    a,b=np.asarray(left,float),np.asarray(right,float)
    for value in (a,b):
        if (value.shape!=(4,4) or not np.isfinite(value).all() or
                np.max(abs(value[:3,:3].T@value[:3,:3]-np.eye(3)))>1e-10 or
                np.linalg.det(value[:3,:3])<0 or not np.array_equal(value[3],[0,0,0,1])):
            raise ValueError('Reliable proper endpoint transforms required')
    omega=Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).as_rotvec()
    if np.linalg.norm(omega)>=np.pi-1e-8:raise ValueError('Ambiguous half-turn gap is not repaired')
    translation=a[:3,:3].T@(b[:3,3]-a[:3,3]);velocity=np.linalg.solve(_left_jacobian(omega),translation)
    output=[]
    for s in np.asarray(fraction):
        if not 0<=s<=1:raise ValueError('No SE3 extrapolation')
        value=np.eye(4);value[:3,:3]=a[:3,:3]@Rotation.from_rotvec(s*omega).as_matrix()
        value[:3,3]=a[:3,3]+a[:3,:3]@(_left_jacobian(s*omega)@(s*velocity));output.append(value)
    return np.asarray(output)


def repair_frames(frames,times,reliable,*,maximum_endpoint_interval_s=.1):
    f=np.asarray(frames,float);valid=np.asarray(reliable,bool);out=f.copy();out[~valid]=np.nan
    imputed=np.zeros(len(f),bool);spans=[]
    for left,right,fraction in bounded_gaps(valid,times,maximum_endpoint_interval_s):
        try:value=se3_interpolate(f[left],f[right],fraction)
        except ValueError:continue
        out[left+1:right]=value;imputed[left+1:right]=True
        spans.append({'endpoints':[left,right],'duration_s':float(times[right]-times[left]),'method':'SE3_log_exp'})
    return {'frames':out,'observed':valid,'imputed':imputed,'unresolved':~valid&~imputed,'spans':spans}
