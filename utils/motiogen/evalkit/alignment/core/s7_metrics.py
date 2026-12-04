"""Offline S7 paired error and numerical mechanics ledgers; never fit inputs."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from ._io import asset
from .handoff_contract import CANONICAL_BODIES
from .actor_projection import PARENTS,IDS
from .actor_projection_v2 import bend
from .certification import distribution
from .continuity_projection_v3_1 import segmented_derivatives
from .target_kinematics import NativeTarget


def interpolate_trajectory(ledger,times):
    """Offline C1 shape-preserving q interpolation, strictly within source segments.

    PCHIP passes native samples unchanged and cannot overshoot their component
    ranges. Fewer than three observed samples use linear interpolation. Angular
    charts are never unwrapped or extended; their actual jumps remain auditable.
    """
    t=ledger['time'];u=np.asarray(times);hi=np.clip(np.searchsorted(t,u),0,len(t)-1)
    exact=np.isclose(t[hi],u,atol=1e-10,rtol=0);lo=np.where(exact,hi,np.maximum(0,hi-1));span=t[hi]-t[lo]
    a=np.divide(u-t[lo],span,out=np.zeros_like(u),where=span>0)
    same=(ledger['source_segment_id'][lo]==ledger['source_segment_id'][hi])
    valid=(u>=t[0]-1e-10)&(u<=t[-1]+1e-10)&same&ledger['observed'][lo]&ledger['observed'][hi]
    q=ledger['q'][lo]+a[:,None]*(ledger['q'][hi]-ledger['q'][lo])
    start=np.r_[True,np.diff(ledger['source_segment_id'])!=0]
    start[1:] |= ~ledger['observed'][:-1]|~ledger['observed'][1:]
    begins=np.flatnonzero(start)
    for first,last in zip(begins,np.r_[begins[1:],len(t)]):
        if last-first<3 or not ledger['observed'][first:last].all():continue
        selected=valid&(lo>=first)&(hi<last)
        if selected.any():q[selected]=PchipInterpolator(t[first:last],ledger['q'][first:last],axis=0,extrapolate=False)(u[selected])
    q[exact&valid]=ledger['q'][hi[exact&valid]]
    q[~valid]=ledger['q'][lo[~valid]]  # explicitly unscored numerical placeholders
    labels=ledger['source_segment_id'][lo]
    status=np.where(valid,np.where(exact,ledger['solver_status'][hi],2),-1)
    return dict(time=u,q=q,observed=valid,source_segment_id=labels,
        source_break=np.r_[False,np.diff(labels)!=0],solver_status=status,
        endpoint_solver_status=np.stack([ledger['solver_status'][lo],ledger['solver_status'][hi]],axis=1),
        interpolated=valid&~exact,coordinate_names=ledger['coordinate_names'])


def canonical_native(projector,q,head_rotation):
    native=projector.native.evaluate(q,list(projector.native.bodies));bodies=list(projector.native.bodies)
    T=np.tile(np.eye(4),(len(q),15,1,1))
    for j,name in enumerate(CANONICAL_BODIES):
        if name=='Head':continue
        s=projector.mapping['segments'][name];T[:,j]=native[:,bodies.index(s['body'])]@np.array(s['local_frame'])
    T[:,2,:3,:3]=head_rotation
    T[:,2,:3,3]=T[:,1,:3,3]+T[:,1,:3,:3]@projector.neck+head_rotation@projector.head
    return T,native


def native_readback(projector,ledger,dest):
    """All supplied states, native export/readback and independent public FK."""
    p=projector;fk=p.fk;q=ledger['q'];x=q[:,[fk.index[n] for n in fk.free]]
    if not np.isfinite(q).all() or not np.array_equal(fk.full_coordinates(x),q):raise ValueError('Invalid coupled full coordinates')
    if np.any(x<fk.lo-1e-12) or np.any(x>fk.hi+1e-12):raise ValueError('Domain violation')
    T,native=canonical_native(p,q,ledger['target_transforms'][:,2,:3,:3])
    dp=float(abs(T[...,:3,3]-ledger['target_transforms'][...,:3,3]).max());dr=float(abs(T[...,:3,:3]-ledger['target_transforms'][...,:3,:3]).max())
    if not hasattr(p,'s7_copy'):
        path=Path(dest)/'native_roundtrip.osim';p.native.model.printToXML(str(path));p.s7_copy=NativeTarget(asset(path),fk.names)
    copy=p.s7_copy.evaluate(q,list(p.native.bodies));ep=float(abs(copy[...,:3,3]-native[...,:3,3]).max());er=float(abs(copy[...,:3,:3]-native[...,:3,:3]).max())
    if max(dp,dr,ep,er)>1e-10:raise ValueError('Native FK precision gate failed')
    locks={n:float(abs(q[:,fk.index[n]]-s['default_value']).max()) for n,s in p.domain['coordinates'].items() if s['locked']}
    if any(locks.values()):raise ValueError('Locked coordinate moved')
    return dict(frames=len(q),canonical_position_max_m=dp,canonical_matrix_max=dr,native_export_position_max_m=ep,
        native_export_matrix_max=er,locked_coordinate_movement=locks,domain_satisfied_fraction=1.)


def error_arrays(target,reference,rotation_input_valid,output_valid,proxy):
    A=reference['frames'];pv=reference['position_valid']&output_valid[:,None]
    position=np.linalg.norm(target[...,:3,3]-A[...,:3,3],axis=-1)*1000;position[~pv]=np.nan
    relative=np.full(position.shape,np.nan)
    for i,parent in enumerate(PARENTS):
        j=IDS[parent];ok=reference['rotation_valid'][:,i]&reference['rotation_valid'][:,j]&rotation_input_valid[:,i]&rotation_input_valid[:,j]&output_valid
        if ok.any():
            a=A[ok,j,:3,:3].transpose(0,2,1)@A[ok,i,:3,:3] if i else A[ok,i,:3,:3]
            b=target[ok,j,:3,:3].transpose(0,2,1)@target[ok,i,:3,:3] if i else target[ok,i,:3,:3]
            relative[ok,i]=np.degrees(Rotation.from_matrix(a.transpose(0,2,1)@b).magnitude())
    result=dict(position_mm=position,relative_rotation_deg=relative)
    for name,ids in [('knee_l',(9,11,13)),('knee_r',(10,12,14)),('elbow_l',(3,5,7)),('elbow_r',(4,6,8))]:
        valid=reference['position_valid'][:,ids].all(1)&output_valid
        delta=bend(*(target[:,i,:3,3] for i in ids))-bend(*(A[:,i,:3,3] for i in ids));delta[~valid]=np.nan
        result[name+'_geometric_error_deg']=delta
    for side,body in [('l','LFoot'),('r','RFoot')]:
        j=IDS[body];offset=np.array(proxy['points'][body]['local_canonical_m'])
        difference=target[:,j,:3,3]+target[:,j,:3,:3]@offset-A[:,j,:3,3]-A[:,j,:3,:3]@offset
        valid=reference['position_valid'][:,j]&reference['rotation_valid'][:,j]&output_valid
        difference[~valid]=np.nan
        result['sole_'+side+'_height_signed_mm']=difference[:,1]*1000
        result['sole_'+side+'_horizontal_mm']=np.linalg.norm(difference[:,[0,2]],axis=1)*1000
    return result


def summarize(errors,mask):
    p=errors['position_mm'][mask];r=errors['relative_rotation_deg'][mask]
    return dict(frames=int(np.sum(mask)),position_mm=distribution(p),relative_rotation_deg=distribution(r),
        segments={name:dict(position_mm=distribution(p[:,i]),relative_rotation_deg=distribution(r[:,i])) for i,name in enumerate(CANONICAL_BODIES)},
        geometry={key:distribution(abs(v[mask])) for key,v in errors.items() if key not in ('position_mm','relative_rotation_deg')})


def dynamics(probe,ledger,dest):
    q=ledger['q'];t=ledger['time'];names=list(ledger['coordinate_names']);lin=np.array([n in ('pelvis_tx','pelvis_ty','pelvis_tz') for n in names])
    qd,qdd,labels=segmented_derivatives(q,t,ledger['source_break'][1:],ledger['observed']);defined=np.isfinite(qdd).all(1)
    fixed=np.linspace(0,len(q)-1,min(21,len(q)),dtype=int);good=np.flatnonzero(defined)
    norm=np.linalg.norm(qdd[good]*np.where(lin,1.,.1),axis=1);large=good[np.argsort(-norm,kind='stable')[:10]]
    requested=np.unique(np.r_[fixed,large]);indices=requested[defined[requested]]
    forces=np.array([probe.inverse_dynamics(q[i],qd[i],qdd[i]) for i in indices]).reshape(-1,len(names))
    if not np.isfinite(forces).all():raise ValueError('Nonfinite native residual ID')
    path=Path(dest);np.savez_compressed(path,time=t,qd=qd,qdd=qdd,defined=defined,indices=indices,forces=forces,segment=labels)
    steps=abs(np.degrees(np.diff(q[:,~lin],axis=0)));pairs=ledger['observed'][:-1]&ledger['observed'][1:]&~ledger['source_break'][1:]
    return dict(arrays=asset(path),frames=len(q),defined_frames=int(defined.sum()),undefined_frames=int((~defined).sum()),ID_samples=len(indices),
        root_force_peak_N=float(abs(forces[:,lin]).max()) if len(indices) else None,rotation_force_peak_Nm=float(abs(forces[:,~lin]).max()) if len(indices) else None,
        alarm_10kN=bool(np.any(abs(forces[:,lin])>=10000)) if len(indices) else None,finite=True,
        continuous_pairs=int(pairs.sum()),over_5deg_pairs=int(np.any(steps[pairs]>5,axis=1).sum()),max_jump_deg=float(steps[pairs].max()) if pairs.any() else None,
        segments_only=True,force_eligible=False)
