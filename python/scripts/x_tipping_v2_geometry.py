"""Analytic whole-body SE(3) injection; no IK and no internal coordinate edits."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import butter, sosfiltfilt
from x_tipping_injection import signed_distance, residuals

CASES=[('control','control',0.)]+[(f'rigid_{axis}_{d}',axis,float(d)) for axis in ('forward','lateral') for d in (10,20,30)]+[(f'compression_{v}','compression',v) for v in (1.5,2.)]
ROOT_NAMES=('pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz')

def segments(valid,breaks):
    valid=np.asarray(valid,bool);bounds=np.unique(np.r_[0,np.flatnonzero(breaks),len(valid)])
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        edges=np.flatnonzero(np.diff(np.r_[False,valid[lo:hi],False].astype(int)))
        for a,b in edges.reshape(-1,2):yield lo+a,lo+b

def smooth(x,t,valid,breaks,hz=4.):
    out=np.full_like(x,np.nan,dtype=float)
    for a,b in segments(valid,breaks):
        if b-a<3:out[a:b]=x[a:b];continue
        fs=1/np.median(np.diff(t[a:b]));sos=butter(4,hz,fs=fs,output='sos')
        out[a:b]=sosfiltfilt(sos,x[a:b],axis=0,padlen=min(15,b-a-1),padtype='odd')
    return out

def soles(fk,q,local):
    ids=[fk.index[n] for n in fk.free];R,P=fk.forward(q[:,ids])
    pol=np.stack([P['calcn_'+s][:,None]+np.einsum('nij,vj->nvi',R['calcn_'+s],local[s]) for s in ('l','r')],axis=1)
    return R,P,pol

def continuous_euler(matrices,reference,valid,breaks):
    """Intrinsic ZXY; choose legal equivalent and unwrap yaw to original clock."""
    out=reference.copy()
    for a,b in segments(valid,breaks):
        e=Rotation.from_matrix(matrices[a:b]).as_euler('ZXY')
        e[:,2]=np.unwrap(e[:,2]);e[:,2]+=2*np.pi*np.round((reference[a,2]-e[0,2])/(2*np.pi))
        # The alternate branch has |list| >= pi/2 and is illegal for this XML.
        out[a:b]=e
    return out

def inject(fk,q,t,valid,breaks,local,kind,degrees,alignment='none'):
    qnew=q.copy();R,P,pol=soles(fk,q,local);n=len(q)
    delta=np.broadcast_to(np.eye(3),(n,3,3)).copy();pivot=np.full((n,3),np.nan);shift=np.zeros(n)
    active=pol[:,:,:,1].min(2)<=.02
    if kind in ('forward','lateral'):
        for a,b in segments(valid,breaks):
            f=np.median(R['pelvis'][a:b,:,0],axis=0)*[1,0,1];f/=np.linalg.norm(f)
            direction=f if kind=='forward' else np.cross(f,[0.,1,0]);axis=np.cross([0.,1,0],direction)
            delta[a:b]=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()
            for i in range(a,b):
                points=pol[i,active[i]].reshape(-1,3) if active[i].any() else pol[i].reshape(-1,3)
                extent=points@direction;edge=points[extent>=extent.max()-1e-8]
                pivot[i]=edge.mean(0);pivot[i,1]=0.
        pivot=smooth(pivot,t,valid,breaks)
        newR=delta@R['pelvis'];newP=pivot+np.einsum('nij,nj->ni',delta,P['pelvis']-pivot)
        rotpol=pivot[:,None,None]+np.einsum('nij,nfvj->nfvi',delta,pol-pivot[:,None,None])
        correction=pol[:,:,:,1].min((1,2))-rotpol[:,:,:,1].min((1,2))
        if alignment=='exact_global_min':shift=correction
        elif alignment=='smooth_global_min':shift=smooth(correction,t,valid,breaks)
        elif alignment!='none':raise ValueError('unregistered_alignment')
        newP[:,1]+=shift
        ids=[fk.index[k] for k in ROOT_NAMES];qnew[:,ids[:3]]=continuous_euler(newR,q[:,ids[:3]],valid,breaks);qnew[:,ids[3:]]=newP
    ids=[fk.index[k] for k in ROOT_NAMES];internal=[i for i in range(q.shape[1]) if i not in ids]
    R1,P1,pol1=soles(fk,qnew,local);relative=R1['pelvis']@R['pelvis'].transpose(0,2,1)
    angle=np.rad2deg(Rotation.from_matrix(relative[valid]).magnitude())
    step=0.
    for a,b in segments(valid,breaks):
        if b-a>1:step=max(step,float(np.rad2deg(Rotation.from_matrix(relative[a+1:b]@relative[a:b-1].transpose(0,2,1)).magnitude()).max()))
    fi=[fk.index[k] for k in fk.free];excess=np.maximum(fk.lo-qnew[:,fi],qnew[:,fi]-fk.hi)
    expected=degrees if kind in ('forward','lateral') else 0.
    diag=dict(requested_deg=expected,actual_deg=float(np.median(angle)),actual_deg_min=float(angle.min()),actual_deg_max=float(angle.max()),target_reached=bool(np.max(abs(angle-expected))<.1),
        angle_error_deg=float(np.max(abs(angle-expected))),relative_rotation_jump_deg=step,internal_change_max=float(np.max(abs(qnew[:,internal]-q[:,internal]))),XML_excess=float(max(0.,np.nanmax(excess))),
        global_min_height_error_m=float(np.nanmax(abs(pol1[:,:,:,1].min((1,2))-pol[:,:,:,1].min((1,2))))),ground_shift_max_m=float(np.nanmax(abs(shift))),
        heel_or_edge_lift_max_m=float(np.nanmax(pol1[:,:,:,1]-pol[:,:,:,1])),contact_switch_frames=int(np.sum(np.any((pol1[:,:,:,1].min(2)<=.02)!=active,axis=1))),alignment=alignment)
    return qnew,diag,dict(pivot=pivot,delta=delta,shift=shift,polygons=pol1,clean_polygons=pol)
