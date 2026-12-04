"""Source-only optical evidence and plate assignment. Never reads R_K/ID."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import ConvexHull, QhullError
from .c3d_points import IntelFloatPoints
from .s8_core1_c3d import BASIS
from .core.s8_core1_math import runs, describe

FOOT = ['foot_heel','foot_lat','foot_m5','foot_m2','foot_toe','foot_m1','foot_med','foot_navi']


def rolling_rms(points, width=250):
    finite=np.isfinite(points).all(-1)
    values=np.where(finite[...,None],points,0.)
    count=uniform_filter1d(finite.astype(float),width,axis=0,mode='constant')
    avg=uniform_filter1d(values,width,axis=0,mode='constant')
    sq=uniform_filter1d(np.sum(values*values,axis=-1),width,axis=0,mode='constant')
    with np.errstate(invalid='ignore',divide='ignore'):
        var=sq/count-np.sum((avg/count[...,None])**2,axis=-1)
    rms=np.sqrt(np.maximum(var,0.));rms[count<.999]=np.nan
    return rms


def foot_points(points,names,side):
    wanted=[side+'_'+s for s in FOOT]
    if any(n not in names for n in wanted):return np.full((len(points),8,3),np.nan)
    return points[:,[names.index(n) for n in wanted]]


def template_from_optics(path):
    """Logical inputs are original point observations; analog values are unused."""
    from pathlib import Path
    raw=IntelFloatPoints(Path(path).read_bytes());points=raw.points@BASIS.T;points[~raw.valid]=np.nan
    names=[n.removeprefix('QTMMod_') for n in raw.names];feet={}
    for side in ('l','r'):
        p=foot_points(points,names,side);rms=rolling_rms(p)
        good=np.isfinite(rms).all(1)&(np.nan_to_num(rms,nan=np.inf).max(1)<=.01)
        intervals=[(a,b) for a,b in runs(good) if b-a>=250]
        if not intervals:raise ValueError('no_complete_stable_optical_foot_template_'+side)
        a,b=intervals[0];a=max(0,a-125);b=a+250;mean=p[a:b].mean(0);origin=mean.mean(0)
        x=mean[4]-mean[0];x[1]=0.;x/=np.linalg.norm(x);y=np.array([0.,1.,0.]);z=np.cross(x,y);R=np.column_stack((x,y,z))
        sites=(mean-origin)@R
        floor=mean.copy();floor[:,1]=0.
        vertices=np.concatenate((sites,(floor-origin)@R))
        noise=float(np.sqrt(np.mean(np.sum((p[a:b]-mean)**2,axis=-1))))
        feet[side]=dict(sites_m=sites.tolist(),vertices_m=vertices.tolist(),static_noise_m=noise,
            source_frames=[int(a),int(b)],source_time_s=[float(raw.times[a]),float(raw.times[b-1])],
            marker_height_range_m=[float(mean[:,1].min()),float(mean[:,1].max())])
    return dict(feet=feet,template_kind='raw eight-marker and source-ground-projected hull',
                measured_individual_plantar_boundary=False,force_or_COP_used=False)


def optical_air(points,template):
    n=len(points);valid=np.isfinite(points).all(axis=(1,2))
    rotations=np.full((n,3,3),np.nan);origins=np.full((n,3),np.nan);rms=np.full(n,np.nan);clearance=np.full(n,np.nan)
    ids=np.flatnonzero(valid);ref=np.array(template['sites_m']);center=ref.mean(0);ref0=ref-center
    if len(ids):
        obs=points[ids];mean=obs.mean(1);H=np.einsum('ki,nkj->nij',ref0,obs-mean[:,None])
        U,S,Vt=np.linalg.svd(H);V=Vt.transpose(0,2,1);D=np.broadcast_to(np.eye(3),(len(ids),3,3)).copy()
        D[:,2,2]=np.linalg.det(V@U.transpose(0,2,1));R=V@D@U.transpose(0,2,1)
        good=S[:,1]>S[:,0]*.001;valid[ids[~good]]=False;ids=ids[good];R=R[good];mean=mean[good]
        rotations[ids]=R;origins[ids]=mean-np.einsum('nij,j->ni',R,center)
        fit=np.einsum('nij,kj->nki',R,ref)+origins[ids,None]
        rms[ids]=np.sqrt(np.mean(np.sum((fit-points[ids])**2,axis=-1),axis=1))
        vertices=np.array(template['vertices_m'])
        clearance[ids]=(np.einsum('ni,ki->nk',R[:,1,:],vertices)+origins[ids,1,None]).min(1)
    margin=.02+3*np.maximum(template['static_noise_m'],rms)
    candidate=valid&(clearance>margin);air=np.zeros(n,bool)
    for a,b in runs(candidate):
        if (b-a-1)/250>=.03:air[a:b]=True
    return dict(air=air,valid=valid,clearance=clearance,margin=margin,rms=rms,rotation=rotations,origin=origins)


def polygon_distance(poly,point):
    """Euclidean distance to convex polygon (zero inside), in the ground plane."""
    if not np.isfinite(poly).all() or not np.isfinite(point).all():return np.nan
    try:h=ConvexHull(poly)
    except QhullError:return np.nan
    if np.max(h.equations[:,:2]@point+h.equations[:,2])<=1e-10:return 0.
    p=poly[h.vertices];a=p;b=np.roll(p,-1,axis=0);v=b-a
    u=np.clip(np.sum((point-a)*v,axis=1)/np.sum(v*v,axis=1),0,1)
    return float(np.linalg.norm(point-(a+u[:,None]*v),axis=1).min())


def association(d,template,action):
    n=len(d['time']);names=d['names'].tolist();points=d['points'];corners=d['corners_m']
    feet=np.stack([foot_points(points,names,s) for s in ('l','r')],1)
    available=np.isfinite(feet).all(axis=(2,3));air=np.zeros((n,2),bool);clearance=np.full((n,2),np.nan)
    for j,s in enumerate(('l','r')):
        if template and s in template['feet']:
            a=optical_air(feet[:,j],template['feet'][s]);air[:,j]=a['air'];clearance[:,j]=a['clearance']
    inside=np.zeros((n,2,5),bool);overlap=np.zeros_like(inside)
    for p,c in enumerate(corners):
        polygon=c[:,[0,2]];h=ConvexHull(polygon);xy=feet[...,[0,2]]
        distance=np.einsum('tfki,ei->tfke',xy,h.equations[:,:2])+h.equations[:,2]
        inside[:,:,p]=available&np.all(distance<=1e-7,axis=(2,3))
        # Conservative bbox overlap includes crossing edges, not just vertices.
        xymin=np.nan_to_num(xy,nan=np.inf).min(2);xymax=np.nan_to_num(xy,nan=-np.inf).max(2)
        overlap[:,:,p]=available&np.all(xymax>=polygon.min(0)-1e-7,axis=-1)&np.all(xymin<=polygon.max(0)+1e-7,axis=-1)
    hand_ids=[i for i,k in enumerate(names) if any(z in k for z in ('_hand','_thmb','_wri_','_knee_'))]
    nonfoot=np.any(np.isfinite(points[:,hand_ids,1])&(points[:,hand_ids,1]<.05),axis=1)
    if action in ('chair','dog'):nonfoot[:]=True
    force=d['force_N'];finite=np.isfinite(force).all(-1)&np.isfinite(d['moment_origin_Nm']).all(-1)
    active=(force[:,:,1].reshape(n,8,5).max(1)>20)&finite.reshape(n,8,5).all(1)
    possible=overlap&~air[:,:,None]; owners=possible.sum(1)
    assignment=np.full((n,2),-1,np.int16);codes=np.zeros((n,2),np.uint8)
    codes[air]=1
    for f in range(2):
        eligible=inside[:,f]&active&(owners==1)&~air[:,f,None]
        good=available[:,f]&(eligible.sum(1)==1)
        assignment[good,f]=np.argmax(eligible[good],axis=1);codes[good,f]=2
    explained=np.zeros((n,5),bool)
    for f in range(2):
        ids=np.flatnonzero(codes[:,f]==2);explained[ids,assignment[ids,f]]=True
    unassigned=np.any(active&~explained,axis=1)
    strict_empty=available.all(1)[:,None]&~possible.any(1)&~nonfoot[:,None]
    conflict=np.any(strict_empty&active,axis=1)
    shared=np.any(active&(owners>1),axis=1)
    allgood=(codes>0).all(1)&~unassigned&~nonfoot&~conflict&finite.reshape(n,8,5).all((1,2))
    native_codes=np.zeros((n*8,2),np.uint8);native_wrench=np.full((n*8,2,6),np.nan)
    combined=np.concatenate((force,d['moment_origin_Nm']),axis=-1)
    # Last optical cell has no independent right bracket, hence stays unknown.
    for f in range(2):
        same=(codes[:-1,f]==codes[1:,f])&(assignment[:-1,f]==assignment[1:,f])
        ok=allgood[:-1]&allgood[1:]&same
        cells=np.flatnonzero(ok);indices=(cells[:,None]*8+np.arange(8)).ravel()
        kind=np.repeat(codes[cells,f],8);board=np.repeat(assignment[cells,f],8)
        zeros=kind==1;native_codes[indices[zeros],f]=1;native_wrench[indices[zeros],f]=0.
        measured=kind==2;ii=indices[measured];pp=board[measured];positive=force[ii,pp,1]>20
        ii=ii[positive];pp=pp[positive];native_codes[ii,f]=2;native_wrench[ii,f]=combined[ii,pp]
    native_valid=(native_codes>0).all(1)
    complete=native_valid.reshape(n,8).all(1)
    return dict(foot_points=feet,optical_available=available,optical_air=air,clearance=clearance,
        full_containment=inside,possible_overlap=possible,assignment=assignment,contact_code=codes,
        native_contact_code=native_codes,native_foot_wrench=native_wrench,complete_cell=complete,
        strict_empty=strict_empty,hard_conflict=conflict,shared_board=shared,unassigned_active=unassigned,
        nonfoot_possible=nonfoot,active_board=active,finite_native=finite)


def quiet_optics(points):
    rms=rolling_rms(points)
    count=np.isfinite(rms).sum(1)
    # A conservative whole-marker cloud, not a force- or residual-selected hold.
    with np.errstate(invalid='ignore'):
        safe=np.where(np.isfinite(rms),rms,np.inf)
        quiet=(count>=.9*points.shape[1])&(np.percentile(safe,95,axis=1)<=.01)
    out=np.zeros(len(points),bool)
    for a,b in runs(quiet):
        if b-a>=250:out[a:b]=True
    return out


def baseline_summary(d,evidence):
    result=[]
    channels=np.concatenate((d['force_N'],d['moment_center_Nm']),-1)
    for plate in range(5):
        opt=evidence['strict_empty'][:,plate];mask=np.repeat(opt,8);v=channels[mask,plate]
        windows=[]
        for lo,hi in runs(opt):
            for first in range(lo,hi-249,250):windows.append(np.median(channels[first*8:(first+250)*8,plate],axis=0))
        w=np.asarray(windows)
        result.append(dict(plate=plate+1,native_empty_samples=int(mask.sum()),
            median=np.median(v,axis=0).tolist() if len(v) else [None]*6,
            absolute_p95=np.percentile(abs(v),95,axis=0).tolist() if len(v) else [None]*6,
            one_second_median_range=(np.ptp(w,axis=0)).tolist() if len(w) else [None]*6,
            one_second_windows=len(w),optical_empty_positive_over20N=int(np.sum(d['force_N'][mask,plate,1]>20)),
            force_units='N',moment_units='Nm at plate center',hardware_zero_subtracted=False))
    return result
