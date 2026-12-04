"""Approved 14-body OpenCap source semantics; no provider IK/HJC inputs."""
import numpy as np
from .native_optical_tracking import (asset, read, write, DENIALS, profile,
    load_motion, unit, frame_yz, frame_yx, basis, observability, native_markers,
    functional_frame_anchor, hip_offsets)
from .core import osim_compiler as compiler


def cluster_frame(p,a,b,c):
    x=unit(p[b]-p[a]);y=p[c]-p[a];y=unit(y-(x*y).sum(-1,keepdims=True)*x)
    return np.stack([x,y,np.cross(x,y)],-1)


def cluster_frames(raw):
    p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
    return {side+kind:cluster_frame(p,*names) for side,prefix in [('L','L'),('R','r')]
        for kind,names in [('Thigh',[prefix+'_thigh'+str(i) for i in [1,2,3]]),
                           ('Shank',[prefix+'_shank_antsup',prefix+'_sh2',prefix+'_sh3'])]}


def source_frames(raw,cfg,dimensions,gauges=None):
    p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
    mid=lambda a,b:(p[a]+p[b])/2
    asis=mid('L.ASIS','r.ASIS');back=mid('L.PSIS','r.PSIS')
    z=unit(p['r.ASIS']-p['L.ASIS']);x=asis-back;x=unit(x-(x*z).sum(-1,keepdims=True)*z)
    pelvis=np.stack([x,np.cross(z,x),z],-1)
    sternum=mid('L_Sternum','R_Sternum')
    chest=frame_yz(p['C7']-sternum,p['R_Sternum']-p['L_Sternum'])
    R={'Pelvis':pelvis,'Thorax':chest};O={'Pelvis':asis,'Thorax':sternum}
    hip=hip_offsets(dimensions['leg_length_proxy_m'],dimensions['inter_ASIS_m'],0.)
    clusters=cluster_frames(raw) if gauges is not None else {}
    for side,prefix,sign in [('L','L',-1),('R','r',1)]:
        shoulder=p[side+'_Shoulder'];elbow=mid(side+'_elbow_med',side+'_elbow_lat')
        wrist=mid(side+'_wrist_radius',side+'_wrist_ulna')
        hc=asis+np.einsum('tij,j->ti',pelvis,hip[side]);knee=p[prefix+'_knee'];ankle=p[prefix+'_ankle']
        R[side+'ShoulderGirdle']=frame_yx(sternum-shoulder,chest[:,:,0])
        R[side+'UpperArm']=frame_yz(p[side+'_humerus']-elbow,sign*(p[side+'_elbow_lat']-p[side+'_elbow_med']))
        R[side+'Forearm']=frame_yz(p[side+'_forearm']-wrist,sign*(p[side+'_wrist_radius']-p[side+'_wrist_ulna']))
        for kind,up in [('Thigh',hc-knee),('Shank',knee-ankle)]:
            b=side+kind
            R[b]=frame_yz(up,pelvis[:,:,2]) if gauges is None else clusters[b]@np.asarray(gauges[b])
        fx=unit(p[prefix+'_toe']-p[prefix+'_calc']);fz=sign*(p[prefix+'_5meta']-p[prefix+'_toe'])
        fz=unit(fz-(fx*fz).sum(-1,keepdims=True)*fx)
        R[side+'Foot']=np.stack([fx,np.cross(fz,fx),fz],-1)
        for b,o in [('ShoulderGirdle',sternum),('UpperArm',shoulder),('Forearm',elbow),
                    ('Thigh',hc),('Shank',knee),('Foot',ankle)]:O[side+b]=o
    return np.stack([R[b] for b in cfg['names']],1),np.stack([O[b] for b in cfg['names']],1)


def proper_mean(matrices):
    U,s,Vh=np.linalg.svd(matrices)
    D=np.eye(3);D[2,2]=np.linalg.det(U@Vh)
    return U@D@Vh


def seed(calibration,cfg):
    lengths=[];widths=[]
    for raw in calibration:
        p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
        widths.append(np.nanmean(np.linalg.norm(p['r.ASIS']-p['L.ASIS'],axis=1)))
        v=[]
        for prefix in ['L','r']:
            v.append(np.linalg.norm(p[prefix+'.ASIS']-p[prefix+'_knee'],axis=1)+
                     np.linalg.norm(p[prefix+'_knee']-p[prefix+'_ankle'],axis=1))
        lengths.append(np.nanmean(v))
    dimensions={'leg_length_proxy_m':float(np.mean(lengths)),'inter_ASIS_m':float(np.mean(widths)),
        'measurement':'equal-action original ASIS-knee-ankle surface proxy; not provider HJC or anthropometric truth'}
    gauges={};counts={}
    for body in ['LThigh','LShank','RThigh','RShank']:
        estimates=[];support=[]
        for raw in calibration:
            desired,_=source_frames(raw,cfg,dimensions);C=cluster_frames(raw)[body]
            G=C.swapaxes(-1,-2)@desired[:,cfg['names'].index(body)]
            good=np.isfinite(G).all((-1,-2));support.append(int(good.sum()))
            if not good.any():raise ValueError('Unobserved original calibration cluster gauge: '+body)
            estimates.append(np.mean(G[good],axis=0))
        gauges[body]=proper_mean(np.mean(estimates,axis=0)).tolist();counts[body]=support
    analytic=[source_frames(raw,cfg,dimensions,gauges) for raw in calibration]
    # Axial connection uses the existing optical functional-anchor initializer.
    parent=cfg['names'].index('Pelvis');child=cfg['names'].index('Thorax')
    priors=[np.r_[np.nanmean(np.einsum('tji,tj->ti',R[:,parent],O[:,child]-O[:,parent]),axis=0),[0.,0.,0.]]
            for R,O in analytic]
    v,functional=functional_frame_anchor([(R[:,parent],O[:,parent],R[:,child],O[:,child]) for R,O in analytic],np.mean(priors,axis=0))
    for R,O in analytic:O[:,child]+=np.einsum('tij,j->ti',R[:,child],v[3:])
    names=list(cfg['markers']);owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
    offsets=[];sites=[];coverage=[]
    for raw,(R,O) in zip(calibration,analytic):
        delta=np.zeros((len(cfg['names']),3))
        for j,parent in enumerate(cfg['parents'][1:],1):
            delta[j]=np.nanmean(np.einsum('tji,tj->ti',R[:,parent],O[:,j]-O[:,parent]),axis=0)
        local=np.einsum('tmji,tmj->tmi',R[:,owners],raw.original_only()-O[:,owners])
        count=np.isfinite(local).all(-1).sum(0);mean=np.full((len(names),3),np.nan)
        good=count>0;mean[good]=np.nanmean(local[:,good],axis=0)
        offsets.append(delta);sites.append(mean);coverage.append(dict(zip(names,map(int,count))))
    offsets=np.mean(offsets,axis=0);sites=np.nanmean(sites,axis=0)
    if not np.isfinite(offsets).all() or not np.isfinite(sites).all():raise ValueError('Unobserved original calibration geometry; no substitute or repaired point allowed')
    sk=compiler.FixedSkeleton(tuple(cfg['names']),tuple(cfg['parents']),offsets,tuple(cfg['intrinsic_orders']))
    return sk,owners,sites,[x[0] for x in analytic],{'dimensions':dimensions,'cluster_gauges':gauges,
        'cluster_gauge_original_support':counts,'functional_axial_anchor':functional,
        'original_reliable_seed_counts':coverage,'source_only_geometry':True,'repaired_samples_used':0,
        'interpretation':'numbered clusters define rigid surface frames; one calibration-only gauge sets tracking axes, not verified bone axes'}


def current_surface_rotations(raw,cal,cfg):
    frames,_=source_frames(raw,cfg,cal['seed']['dimensions'],cal['seed']['cluster_gauges'])
    p=raw.original_only();sites=np.array([cal['local_sites_m'][n] for n in raw.names])
    for j,body in enumerate(cfg['names']):
        ids=[i for i,n in enumerate(raw.names) if cfg['markers'][n]['body']==body]
        if len(ids)<3:continue
        q=p[:,ids];local=sites[ids];valid=np.isfinite(q).all(-1);count=valid.sum(1)
        Y=np.where(valid[...,None],q,0);cy=Y.sum(1)/np.maximum(count,1)[:,None]
        X=np.broadcast_to(local,q.shape);cx=np.where(valid[...,None],X,0).sum(1)/np.maximum(count,1)[:,None]
        xx=np.where(valid[...,None],X-cx[:,None],0);yy=np.where(valid[...,None],Y-cy[:,None],0)
        H=xx.swapaxes(1,2)@yy;U,s,Vh=np.linalg.svd(H)
        D=np.broadcast_to(np.eye(3),H.shape).copy();D[:,2,2]=np.linalg.det(Vh.swapaxes(1,2)@U.swapaxes(1,2))
        R=Vh.swapaxes(1,2)@D@U.swapaxes(1,2)
        supported=(count>=3)&(s[:,1]>s[:,0]*max(3,len(ids))*np.finfo(float).eps)
        frames[supported,j]=R[supported]
    return frames
