"""Source semantics for the approved Han 17-segment optical tracking tree.

No historical pipeline is imported. Original masks, fields and clocks remain
content-bound; inferred anchors and segment frames are initialization gauges,
not extra measured markers or independent bone truth.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from .core import optical_prescreen as pre
from .core import osim_compiler as compiler
from .core import certification as cert
from .pig_tracking import functional_frame_anchor, hip_offsets

DENIALS=dict(A_qualified=False,k2_0_allowed=False,inertia_verified=False,
             force_eligible=False,anatomical_bone_truth=False)


def asset(path):
    p=Path(path).resolve();h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return {'path':str(p),'sha256':h.hexdigest()}


def read(path):
    return cert.read(path) if isinstance(path,dict) else json.loads(Path(path).read_text())


def write(path,value):
    return cert.write_new(Path(path),value)


def unit(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.divide(v,n,out=np.full_like(v,np.nan,dtype=float),where=n>1e-10)


def frame_yz(up,right):
    y=unit(up);z=unit(right-(right*y).sum(-1,keepdims=True)*y)
    return np.stack([np.cross(y,z),y,z],-1)


def frame_yx(up,anterior):
    y=unit(up);x=unit(anterior-(anterior*y).sum(-1,keepdims=True)*y)
    return np.stack([x,y,np.cross(x,y)],-1)


def basis(up,front):
    return frame_yx(np.asarray(up,float),np.asarray(front,float))


def profile(root,source):
    root=Path(root);base=root/'develop_logs/test_runs/20261127_han_opencap_prescreen'
    proposal=read(base/'run_v1'/source/'tree_design.json')
    markers={n:{'body':b['body'],'region':b['body']} for b in proposal['bodies']
             for n in b['markers'] if n not in b.get('static_only_additions',[])}
    # The proposal includes static-only names in its per-body marker list.
    if source=='opencap':
        markers={n:v for n,v in markers.items() if n not in {'L_mknee','r_mknee','L_mankle','r_mankle'}}
    assert len(markers)==(95 if source=='han' else 47)
    return {'source':source,'names':proposal['names'],'parents':proposal['parents'],
        'intrinsic_orders':proposal['intrinsic_orders'],'markers':markers,
        'basis':proposal['source_to_target_basis'],'world_up':'Y','child_frame_offset':[0,0,0],
        'proposal':asset(base/'run_v1'/source/'tree_design.json'),
        'calibration_interval_s':.5,'calibration_max_iterations':100,'geometry_stop_m':.0001,
        'calibration_objective':{'marker_scale_m':.01,'offset_prior_m':.02,'local_attachment_prior_m':.03},
        'history_max_age_s':.1,'causal_block_frames':8,
        'hyperparameter_basis':'Frozen Andy full-roster numerical/regularization conventions; not measurement uncertainty or acceptance thresholds. All original frames are later solved and scored.',
        'hip_seed':'Existing Davis/PiG surface convention using original optical inter-ASIS and leg-length proxy; radius=0 because marker radius is not supplied. Inferred anchor only, never observed HJC.',
        'calibration_geometry_claim':'one shared tracking model; no bone-centre or independent anatomical-axis claim',**DENIALS}


def load_motion(row,cfg):
    evidence=read(row['prescreen_evidence']);meta=evidence['source_metadata']
    cert.verify_asset(meta['decoded']);cert.verify_asset(evidence['masks'])
    names=list(cfg['markers'])
    with np.load(meta['decoded']['path'],allow_pickle=False) as z:
        native_names=z['names'].tolist();ix=[native_names.index(n) for n in names]
        original=z['points'][:,ix];t=z['times'].copy()
    with np.load(evidence['masks']['path'],allow_pickle=False) as z:
        order=[z['names'].tolist().index(n) for n in names]
        reasons=z['reasons'][:,order];imputed=z['continuity_only_imputed'][:,order]
        assert np.array_equal(t,z['times']) and not (imputed&(reasons==0)).any()
    B=np.asarray(cfg['basis'],float);assert np.array_equal(B.T@B,np.eye(3)) and np.linalg.det(B)==1
    p=original@B.T
    assert np.allclose(p@B,original,rtol=0,atol=0,equal_nan=True)
    # No repair product is read. Native source and prior-mask identity stay attached.
    return pre.RawMotion(row['actor_id'],row['motion'],row['role'],tuple(names),p,t,reasons,
        {'source':row['source'],'decoded':meta['decoded'],'prior_prescreen':row['prescreen_evidence'],
         'source_mask':evidence['masks'],'source_to_target_basis':cfg['basis'],
         'basis_roundtrip_max_m':0.,'original_clock_preserved':True,
         'absolute_acquisition_clock_verified':False,'repaired_points_used':0})


def han_frames(raw,cfg,dimensions):
    p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
    mid=lambda a,b:(p[a]+p[b])/2
    asis=mid('pelvis_l_asis','pelvis_r_asis');back=mid('pelvis_l_psis','pelvis_r_psis')
    z=unit(p['pelvis_r_asis']-p['pelvis_l_asis']);x=unit(asis-back-((asis-back)*z).sum(-1,keepdims=True)*z)
    pelvic=np.stack([x,np.cross(z,x),z],-1)
    chest=frame_yx(mid('trunk_c7','trunk_manu')-mid('trunk_t8','trunk_xyph'),
                   mid('trunk_manu','trunk_xyph')-mid('trunk_c7','trunk_t8'))
    head_right=(p['head_r_ant']+p['head_r_post']-p['head_l_ant']-p['head_l_post'])/2
    head_front=(p['head_l_ant']+p['head_r_ant']-p['head_l_post']-p['head_r_post'])/2
    head=frame_yz(np.cross(head_right,head_front),head_right)
    R={'Pelvis':pelvic,'Thorax':chest,'Head':head}
    O={'Pelvis':asis,'Thorax':p['trunk_t12'],'Head':p['trunk_c7']}
    S={'Pelvis':asis,'Thorax':p['trunk_manu'],
       'Head':(p['head_l_ant']+p['head_r_ant']+p['head_l_post']+p['head_r_post'])/4}
    hip=hip_offsets(dimensions['leg_length_proxy_m'],dimensions['inter_ASIS_m'],0.)
    for s,word,sign in [('l','L',-1),('r','R',1)]:
        shoulder=mid(s+'_sho_ant',s+'_sho_post');elbow=mid(s+'_elb_lat',s+'_elb_med')
        wrist=mid(s+'_wri_lat',s+'_wri_med');hipcentre=asis+np.einsum('tij,j->ti',pelvic,hip[word])
        knee=mid(s+'_knee_lat',s+'_knee_med');ankle=mid(s+'_ank_lat',s+'_ank_med')
        R[word+'ShoulderGirdle']=frame_yx(p['trunk_manu']-shoulder,chest[:,:,0])
        R[word+'UpperArm']=frame_yz(shoulder-elbow,sign*(p[s+'_elb_lat']-p[s+'_elb_med']))
        R[word+'Forearm']=frame_yz(elbow-wrist,sign*(p[s+'_wri_lat']-p[s+'_wri_med']))
        R[word+'Hand']=frame_yz(wrist-mid(s+'_hand',s+'_thmb'),R[word+'Forearm'][:,:,2])
        R[word+'Thigh']=frame_yz(hipcentre-knee,sign*(p[s+'_knee_lat']-p[s+'_knee_med']))
        R[word+'Shank']=frame_yz(knee-ankle,sign*(p[s+'_ank_lat']-p[s+'_ank_med']))
        fx=unit(p[s+'_foot_toe']-p[s+'_foot_heel']);fz=sign*(p[s+'_foot_m5']-p[s+'_foot_m1'])
        fz=unit(fz-(fz*fx).sum(-1,keepdims=True)*fx)
        R[word+'Foot']=np.stack([fx,np.cross(fz,fx),fz],-1)
        for b,o in [('ShoulderGirdle',p['trunk_manu']),('UpperArm',shoulder),('Forearm',elbow),
                    ('Hand',wrist),('Thigh',hipcentre),('Shank',knee),('Foot',ankle)]:
            O[word+b]=o;S[word+b]=o
    return np.stack([R[b] for b in cfg['names']],1),np.stack([O[b] for b in cfg['names']],1),np.stack([S[b] for b in cfg['names']],1)


def han_seed(calibration,cfg):
    lengths=[];widths=[]
    for raw in calibration:
        p={n:raw.original_only()[:,i] for i,n in enumerate(raw.names)}
        widths.append(float(np.nanmean(np.linalg.norm(p['pelvis_l_asis']-p['pelvis_r_asis'],axis=1))))
        sides=[]
        for s in 'lr':
            k=(p[s+'_knee_lat']+p[s+'_knee_med'])/2;a=(p[s+'_ank_lat']+p[s+'_ank_med'])/2
            sides.append(np.linalg.norm(p[s+'_hip_grtr']-k,axis=1)+np.linalg.norm(k-a,axis=1))
        lengths.append(float(np.nanmean(np.stack(sides))))
    dimensions={'leg_length_proxy_m':float(np.mean(lengths)),'inter_ASIS_m':float(np.mean(widths)),
                'measurement':'equal-action optical surface distances; not supplied anthropometry or bone length'}
    analytic=[han_frames(raw,cfg,dimensions) for raw in calibration]
    # Existing axial source-frame anchor initializer, preserving weak-rank evidence.
    functional={}
    for parent_name,child_name in [('Pelvis','Thorax'),('Thorax','Head')]:
        parent=cfg['names'].index(parent_name);child=cfg['names'].index(child_name);priors=[]
        for R,O,S in analytic:
            a=np.einsum('tji,tj->ti',R[:,parent],O[:,child]-S[:,parent])
            b=np.einsum('tji,tj->ti',R[:,child],O[:,child]-S[:,child])
            priors.append(np.r_[np.nanmean(a,axis=0),np.nanmean(b,axis=0)])
        v,e=functional_frame_anchor([(R[:,parent],S[:,parent],R[:,child],S[:,child]) for R,O,S in analytic],np.mean(priors,axis=0))
        functional[child_name]=e
        for R,O,S in analytic:O[:,child]=S[:,child]+np.einsum('tij,j->ti',R[:,child],v[3:])
    names=list(cfg['markers']);owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
    offsets=[];sites=[];coverage=[]
    for raw,(R,O,S) in zip(calibration,analytic):
        delta=np.zeros((len(cfg['names']),3))
        for j,parent in enumerate(cfg['parents'][1:],1):
            v=np.einsum('tji,tj->ti',R[:,parent],O[:,j]-O[:,parent])
            delta[j]=np.nanmean(v,axis=0)
        local=np.einsum('tmji,tmj->tmi',R[:,owners],raw.original_only()-O[:,owners])
        count=np.isfinite(local).all(-1).sum(0);mean=np.full((len(names),3),np.nan)
        good=count>0;mean[good]=np.nanmean(local[:,good],axis=0)
        coverage.append(dict(zip(names,map(int,count))));sites.append(mean);offsets.append(delta)
    offsets=np.mean(offsets,axis=0);sites=np.nanmean(sites,axis=0)
    if not np.isfinite(offsets).all() or not np.isfinite(sites).all():raise ValueError('Unobserved calibration seed; no imputation or alternative action allowed')
    sk=compiler.FixedSkeleton(tuple(cfg['names']),tuple(cfg['parents']),offsets,tuple(cfg['intrinsic_orders']))
    return sk,owners,sites,[v[0] for v in analytic],{'dimensions':dimensions,'functional_axial_anchors':functional,
        'original_reliable_seed_counts':coverage,'source_only_geometry':True,'repaired_samples_used':0}


def current_surface_rotations(raw,cal,cfg):
    """Current original reliable points only; Kabsch frames initialize whole-tree IK.

    At least three noncollinear points give a surface frame. Sparse hand and
    shoulder rotations retain the declared source convention, never full-frame
    measurement status. No translations from these fits are scored or exported.
    """
    frames,_,_=han_frames(raw,cfg,cal['seed']['dimensions'])
    p=raw.original_only();sites=np.array([cal['local_sites_m'][n] for n in raw.names])
    for j,body in enumerate(cfg['names']):
        ids=[i for i,n in enumerate(raw.names) if cfg['markers'][n]['body']==body]
        if len(ids)<3:continue
        q=p[:,ids];local=sites[ids];valid=np.isfinite(q).all(-1);count=valid.sum(1)
        Y=np.where(valid[...,None],q,0);cy=Y.sum(1)/np.maximum(count,1)[:,None]
        X=np.broadcast_to(local,q.shape);cx=np.where(valid[...,None],X,0).sum(1)/np.maximum(count,1)[:,None]
        xx=np.where(valid[...,None],X-cx[:,None],0);yy=np.where(valid[...,None],Y-cy[:,None],0)
        H=np.swapaxes(xx,1,2)@yy;U,s,Vh=np.linalg.svd(H)
        D=np.broadcast_to(np.eye(3),H.shape).copy();D[:,2,2]=np.linalg.det(Vh.swapaxes(1,2)@U.swapaxes(1,2))
        R=Vh.swapaxes(1,2)@D@U.swapaxes(1,2)
        supported=(count>=3)&(s[:,1]>s[:,0]*max(3,len(ids))*np.finfo(float).eps)
        frames[supported,j]=R[supported]
    return frames


def han_features(sk,model,sites):
    ids={n:i for i,n in enumerate(sk.names)};off=lambda n:sk.offsets_m[ids[n]];features={}
    axial=np.eye(3)
    for side,s in [('l','L'),('r','R')]:
        for kind,chain,parent in [('shoulder',[s+'UpperArm',s+'Forearm',s+'Hand'],'Thorax'),
                                  ('hip',[s+'Thigh',s+'Shank',s+'Foot'],'Pelvis')]:
            features[kind+'_'+side]={'kind':'ball','feature':kind,'centres':chain,'proximal':parent,
                'basis':axial.tolist(),'side':side,'approved_range':kind}
        for kind,chain,sign in [('knee',[s+'Thigh',s+'Shank',s+'Foot'],-1),('elbow',[s+'UpperArm',s+'Forearm',s+'Hand'],1)]:
            B=basis(-off(chain[1]),axial[:,0])
            features[kind+'_'+side]={'kind':'signed_hinge','centres':chain,'proximal':chain[0],
                'basis':B.tolist(),'sign':sign,'zero':'collinear proximal and distal long axes',
                'positive':'posterior flexion' if sign<0 else 'anterior flexion','approved_range':'knee' if kind=='knee' else None}
        B=basis(-off(s+'Foot'),axial[:,0]);forward=unit(np.array(sites[side+'_foot_toe'])-sites[side+'_foot_heel'])
        features['ankle_'+side]={'kind':'foot_pitch','proximal':s+'Shank','distal':s+'Foot','basis':B.tolist(),
            'direction':forward.tolist(),'approved_range':'ankle','zero':'foot forward perpendicular to shank long axis',
            'scope':'compound single-foot pitch; not isolated talocrural/subtalar motion'}
        features['wrist_'+side]={'kind':'wrist_direction','proximal':s+'Forearm','distal':s+'Hand',
            'basis':basis(-off(s+'Hand'),axial[:,0]).tolist(),'direction':unit(np.array(sites[side+'_hand'])).tolist(),
            'radial_sign':-1 if side=='l' else 1,'approved_range':None,
            'zero':'hand direction collinear with forearm; axial twist remains a convention'}
    features['head_thorax']={'kind':'relative_frame','proximal':'Thorax','distal':'Head','basis':axial.tolist(),
        'distal_basis':axial.tolist(),'approved_range':None,'zero':'coincident declared tracking axes','chart':'intrinsic XYZ degrees'}
    return {'schema':'fixed-skeleton-public-features-v1','model':model,'family':'han_native_17',
        'features':features,'source_basis':'source-derived tracking convention: x anterior, y superior, z right',
        'axis_source':'frozen optical seed semantics and joint geometry; never data extrema',
        'unobservable':['independent subtalar','independent first MTP'],
        'reported_without_approved_range':['elbow','wrist','head_thorax'],
        'frame_origin_rule':'fixed parent offsets, zero child joint offset, kinematic anchors not measured bone centres',**DENIALS}


def observability(raw,cfg):
    p=raw.original_only();counts=[];ranks=[]
    for body in cfg['names']:
        ids=[i for i,n in enumerate(raw.names) if cfg['markers'][n]['body']==body]
        v=p[:,ids];valid=np.isfinite(v).all(-1);count=valid.sum(1)
        centre=np.where(valid[...,None],v,0).sum(1)/np.maximum(count,1)[:,None]
        centered=np.where(valid[...,None],v-centre[:,None],0)
        s=np.linalg.svd(centered,compute_uv=False);tol=s[:,0]*max(3,len(ids))*np.finfo(float).eps
        # Centering can leave roundoff outside the affine span, especially for
        # two points far from the world origin. Affine rank cannot exceed n-1.
        rank=np.minimum((s>tol[:,None]).sum(1),np.maximum(count-1,0))
        counts.append(count);ranks.append(rank)
    return np.stack(counts,1).astype(np.uint8),np.stack(ranks,1).astype(np.uint8)


def native_markers(transforms,owners,sites):
    """Preserve time/marker axes when selecting native body transforms."""
    T=np.asarray(transforms);owners=np.asarray(owners,int);sites=np.asarray(sites,float)
    origins=T[...,:3,3][:,owners]
    rotations=T[...,:3,:3][:,owners]
    return origins+np.einsum('tmij,mj->tmi',rotations,sites)
