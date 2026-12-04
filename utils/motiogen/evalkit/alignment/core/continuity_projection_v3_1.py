"""Source-only causal segmentation around the unchanged, single-candidate G1.

Only the current observation is accepted. Offline derivatives are deliberately
separate and never consumed by the state machine or objective.
"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from ._io import read
from .actor_projection import IDS
from .causal_projection import CausalProjector
from .development_projection_v3 import DEV_ACTORS, PROTOCOL_SHA

THRESHOLDS=dict(root_step_m=.5,root_speed_m_s=15.,pelvis_step_deg=60.,pelvis_speed_deg_s=1000.,
    body_step_deg=90.,body_speed_deg_s=2000.,coherent_body_count=3)
REASONS=('mask_change','large_root_step','large_pelvis_step','coherent_large_body_step')


def validate_protocol(ref):
    cfg=read(ref)
    if cfg['schema']!='s6-continuity-refresh-v3.1' or cfg['actors']!=list(DEV_ACTORS) or cfg['group']!='g1_locked_causal':
        raise PermissionError('unregistered_v3_1_protocol')
    if cfg['causal_protocol']['sha256']!=PROTOCOL_SHA:raise PermissionError('G1_changed')
    if cfg['v3_contract']['sha256']!='396629475cf3963f4dfc9b63c0cb4799142f73f656c18638b63393c1436ca138':raise PermissionError('v3_geometry_authority_changed')
    read(cfg['causal_protocol'])
    if cfg['source_break']!=read(cfg['forensics_registration'])['draft_source_rule'] or any(cfg['source_break'][k]!=v for k,v in THRESHOLDS.items()):
        raise PermissionError('preregistered_source_rule_changed')
    if cfg['dynamics'].get('strict_source_segments_only') is not True or 'companion' in cfg['dynamics']:
        raise PermissionError('new_ID_must_be_source_segmented_only')
    return cfg


def safe_observation(record):
    """Never copy a numeric pose component whose observability bit is false."""
    result={k:np.array(record[k],copy=True) for k in ('time','position_valid','rotation_valid')}
    T=np.broadcast_to(np.eye(4),record['frames'].shape).copy()
    for mask,key in ((result['position_valid'],'position'),(result['rotation_valid'],'rotation')):
        a=record['frames'][...,:3,3] if key=='position' else record['frames'][...,:3,:3]
        if not np.isfinite(a[mask]).all():raise ValueError('nonfinite_observed_component')
        if key=='position':T[...,:3,3][mask]=a[mask]
        else:T[...,:3,:3][mask]=a[mask]
    result['frames']=T
    return result


class MaskSafeProjector:
    def __init__(self,projector):
        self.p=projector;self.fk=projector.fk;self.freeze=projector.freeze
    def canonical(self,*args,**kwargs):return self.p.canonical(*args,**kwargs)
    def residual(self,*args,**kwargs):return self.p.residual(*args,**kwargs)
    def initialize(self,record):
        r=safe_observation(record);R=r['frames'][...,:3,:3];P=r['frames'][...,:3,3]
        pv=r['position_valid'];rv=r['rotation_valid'];fk=self.fk
        x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(len(P),1))
        def put(names,values,valid):
            for k,name in enumerate(names):x[valid,fk.fi[name]]=values[valid,k]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            put(['pelvis_tilt','pelvis_list','pelvis_rotation'],Rotation.from_matrix(R[:,0]).as_euler('ZXY'),rv[:,0])
            put(['lumbar_extension','lumbar_bending','lumbar_rotation'],Rotation.from_matrix(R[:,0].transpose(0,2,1)@R[:,1]).as_euler('ZXY'),rv[:,0]&rv[:,1])
            put(['pelvis_tx','pelvis_ty','pelvis_tz'],P[:,0],pv[:,0])
            for s,label in [('l','L'),('r','R')]:
                for prefix,body,prox,names in [('hip',label+'Thigh','Pelvis',['flexion','adduction','rotation']),('arm',label+'UpperArm','Thorax',['flex','add','rot'])]:
                    a,b=IDS[prox],IDS[body];e=Rotation.from_matrix(R[:,a].transpose(0,2,1)@R[:,b]).as_euler('ZXY')
                    if s=='l':e[:,1:]*=-1
                    put([prefix+'_'+n+'_'+s for n in names],e,rv[:,a]&rv[:,b])
                for joint,chain in [('knee',['Thigh','Shank','Foot']),('elbow',['UpperArm','Forearm','Hand'])]:
                    ids=[IDS[label+n] for n in chain];a,b,c=[P[:,i] for i in ids];u=b-a;v=c-b
                    valid=pv[:,ids].all(1)&(np.linalg.norm(u,axis=1)>0)&(np.linalg.norm(v,axis=1)>0)
                    angle=np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.sum(u*v,axis=1))
                    x[valid,fk.fi[('knee_angle_' if joint=='knee' else 'elbow_flex_')+s]]=angle[valid]
        return np.clip(x,fk.lo,fk.hi)


def source_break(previous,current):
    """One edge, already mask-sanitized observations; bitset in REASONS order."""
    dt=float(current['time']-previous['time'])
    if not np.isfinite(dt) or dt<=0:raise PermissionError('Noncausal or repeated frame')
    pv=current['position_valid'];rv=current['rotation_valid'];oldpv=previous['position_valid'];oldrv=previous['rotation_valid']
    mask=bool(np.any(pv!=oldpv) or np.any(rv!=oldrv));root=False;pelvis=False;body=False
    if pv[0] and oldpv[0]:
        distance=np.linalg.norm(current['frames'][0,:3,3]-previous['frames'][0,:3,3]);root=distance>.5 and distance/dt>15
    valid=rv&oldrv
    if valid.any():
        angles=np.full(len(rv),np.nan)
        angles[valid]=np.degrees(Rotation.from_matrix(previous['frames'][valid,:3,:3].transpose(0,2,1)@current['frames'][valid,:3,:3]).magnitude())
        pelvis=angles[0]>60 and angles[0]/dt>1000
        body=np.count_nonzero((angles>90)&(angles/dt>2000))>=3
    return sum((1<<i) for i,yes in enumerate((mask,root,pelvis,body)) if yes)


class ContinuityProjector:
    protocol_validator=staticmethod(validate_protocol)
    break_detector=staticmethod(source_break)
    def __init__(self,projector,protocol_ref):
        self.config=self.protocol_validator(protocol_ref);self.p=MaskSafeProjector(projector);self.fk=projector.fk
        self.base=CausalProjector(self.p,self.config['causal_protocol'],'g1_locked_causal');self.history={}
    def step(self,sequence_ids,current):
        ids=tuple(sequence_ids);n=len(ids)
        if not n or len(set(ids))!=n or any(len(current[k])!=n for k in ('time','frames','position_valid','rotation_valid')):raise ValueError('One arrival per motion')
        r=safe_observation(current)
        if not np.isfinite(r['time']).all():raise ValueError('Nonfinite clock')
        observed=r['position_valid'].any(1)|r['rotation_valid'].any(1)
        reason=np.zeros(n,np.uint8);segment=np.zeros(n,int);parent=np.full(n,np.nan);dt=np.full(n,np.nan)
        rows=[]
        for i,key in enumerate(ids):
            row={k:v[i].copy() for k,v in r.items()};rows.append(row);old=self.history.get(key)
            if old:
                reason[i]=self.break_detector(old['source'],row);segment[i]=old['segment']+int(reason[i]!=0)
                parent[i]=old['source']['time'];dt[i]=row['time']-parent[i]
                if reason[i]:self.base.history.pop(key,None)
        good=np.flatnonzero(observed);out={}
        if len(good):
            batch=self.base.step([ids[i] for i in good],self.base.subset(r,good))
            out={k:np.empty((n,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():out[k][good]=v
        else:
            # Empty observation batches must never invoke the optimizer or initializer.
            shapes={'q':(len(self.fk.names),),'target_transforms':(15,4,4)}
            ints=('solver_status','solver_iterations','initializations');bools=('warm_start',)
            floats=('projected_gradient','data_projected_gradient','objective','data_objective','temporal_objective','neutral_objective','previous_time','history_dt')
            out={k:np.empty((n,)+s) for k,s in shapes.items()}
            out.update({k:np.empty(n,dtype=int) for k in ints});out.update({k:np.empty(n,dtype=bool) for k in bools});out.update({k:np.empty(n) for k in floats})
        for i in np.flatnonzero(~observed):
            old=self.history.get(ids[i])
            if old:q,T=old['q'].copy(),old['T'].copy()
            else:
                x=np.clip(np.array([[self.fk.defaults[self.fk.index[n]] for n in self.fk.free]]),self.fk.lo,self.fk.hi)
                q=self.fk.full_coordinates(x)[0];R,P=self.p.canonical(x,np.eye(3)[None]);T=np.tile(np.eye(4),(15,1,1));T[:,:3,:3]=R[0];T[:,:3,3]=P[0]
            out['q'][i]=q;out['target_transforms'][i]=T
            for k in ('projected_gradient','data_projected_gradient','objective','data_objective'):out[k][i]=np.nan
            for k in ('solver_iterations','initializations','warm_start','temporal_objective','neutral_objective'):out[k][i]=0
            out['solver_status'][i]=-1
            self.base.history[ids[i]]=dict(time=float(r['time'][i]),x=q[[self.fk.index[n] for n in self.fk.free]].copy(),status=-1)
        out.update(previous_time=parent,history_dt=dt,source_break=reason!=0,source_break_reasons=reason,source_segment_id=segment,observed=observed)
        for i,key in enumerate(ids):self.history[key]=dict(source=rows[i],segment=int(segment[i]),q=out['q'][i].copy(),T=out['target_transforms'][i].copy())
        return out


def segmented_derivatives(q,t,cut,observed):
    if len(cut)!=len(t)-1 or len(observed)!=len(t) or np.any(np.diff(t)<=0):raise ValueError('Invalid segment input')
    start=np.r_[True,cut|~observed[:-1]|~observed[1:]];labels=np.cumsum(start)-1
    qd=np.full_like(q,np.nan);qdd=np.full_like(q,np.nan);starts=np.flatnonzero(start)
    for lo,hi in zip(starts,np.r_[starts[1:],len(t)]):
        if hi-lo<3 or not observed[lo:hi].all():continue
        qd[lo:hi]=np.gradient(q[lo:hi],t[lo:hi],axis=0);qdd[lo:hi]=np.gradient(qd[lo:hi],t[lo:hi],axis=0)
    return qd,qdd,labels


def audit_history(ledger):
    t=ledger['time'];status=ledger['solver_status'];obs=ledger['observed'];cut=ledger['source_break'];dt=np.diff(t)
    expected=np.r_[False,(status[:-1]==1)&(dt>0)&(dt<=.1)]&~cut&obs
    if not np.array_equal(expected,ledger['warm_start']):raise ValueError('Wrong causal eligibility')
    if not np.isnan(ledger['previous_time'][0]) or not np.array_equal(ledger['previous_time'][1:],t[:-1]) or not np.array_equal(ledger['history_dt'][1:],dt):raise ValueError('Wrong predecessor')
    if not np.array_equal(ledger['initializations'],obs.astype(int)) or np.max(ledger['solver_iterations'])>120:raise ValueError('Candidate budget changed')
    if np.any(ledger['temporal_objective'][~expected]!=0) or np.any(status[~obs]!=-1):raise ValueError('Wrong fallback semantics')
    if not np.array_equal(ledger['source_segment_id'],np.cumsum(cut)):raise ValueError('Wrong source segment labels')
    for k in ('objective','data_objective','projected_gradient','data_projected_gradient'):
        if not np.isnan(ledger[k][~obs]).all():raise ValueError('Unobserved objective must be undefined')
    for i in np.flatnonzero(~obs):
        if i and not np.array_equal(ledger['q'][i],ledger['q'][i-1]):raise ValueError('Unobserved state not held')
        if i and not np.array_equal(ledger['target_transforms'][i],ledger['target_transforms'][i-1]):raise ValueError('Unobserved numerical head pose not held')
    return dict(frames=len(t),warm_frames=int(expected.sum()),source_breaks=int(cut.sum()),no_observation_frames=int((~obs).sum()),
        source_continuous_status_zero_fallbacks=int(np.sum((status[:-1]==0)&~cut[1:]&obs[1:])),future_reads=0,maximum_candidates=1)


def native_audit_source(source,ledger):
    """Use only the declared numerical head seed when full head pose is absent.

    All observation masks and every observable component are unchanged. This
    affects native rendering equality, never truth/error denominators.
    """
    r=dict(source);r['frames']=source['frames'].copy();missing=~source['rotation_valid'][:,2]
    r['frames'][missing,2,:3,:3]=ledger['target_transforms'][missing,2,:3,:3]
    return r


def request_v3_1_actor(contract_ref,source_id,actor_id,motion_id,solver_config):
    from .handoff_contract import request_actor,HandoffRejected
    doc=read(contract_ref);cfg=validate_protocol(solver_config)
    if (doc.get('actor_version')!='v3.1' or doc.get('development_projection_actors')!=list(DEV_ACTORS)
            or doc.get('solver_identity')!=solver_config or doc.get('reused_geometry_contract')!=cfg['v3_contract']):
        raise HandoffRejected('v3_1_protocol_identity')
    return request_actor(contract_ref,source_id,actor_id,motion_id,actor_version='v3.1',solver_config=solver_config)


def verify_final_receipt(target,receipt_ref):
    from .handoff_contract import CACHE_FIELDS,HandoffRejected
    r=read(receipt_ref)
    hashes=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,target.model.sha256,
        target.attachment.sha256,target.mapping.sha256,target.admission.contract.sha256,target.solver_config.sha256]))
    if (r['actor_id']!=target.admission.actor_id or r['version']!='v3.1' or r['geometry_version']!='v3'
            or r['target_evidence']!=target.receipt.as_dict() or r['cache_fields']!=hashes or r['cache_key']!=target.cache_identity):
        raise HandoffRejected('v3_1_cache_receipt_identity')
    return r
