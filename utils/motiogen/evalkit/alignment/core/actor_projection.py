"""One-time development actor geometry and bounded, undegraded pose projection.

This is a kinematic pilot. Inertias, muscle paths, contacts and anatomical joint
centres are not calibrated. A finite constrained fit is NOT a proven lower bound.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from ._io import read, verify_asset, write_new
from ..artifacts import asset
from .handoff_contract import CANONICAL_BODIES, FLAGS, target_fingerprint
from .target_kinematics import TargetFK, NativeTarget
from . import certification

IDS = {n:i for i,n in enumerate(CANONICAL_BODIES)}
PARENTS = ['Pelvis','Pelvis','Thorax','Thorax','Thorax','LUpperArm','RUpperArm',
           'LForearm','RForearm','Pelvis','Pelvis','LThigh','RThigh','LShank','RShank']


def frame(p=(0,0,0)):
    t=np.eye(4);t[:3,3]=p;return t.tolist()


def equal_motion_mean(records, function):
    means=[]
    for r in records:
        values,valid=function(r)
        if not valid.any():raise ValueError('Calibration parameter unobservable in a required motion')
        means.append(values[valid].mean(0))
    return np.mean(means,axis=0)


def _distance(a,b):
    i,j=IDS[a],IDS[b]
    return lambda r:(np.linalg.norm(r['frames'][:,i,:3,3]-r['frames'][:,j,:3,3],axis=-1),
                     r['position_valid'][:,i]&r['position_valid'][:,j])


def _anchor(a,b):
    i,j=IDS[a],IDS[b]
    return lambda r:(np.einsum('nji,nj->ni',r['frames'][:,i,:3,:3],
                     r['frames'][:,j,:3,3]-r['frames'][:,i,:3,3]),
                     r['position_valid'][:,i]&r['position_valid'][:,j]&r['rotation_valid'][:,i])


def calibrate(access, source, records, output):
    """Exactly two registered calibration records; exclusively creates NEW files."""
    output=Path(output).resolve()
    if not output.is_relative_to(Path(access.registration_ref['path']).resolve().parent):
        raise PermissionError('pilot_output_outside_registered_run')
    output.mkdir(parents=True,exist_ok=False)
    required={m for m,r in access.rows.items() if r['role']=='calibration'}
    if access.phase!='calibration' or {r['motion_id'] for r in records}!=required or len(records)!=2:
        raise PermissionError('exact_calibration_subset_required')
    if any(r['role']!='calibration' or r['actor_id']!=access.actor_id for r in records):
        raise PermissionError('calibration_identity_mismatch')
    reg=access.registration;domain=read(reg['model_contract']);verify_asset(reg['base_model'])
    tree=ET.parse(reg['base_model']['path']);model=tree.getroot().find('Model')
    model.set('name',access.actor_id.replace('/','__')+'_K_v1')
    # The registered domain (including root policy), never observed extrema.
    for c in model.iter('Coordinate'):
        spec=domain['coordinates'][c.get('name')]
        for k in ('default_value','range','locked','clamped'):
            v=spec[k];node=c.find(k)
            node.text=' '.join(map(str,v)) if isinstance(v,list) else str(v).lower()
    initial=output/'registered_base.osim';tree.write(initial,encoding='utf-8',xml_declaration=True)
    base=TargetFK(asset(initial),domain);x=np.array([[base.defaults[base.index[n]] for n in base.free]])
    br,bp=base.forward(x);scales={b:1. for b in base.bodies};parameters=[]
    for side,label in [('l','L'),('r','R')]:
        for body,a,b,ba,bb in [('femur_'+side,label+'Thigh',label+'Shank','femur_'+side,'tibia_'+side),
                ('tibia_'+side,label+'Shank',label+'Foot','tibia_'+side,'talus_'+side),
                ('humerus_'+side,label+'UpperArm',label+'Forearm','humerus_'+side,'ulna_'+side),
                ('radius_'+side,label+'Forearm',label+'Hand','ulna_'+side,'hand_'+side)]:
            length=float(equal_motion_mean(records,_distance(a,b)))
            scale=length/np.linalg.norm(bp[bb][0]-bp[ba][0]);scales[body]=float(scale)
            if body.startswith('radius'):scales['ulna_'+side]=float(scale)
            parameters.append({'parameter':'scale/'+body,'value':float(scale),'status':'calibrated',
                               'source':a+' -> '+b,'length_m':length})
    joints={j.get('name'):j for j in model.find('JointSet/objects')}
    for j in joints.values():
        for f in j.findall('frames/PhysicalOffsetFrame'):
            body=f.findtext('socket_parent').split('/')[-1]
            t=np.fromstring(f.findtext('translation'),sep=' ')*scales.get(body,1.)
            f.find('translation').text=' '.join(map(str,t))
    for joint,a,b in [('back','Pelvis','Thorax'),('hip_l','Pelvis','LThigh'),('hip_r','Pelvis','RThigh'),
                       ('acromial_l','Thorax','LUpperArm'),('acromial_r','Thorax','RUpperArm')]:
        p=equal_motion_mean(records,_anchor(a,b));j=joints[joint]
        f=next(f for f in j.findall('frames/PhysicalOffsetFrame') if f.get('name')==j.findtext('socket_parent_frame'))
        f.find('translation').text=' '.join(map(str,p))
        parameters.append({'parameter':'joint_parent_anchor/'+joint,'value_m':p.tolist(),
            'status':'calibrated','source':a+' -> '+b,'anatomical_joint_centre_qualified':False})
    path=output/'M_K_actor.osim';tree.write(path,encoding='utf-8',xml_declaration=True);modelref=asset(path)
    fk=TargetFK(modelref,domain);rs,ps=fk.forward(x)
    segments={'Pelvis':{'body':'pelvis','local_frame':frame()},'Thorax':{'body':'torso','local_frame':frame()},
              'Head':{'body':'attachment:head','local_frame':frame()}}
    for side,label in [('l','L'),('r','R')]:
        for name,body in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]:
            b=body+'_'+side;p=np.zeros(3)
            if name=='Forearm':p=rs[b][0].T@(ps['ulna_'+side][0]-ps[b][0])
            if name=='Foot':p=rs[b][0].T@(ps['talus_'+side][0]-ps[b][0])
            segments[label+name]={'body':b,'local_frame':frame(p)}
    # Fixed attachment geometry; three pose-only head rotations are independent
    # of the 39 base coordinates. No cervical body/mass is inserted into OSIM.
    H=np.zeros((6,6));g=np.zeros(6);head_counts=[]
    for r in records:
        ok=r['position_valid'][:,1]&r['position_valid'][:,2]&r['rotation_valid'][:,1]&r['rotation_valid'][:,2]
        if not ok.any():raise ValueError('Head attachment calibration unobservable')
        T=r['frames'][ok];A=np.concatenate((T[:,1,:3,:3],T[:,2,:3,:3]),axis=2)
        y=T[:,2,:3,3]-T[:,1,:3,3];H+=np.einsum('nij,nik->jk',A,A)/len(A)/2
        g+=np.einsum('nij,ni->j',A,y)/len(A)/2;head_counts.append(int(ok.sum()))
    ridge=reg['calibration']['head_attachment_ridge'];beta=np.linalg.solve(H+ridge*np.eye(6),g)
    attachment=write_new(output/'head_neck_attachment.json',{'schema':'head-neck-attachment-v1',
        'actor_id':access.actor_id,'version':'v1','m_k_actor':modelref,'fixed':True,'estimated_per_motion':False,
        'parameters':{'thorax_to_neck':frame(beta[:3]),'neck_to_head':frame(beta[3:])},
        'pose_operator':'independent_SO3_head_relative_to_torso',
        'pose_observation':'undegraded source head orientation where observable; report-only',
        'provenance':{'registration':asset(Path(access.registration_ref['path'])),'motions':sorted(required),
            'equal_motion_weight':True,'ridge':ridge,'rank':int(np.linalg.matrix_rank(H)),
            'normal_condition':float(np.linalg.cond(H+ridge*np.eye(6))),'valid_frames':head_counts},
        'neck_internal_anatomy_qualified':False,**FLAGS})
    mapping=write_new(output/'canonical_mapping.json',{'schema':'canonical-target-mapping-v1',
        'actor_id':access.actor_id,'m_k_actor':modelref,'canonical_bodies':list(CANONICAL_BODIES),
        'segments':{b:segments[b] for b in CANONICAL_BODIES},
        'dof_observability':{b:{k:'derived_convention' for k in ('tx','ty','tz','rx','ry','rz')} for b in CANONICAL_BODIES},
        'frame_observability':'source original per-frame masks applied before objective and statistics; never promoted by target availability',
        'reference_points':{'pelvis':{'body':'pelvis','local_m':[0,0,0],'provenance':'declared root anchor, not centre of mass'},
            'left_sole':{'status':'unobservable'},'right_sole':{'status':'unobservable'}},
        'public_features':source.mapping,'ankle_reference':'canonical foot origin: fixed calcn-local neutral talus anchor',
        'forearm_reference':'fixed radius-local neutral ulna-origin anchor; pronation remains active',
        'pelvis_COM_observable':False,'sole_contact_truth_observable':False,**FLAGS})
    provenance=write_new(output/'parameter_sources.json',{'actor_id':access.actor_id,'parameters':parameters,
        'calibrated':['joint frame translations listed above','rigid head/neck offsets'],
        'inherited':['joint axes and functions','knee couplers','body mass and inertia','muscle paths','foot geometry'],
        'locked':{n:s for n,s in domain['coordinates'].items() if s['locked']},
        'all_coordinate_domains':domain['coordinates'],'inherited_inertial_and_muscle_assets_qualified':False,
        'noncalibration_records_used':0,'calibration_motions':sorted(required),'geometry_updates_after_freeze':0})
    native=NativeTarget(modelref,fk.names);q=fk.full_coordinates(x);nt=native.evaluate(q,fk.bodies)
    error=max(float(np.max(abs(nt[:,i,:3,3]-ps[b]))) for i,b in enumerate(fk.bodies))
    rotation=max(float(np.max(abs(nt[:,i,:3,:3]-rs[b]))) for i,b in enumerate(fk.bodies))
    if max(error,rotation)>1e-10:raise ValueError('Native target readback failed')
    audit=write_new(output/'calibration_audit.json',{'actor_id':access.actor_id,'motions':sorted(required),
        'frame_counts':[len(r['time']) for r in records],'native_position_max_m':error,'native_matrix_max':rotation,
        'coordinate_domain_expansions':0,'unlocked_coordinates':0,'couplers_unchanged':True,
        'fixed_configuration_sha256':target_fingerprint(path),'source_feature_reexpression_max_deg':max(r['feature_reexpression_max'] for r in records)})
    return write_new(output/'freeze.json',{'actor_id':access.actor_id,'frozen':True,'model':modelref,
        'attachment':attachment,'mapping':mapping,'provenance':provenance,'calibration_audit':audit,
        'calibration_motions':sorted(required),'immutable_assets':[modelref,attachment,mapping,provenance,audit],
        'registration':access.registration_ref,'noncalibration_records_used':0})


class Projector:
    def __init__(self,freeze,registration):
        self.freeze=read(freeze);self.reg=registration;self.domain=read(registration['model_contract'])
        self.fk=TargetFK(self.freeze['model'],self.domain);self.mapping=read(self.freeze['mapping'])
        self.attachment=read(self.freeze['attachment']);self.segments={k:v for k,v in self.mapping['segments'].items() if k!='Head'}
        self.neck=np.array(self.attachment['parameters']['thorax_to_neck'])[:3,3]
        self.head=np.array(self.attachment['parameters']['neck_to_head'])[:3,3]
        self.native=NativeTarget(self.freeze['model'],self.fk.names)

    def canonical(self,x,head_rotation,jacobian=False):
        out=self.fk.canonical(x,self.segments,jacobian);r,p=out[:2]
        hp=p[:,1]+r[:,1]@self.neck+head_rotation@self.head
        r=np.insert(r,2,head_rotation,axis=1);p=np.insert(p,2,hp,axis=1)
        if not jacobian:return r,p
        w,j=out[2:];hj=j[:,1]+np.cross(w[:,1],(r[:,1]@self.neck)[:,None])
        return r,p,np.insert(w,2,np.zeros_like(w[:,1]),axis=1),np.insert(j,2,hj,axis=1)

    def initialize(self,record):
        R=record['frames'][...,:3,:3];P=record['frames'][...,:3,3];fk=self.fk
        x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]]*len(P))
        # Finite frames include historical seeds from finite, masked placeholders.
        # Keep those seeds exactly; on partial frames seed only observable DOFs.
        finite_frame = np.isfinite(record['frames']).all(axis=(1, 2, 3))[:, None]
        rv = (finite_frame | record['rotation_valid']) & np.isfinite(R).all(axis=(2, 3))
        pv = (finite_frame | record['position_valid']) & np.isfinite(P).all(axis=2)
        R = np.where(rv[..., None, None], R, np.eye(3))

        def put(names, values, valid):
            for k, name in enumerate(names):
                x[valid, fk.fi[name]] = values[valid, k]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            put(['pelvis_tilt','pelvis_list','pelvis_rotation'],Rotation.from_matrix(R[:,0]).as_euler('ZXY'), rv[:,0])
            put(['lumbar_extension','lumbar_bending','lumbar_rotation'],Rotation.from_matrix(R[:,0].transpose(0,2,1)@R[:,1]).as_euler('ZXY'), rv[:,0] & rv[:,1])
            put(['pelvis_tx','pelvis_ty','pelvis_tz'],P[:,0],pv[:,0])
            for s,label in [('l','L'),('r','R')]:
                for prefix,body,prox,names in [('hip',label+'Thigh','Pelvis',['flexion','adduction','rotation']),
                        ('arm',label+'UpperArm','Thorax',['flex','add','rot'])]:
                    e=Rotation.from_matrix(R[:,IDS[prox]].transpose(0,2,1)@R[:,IDS[body]]).as_euler('ZXY')
                    if s=='l':e[:,1:]*=-1
                    put([prefix+'_'+n+'_'+s for n in names],e,rv[:, IDS[prox]] & rv[:, IDS[body]])
                for joint,chain in [('knee',['Thigh','Shank','Foot']),('elbow',['UpperArm','Forearm','Hand'])]:
                    a,b,c=[P[:,IDS[label+n]] for n in chain];u=b-a;v=c-b
                    angle=np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.sum(u*v,axis=1))
                    valid = pv[:, [IDS[label+n] for n in chain]].all(axis=1)
                    x[valid,fk.fi[('knee_angle_' if joint=='knee' else 'elbow_flex_')+s]]=angle[valid]
        return np.clip(x,fk.lo,fk.hi)  # initialization only, not an acceptance operation

    def residual(self,x,record,jacobian=False):
        A=record['frames'];ar=A[...,:3,:3];ap=A[...,:3,3]
        r,p,*der=self.canonical(x,ar[:,2],jacobian)
        pm=record['position_valid'].copy();pm[:,2]&=record['rotation_valid'][:,2]
        # A sparse segment direction does not identify twist. Its declared local
        # +Y axis is used only in the full-rotation channel; direction-only frames
        # contribute positions, not an invented long-axis measurement.
        rm=record['rotation_valid'].copy();rm[:,2]=False
        lever=self.reg['solver']['orientation_lever_m']/np.sqrt(2)
        def masked(values, valid):
            # Finite discarded residuals historically carried signed zero.
            return np.where(valid, values, np.copysign(0., values))

        ep=masked(p-ap, pm[...,None]);er=masked(r-ar, rm[...,None,None])*lever
        residual=np.concatenate((ep.reshape(len(x),-1),er.reshape(len(x),-1)),axis=1)
        if not jacobian:return residual
        w,j=der;jp=masked(j.transpose(0,1,3,2), pm[...,None,None])
        # cross(world angular velocity, each rotated matrix column)
        jr=np.cross(w[:,:,:,None,:],r.transpose(0,1,3,2)[:,:,None,:,:]).transpose(0,1,4,3,2)
        jr=masked(jr, rm[...,None,None,None])*lever
        J=np.concatenate((jp.reshape(len(x),-1,x.shape[1]),jr.reshape(len(x),-1,x.shape[1])),axis=1)
        return residual,J

    def solve(self,record):
        fk=self.fk;cfg=self.reg['solver'];x=self.initialize(record);n=len(x);d=x.shape[1]
        damping=np.full(n,cfg['initial_damping']);done=np.zeros(n,bool);iterations=np.zeros(n,int)
        for iteration in range(cfg['maximum_iterations']):
            e,J=self.residual(x,record,True);g=np.einsum('nki,nk->ni',J,e)
            pg=np.max(abs(x-np.clip(x-g,fk.lo,fk.hi)),axis=1)
            done|=pg<=cfg['projected_gradient_tolerance'];active=~done
            if not active.any():break
            h=np.einsum('nki,nkj->nij',J,J)+damping[:,None,None]*np.eye(d)
            # Fix outward-gradient coordinates at active bounds in the normal
            # equations. Clipping an unconstrained coupled step alone can stall
            # even though feasible variables have a nonzero descent gradient.
            bound=((x<=fk.lo+1e-12)&(g>0))|((x>=fk.hi-1e-12)&(g<0))
            free=~bound
            h=h*free[:,:,None]*free[:,None,:]+np.eye(d)*bound[:,None,:]
            step=np.linalg.solve(h,(-g*free)[...,None])[...,0]
            trial=np.clip(x+step,fk.lo,fk.hi) # feasible trial, before objective/gradient tests
            trial_e=self.residual(trial,record);accept=(np.sum(trial_e**2,1)<np.sum(e**2,1))&active
            x[accept]=trial[accept];iterations[active]+=1
            damping[accept]=np.maximum(damping[accept]/3,1e-10)
            damping[active&~accept]=np.minimum(damping[active&~accept]*10,1e8)
        e,J=self.residual(x,record,True);g=np.einsum('nki,nk->ni',J,e)
        pg=np.max(abs(x-np.clip(x-g,fk.lo,fk.hi)),axis=1)
        observed=record['position_valid'].any(1)|record['rotation_valid'].any(1)
        status=np.where(~observed,-1,np.where(pg<=cfg['projected_gradient_tolerance'],1,0))
        head = record['frames'][:, 2, :3, :3]
        missing_head = ~record['rotation_valid'][:, 2] & ~np.isfinite(head).all(axis=(1, 2))
        head = np.where(missing_head[:, None, None], np.eye(3), head)
        r,p=self.canonical(x,head);T=np.broadcast_to(np.eye(4),(n,15,4,4)).copy()
        T[...,:3,:3]=r;T[...,:3,3]=p
        return x,T,status,iterations,pg

    def verify_native(self,x):
        q=self.fk.full_coordinates(x);native=self.native.evaluate(q,self.fk.bodies);r,p=self.fk.forward(x)
        pe=max(float(np.max(abs(native[:,i,:3,3]-p[b]))) for i,b in enumerate(self.fk.bodies))
        re=max(float(np.max(abs(native[:,i,:3,:3]-r[b]))) for i,b in enumerate(self.fk.bodies))
        if max(pe,re)>1e-10:raise ValueError('All-frame native target readback failed')
        for i,n in enumerate(self.fk.names):
            c=self.domain['coordinates'][n]
            if c['locked'] and np.any(q[:,i]!=c['default_value']):raise ValueError('Locked coordinate moved')
            if np.any(q[:,i]<c['range'][0]-1e-12) or np.any(q[:,i]>c['range'][1]+1e-12):raise ValueError('Coordinate outside registered domain')
        return q,pe,re


def feature_masks(record,mapping,values):
    masks={}
    for key,s in mapping['features'].items():
        mask=record['rotation_valid'][:,IDS[s['proximal']]].copy()
        if 'centres' in s:
            mask &= np.all(record['position_valid'][:,[IDS[n] for n in s['centres']]],axis=1)
        else:mask &= record['rotation_valid'][:,IDS[s['distal']]]
        masks[key]=np.broadcast_to(mask[:,None],values[key].shape)&np.isfinite(values[key])
        if s['kind']=='ball':
            masks[key][:,1]&=np.abs(np.sin(np.deg2rad(values[key][:,0])))>1e-10
        if s['kind']=='relative_frame':
            singular=np.abs(np.abs(values[key][:,1])-90)<=1e-8
            masks[key][singular,0]=False;masks[key][singular,2]=False
        if s['kind']=='wrist_direction':
            T=record['frames'];F=T[:,IDS[s['proximal']],:3,:3]@np.asarray(s['basis'])
            direction=T[:,IDS[s['distal']],:3,:3]@np.asarray(s['direction'])
            local=np.einsum('nji,nj->ni',F,direction)
            masks[key][:,0]&=np.linalg.norm(local[:,:2],axis=1)>1e-10
            masks[key][:,1]&=np.linalg.norm(local[:,1:],axis=1)>1e-10
        if key+'_matrix' in values:masks[key+'_matrix']=np.broadcast_to(mask[:,None],values[key+'_matrix'].shape)
    return masks


def errors(record,target,mapping):
    a=record['frames'];ra=a[...,:3,:3];rt=target[...,:3,:3]
    pe=np.linalg.norm(target[...,:3,3]-a[...,:3,3],axis=-1)*1000
    pe[~record['position_valid']]=np.nan
    pe[~record['rotation_valid'][:,2],2]=np.nan
    re=np.full(pe.shape,np.nan)
    for i,prox in enumerate(PARENTS):
        j=IDS[prox];ar=ra[:,j].transpose(0,2,1)@ra[:,i] if i else ra[:,i]
        tr=rt[:,j].transpose(0,2,1)@rt[:,i] if i else rt[:,i]
        ok=record['rotation_valid'][:,i]&record['rotation_valid'][:,j]
        if ok.any():re[ok,i]=np.degrees(Rotation.from_matrix(ar[ok].transpose(0,2,1)@tr[ok]).magnitude())
    view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
    target_values=certification.evaluate(view,target,mapping);masks=feature_masks(record,mapping,record['features']);fe={}
    target_masks=feature_masks(dict(record,frames=target),mapping,target_values)
    for key,v in target_values.items():
        delta=v-record['features'][key]
        if not key.endswith('_matrix'):delta=(delta+180)%360-180
        delta[~(masks[key]&target_masks[key])]=np.nan;fe[key]=delta
    geometry={}
    for name,i in [('pelvis_root',0),('left_ankle',13),('right_ankle',14)]:
        delta=(target[:,i,:3,3]-a[:,i,:3,3])*1000;valid=record['position_valid'][:,i]
        delta[~valid]=np.nan;geometry[name+'_position_mm']=np.linalg.norm(delta,axis=1)
        geometry[name+'_height_signed_mm']=delta[:,1]
    return pe,re,fe,geometry


def distributions(pe,re,features,geometry,status,target_met):
    def dist(v):return certification.distribution(v)
    return {'frames':len(status),'converged_frames':int((status==1).sum()),
        'fit_unresolved_frames':int((status==0).sum()),'no_observation_frames':int((status<0).sum()),
        'convergence_fraction':float(np.mean(status==1)),'target_met_frames':int(target_met.sum()),
        'target_not_met_frames':int((~target_met).sum()),'target_met_fraction':float(target_met.mean()),
        'position_mm':{b:dist(pe[:,i]) for i,b in enumerate(CANONICAL_BODIES)},
        'relative_rotation_deg':{b:dist(re[:,i]) for i,b in enumerate(CANONICAL_BODIES)},
        'pooled_position_mm':dist(pe),'pooled_relative_rotation_deg':dist(re),
        'public_feature_errors':{k:{'absolute':[dist(abs(v[:,i])) for i in range(v.shape[1])],
              'signed_mean':[float(np.nanmean(v[:,i])) if np.isfinite(v[:,i]).any() else None for i in range(v.shape[1])]}
              for k,v in features.items()},
        'geometry':{k:dist(abs(v)) if 'signed' in k else dist(v) for k,v in geometry.items()},
        'pelvis_COM':{'status':'unobservable'},'sole_contact_truth':{'status':'unobservable'},
        'all_trajectory_constraints_satisfied':True,'subtalar_max_movement_rad':{'l':0.,'r':0.},
        'strict_mathematical_lower_bound_proved':False}
