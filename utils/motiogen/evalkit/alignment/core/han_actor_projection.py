"""Han three-action scope wrapper of the frozen v3 geometry/readout equations.

Only arity and equal-motion normalization differ: 1/3 replaces 1/2. The solver,
joint domains, ridge, physical axes and foot frames are unchanged. No validation
record is accepted. The original two-action implementation remains byte-frozen.
"""
from pathlib import Path
import copy
import xml.etree.ElementTree as ET
import numpy as np
from ._io import read,asset,verify_asset,write_new
from .handoff_contract import CANONICAL_BODIES,FLAGS,target_fingerprint,verify_model
from .target_kinematics import TargetFK,NativeTarget
from .actor_projection import frame,equal_motion_mean,_distance,_anchor
from .actor_projection_v2 import proper_rotation
from .han_kxdev_access import ACTORS

def calibrate(access, source, records, output):
    """Exactly three registered calibration records; exclusively creates NEW files."""
    output=Path(output).resolve()
    if not output.is_relative_to(Path(access.registration_ref['path']).resolve().parent):
        raise PermissionError('pilot_output_outside_registered_run')
    output.mkdir(parents=True,exist_ok=False)
    required={m for m,r in access.rows.items() if r['role']=='calibration'}
    if access.phase!='calibration' or {r['motion_id'] for r in records}!=required or len(records)!=3:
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
        y=T[:,2,:3,3]-T[:,1,:3,3];H+=np.einsum('nij,nik->jk',A,A)/len(A)/len(records)
        g+=np.einsum('nij,ni->j',A,y)/len(A)/len(records);head_counts.append(int(ok.sum()))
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


def calibrate_nonfoot_frames(records,expected):
    """Exactly v2's non-foot equal-motion SO(3) mean; v1 feet stay identity."""
    if len(records)!=3 or len(set(expected))!=3 or {r['motion_id'] for r in records}!=set(expected) or any(r['role']!='calibration' for r in records):raise PermissionError('exact_three_calibration_motions_required')
    segments={}
    for j,name in enumerate(CANONICAL_BODIES):
        if name in ('Head','LFoot','RFoot'):
            segments[name]=dict(rotation=np.eye(3).tolist(),status='inherited_v1_foot' if name.endswith('Foot') else 'independent_head_pose',counts=[0,0,0]);continue
        H=np.zeros((3,3));counts=[]
        for r in records:
            valid=r['rotation_valid'][:,j];counts.append(int(valid.sum()))
            if valid.any():H+=(r['v1_target'][valid,j,:3,:3].transpose(0,2,1)@r['frames'][valid,j,:3,:3]).mean(0)/len(records)
        C,s=proper_rotation(H) if all(counts) else (np.eye(3),np.zeros(3))
        segments[name]=dict(rotation=C.tolist(),counts=counts,singular_values=s.tolist(),status='calibrated_observable_tracking_SO3' if all(counts) else 'inherited_unobservable_full_rotation')
    return dict(schema='fixed-nonfoot-local-frames-v3',calibration_motions=list(expected),motion_weights=[1/len(records)]*len(records),validation_frames_used=0,segments=segments,physical_joint_axes_changed=False)


def freeze_readout(output,actor,geometry_ref,conventions,registration,reuse=False):
    """New version/path identity, byte-identical physical geometry and locks."""
    output=Path(output).resolve()
    if actor not in ACTORS or not output.is_relative_to(Path(registration['path']).resolve().parent):raise PermissionError('v3_external_output_and_development_scope_only')
    reg=read(registration);old=read(geometry_ref);row=next(r for r in reg['actors'] if r['actor_id']==actor)
    required={m['motion_id'] for m in row['motions'] if m['role']=='calibration'}
    if old['actor_id']!=actor or not old['frozen'] or set(old['calibration_motions'])!=required:raise PermissionError('v3_geometry_calibration_identity')
    if not reuse and (set(conventions['calibration_motions'])!=required or conventions['validation_frames_used']!=0):raise PermissionError('v3_readout_calibration_identity')
    verify_asset(old['model'])
    if verify_model(old['model']['path'],read(reg['model_contract'])):raise PermissionError('v3_native_domain_and_locks_required')
    output.mkdir(parents=True,exist_ok=False)
    modelpath=output/'M_K_actor.osim';verify_asset(old['model']);modelpath.write_bytes(Path(old['model']['path']).read_bytes());model=asset(modelpath)
    mapping=copy.deepcopy(read(old['mapping']));head=copy.deepcopy(read(old['attachment']))
    if reuse:
        cref=write_new(output/'local_frame_conventions.json',dict(inherited_frozen_nonfoot_and_v1_foot=True,source=geometry_ref,calibration_motions=old['calibration_motions'],validation_frames_used=0))
    else:
        cref=write_new(output/'local_frame_conventions.json',conventions)
        for name,spec in mapping['segments'].items():
            frame=np.array(spec['local_frame']);frame[:3,:3]=frame[:3,:3]@np.array(conventions['segments'][name]['rotation']);spec['local_frame']=frame.tolist()
        C=np.array(conventions['segments']['Thorax']['rotation']);neck=np.array(head['parameters']['thorax_to_neck']);neck[:3,3]=C.T@neck[:3,3];head['parameters']['thorax_to_neck']=neck.tolist()
    mapping.update(m_k_actor=model,version='v3',local_frame_calibration=cref,foot_frame_policy='v1 local frame; no foot Wahba',independent_axial_rotation_promoted=False)
    head.update(m_k_actor=model,version='v3');head['provenance'].update(v3_source=geometry_ref,v3_conventions=cref,geometry_recalibrated=False)
    mr=write_new(output/'canonical_mapping.json',mapping);hr=write_new(output/'head_neck_attachment.json',head)
    pr=write_new(output/'parameter_sources.json',dict(actor_id=actor,version='v3',geometry_source=geometry_ref,local_frame_source=cref,
        calibrated=['three-motion source segment lengths and anchor means inherited from geometry source','observable non-foot readout frames'],
        inherited=['native joint axes and knee functions','mass, inertia and muscle paths; not qualified','v1 foot frames'],
        locked=['all original locked coordinates including subtalar'],calibration_motions=old['calibration_motions'],noncalibration_records_used=0,reused_pilot_geometry=reuse,**FLAGS))
    return write_new(output/'freeze.json',dict(actor_id=actor,version='v3',variant='subtalar_locked',frozen=True,model=model,attachment=hr,mapping=mr,provenance=pr,
        calibration_motions=old['calibration_motions'],registration=registration,immutable_assets=[model,hr,mr,pr,cref,geometry_ref],noncalibration_records_used=0,**FLAGS))
