"""Calibration-only dimensional estimates and anatomical/template separation."""
from itertools import combinations
from pathlib import Path
import copy
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from ..artifacts import asset, write_new
from ..core._io import read
from ..core.actor_projection import Projector, frame
from ..core.handoff_contract import CANONICAL_BODIES, FLAGS, verify_model
from ..core.target_kinematics import TargetFK, NativeTarget
from ...k.actor_prior.contract import apply as apply_contract
from .access import validate_calibration
from . import VERSION

IDS = {n:i for i,n in enumerate(CANONICAL_BODIES)}
GEOMETRY = '/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/geometry'
LONG_BONES = [(body+'_'+s, label+a, label+b, parent+'_'+s, child+'_'+s)
    for s,label in [('l','L'),('r','R')]
    for body,a,b,parent,child in [
        ('femur','Thigh','Shank','femur','tibia'),
        ('tibia','Shank','Foot','tibia','talus'),
        ('humerus','UpperArm','Forearm','humerus','ulna'),
        ('radius','Forearm','Hand','ulna','hand')]]


def osim():
    import opensim as o
    o.Logger.removeFileSink(); o.Logger.setLevelString('error')
    o.ModelVisualizer.addDirToGeometrySearchPaths(GEOMETRY)
    return o


def save_model(model, path):
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    if not model.printToXML(str(path)): raise RuntimeError('native_model_serialization_failed')
    return asset(path)


def positive_ratio(numerator, denominator, name):
    value = float(numerator) / float(denominator)
    if not np.isfinite(value) or value <= 0 or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError('nonpositive_anatomical_ruler/' + name)
    return value


def measured_ruler(records, names, operator):
    """Equal motions, equal valid frames within each registered calibration."""
    means=[];counts=[]
    ids=[IDS[n] for n in names]
    for rec in records:
        good=rec['position_valid'][:,ids].all(1)
        P=rec['frames'][...,:3,3][:,ids]
        good &= np.isfinite(P).all((1,2))
        if not good.any():raise ValueError('unobservable_ruler/' + ','.join(names))
        values=np.asarray(operator(P[good]),float)
        if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('invalid_ruler_measurement')
        means.append(float(values.mean()));counts.append(int(good.sum()))
    return float(np.mean(means)),dict(nodes=names,motion_means_m=means,valid_frames=counts,motion_weights=[1/len(records)]*len(records))


def anatomical_rulers(records, fk, receipt, family, model_path):
    """Positive cross-joint rulers. No surface-cloud matrix inversion or height."""
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps=fk.forward(x);scales={};estimates={};lengths=[];ratios={}
    distance=lambda P:np.linalg.norm(P[:,1]-P[:,0],axis=-1)
    for body,a,b,pa,pb in LONG_BONES:
        observed,detail=measured_ruler(records,[a,b],distance)
        template=float(np.linalg.norm(ps[pb][0]-ps[pa][0]))
        lengths.append(dict(body=body,length_m=observed,template_length_m=template,
                            ratio=positive_ratio(observed,template,body),measurement=detail))
    for group in ('femur','tibia','humerus','radius'):
        left,right=[next(r for r in lengths if r['body']==group+'_'+s) for s in ('l','r')]
        value=positive_ratio((left['length_m']+right['length_m'])/2,
                             (left['template_length_m']+right['template_length_m'])/2,group)
        ratios[group]=value
        for side in ('l','r'):
            b=group+'_'+side;scales[b]=np.full(3,value)
            estimates[b]=dict(source='bilateral_mean_cross_joint_length',left=left,right=right,
                left_minus_right_m=left['length_m']-right['length_m'],
                left_minus_right_ratio=left['ratio']-right['ratio'],scales=scales[b].tolist())
    prior=float(np.exp(np.mean(np.log(list(ratios.values())))))
    hip_width,hip_detail=measured_ruler(records,['LThigh','RThigh'],distance)
    template_hip_width=float(np.linalg.norm(ps['femur_r'][0]-ps['femur_l'][0]))
    hip_z=positive_ratio(hip_width,template_hip_width,'hip_width')
    H,detail=measured_ruler(records,['LThigh','RThigh','LUpperArm','RUpperArm'],
        lambda P:np.linalg.norm((P[:,2]+P[:,3]-P[:,0]-P[:,1])/2,axis=-1))
    hip=(ps['femur_l'][0]+ps['femur_r'][0])/2
    shoulder=(ps['humerus_l'][0]+ps['humerus_r'][0])/2
    back=ps['torso'][0]
    template_trunk_height=float(shoulder[1]-hip[1])
    sy=positive_ratio(H,template_trunk_height,'shared_hip_to_shoulder_y')
    scales['pelvis']=np.array([np.sqrt(sy*hip_z),sy,hip_z])
    estimates['pelvis']=dict(source='shared_cross_joint_trunk_y; hip_width_z; geometric_mean_x',
        measurement=hip_detail,height_measurement=detail,observed_width_m=hip_width,
        template_width_m=template_hip_width,H_obs_m=H,template_hip_to_acromial_m=template_trunk_height,
        shared_trunk_y=sy,scales=scales['pelvis'].tolist(),surface_markers_used=False)
    width,wd=measured_ruler(records,['LUpperArm','RUpperArm'],distance)
    tw=float(np.linalg.norm(ps['humerus_r'][0]-ps['humerus_l'][0]))
    sz=positive_ratio(width,tw,'shoulder_width');scales['torso']=np.array([np.sqrt(sy*sz),sy,sz])
    estimates['torso']=dict(source='shared_cross_joint_trunk_y; shoulder_width_z; geometric_mean_x',
        height_measurement=detail,shoulder_width_measurement=wd,H_obs_m=H,
        scaled_pelvis_to_back_m=sy*float(back[1]-hip[1]),template_back_to_acromial_m=float(shoulder[1]-back[1]),
        template_hip_to_acromial_m=template_trunk_height,shared_trunk_y=sy,
        observed_width_m=width,template_width_m=tw,scales=scales['torso'].tolist(),surface_markers_used=False)
    # Heel-to-toe marker pairs are used only where explicitly registered homologues exist.
    groups=definitions(receipt,family);xml=ET.parse(model_path)
    markers={m.get('name'):np.fromstring(m.findtext('location'),sep=' ') for m in xml.findall('.//MarkerSet/objects/Marker')}
    foot=[]
    for side in ('l','r'):
        pairs=groups['calcn_'+side]['markers']
        if len(pairs)==2:
            a,b=pairs;observed=float(np.linalg.norm(np.asarray(a['local_position_m'])-np.asarray(b['local_position_m'])))
            template=float(np.linalg.norm(markers[a['target']]-markers[b['target']]))
            foot.append(dict(side=side,pair=[a['source'],b['source']],target_pair=[a['target'],b['target']],
                             observed_length_m=observed,template_length_m=template,ratio=positive_ratio(observed,template,'heel_to_toe')))
    foot_scale=positive_ratio(np.mean([r['observed_length_m'] for r in foot]),np.mean([r['template_length_m'] for r in foot]),'bilateral_foot') if len(foot)==2 else ratios['tibia']
    for side in ('l','r'):
        for body,parent in [('ulna','radius'),('patella','femur'),('hand','radius'),('talus','tibia')]:
            name=body+'_'+side;scales[name]=np.full(3,ratios[parent]);estimates[name]=dict(source='inherits_'+parent,scales=scales[name].tolist())
        for body in ('calcn','toes'):
            name=body+'_'+side;scales[name]=np.full(3,foot_scale)
            estimates[name]=dict(source='bilateral_clean_heel_to_toe_scalar' if len(foot)==2 else 'tibia_scalar_prior',
                                 homologues=foot,scales=scales[name].tolist(),anisotropic_foot_fit=False)
    if any(not np.isfinite(v).all() or np.any(v<=0) for v in scales.values()):raise ValueError('invalid_body_scale')
    return scales,dict(prior=prior,prior_formula='geometric_mean_four_bilateral_long_bone_ratios',
                       long_bones=lengths,estimates=estimates,failures=[],height_used=False)


def rigid_readout(source_local, physical_local, rotation_observable=True):
    """Return body<-source frame. The physical skeleton is never edited."""
    a, b = np.asarray(source_local,float), np.asarray(physical_local,float)
    ac, bc = a.mean(0), b.mean(0); aa, bb = a-ac, b-bc
    h = aa.T@bb; u,s,vt = np.linalg.svd(h)
    rank = int(np.sum(s > max(1e-12, s[0]*1e-6)))
    if not rotation_observable:
        R = np.eye(3); status = 'source_rotation_unobservable_declared_chart_inherited'
    elif rank >= 2:
        correction = np.diag([1.,1.,np.linalg.det(vt.T@u.T)])
        R = vt.T@correction@u.T
        status = 'landmark_rigid_registration'
    elif rank == 1:
        j = np.argmax(np.linalg.norm(aa,axis=1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            R = Rotation.align_vectors(bb[j:j+1],aa[j:j+1])[0].as_matrix()
        status = 'direction_only_minimum_rotation_unobserved_twist_inherited'
    else:
        R = np.eye(3); status = 'translation_only_declared_rotation_inherited'
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = bc-R@ac
    return T, dict(rank=rank, singular_values=s.tolist(), status=status,
        landmark_RMS_m=float(np.sqrt(np.mean(np.sum((a@R.T+T[:3,3]-b)**2,axis=1)))))


def body_points(fk, x):
    rs, ps = fk.forward(x)
    return rs,ps


def local_point(rs,ps,body,point):
    return rs[body][0].T@(point-ps[body][0])


def definitions(receipt, family):
    """Only explicit homologues; unspecified skin markers never get guessed.

    Optical landmarks and estimated joint centers remain source proxies. BVH
    ToeBase corresponds to the MTP origin, never to a toe-tip marker.
    """
    groups = {'pelvis':dict(canonical='Pelvis', nodes=['LThigh','RThigh'], markers=[]),
              'torso':dict(canonical='Thorax', nodes=['LUpperArm','RUpperArm'], markers=[])}
    for body,a,b,_,_ in LONG_BONES:
        groups[body] = dict(canonical=a,nodes=[a,b],markers=[])
    landmarks = {v['source_name']:v for v in receipt.get('landmarks',{}).values()}
    marker_map = ([('pelvis','pelvis_l_asis','LASI'),('pelvis','pelvis_r_asis','RASI'),
        ('pelvis','pelvis_l_psis','LPSI'),('pelvis','pelvis_r_psis','RPSI'),
        ('torso','trunk_c7','C7'),('torso','trunk_manu','CLAV')]
        if family == 'han_native_17' else
        [('pelvis',n,n) for n in ('LASI','RASI','LPSI','RPSI')]+[('torso',n,n) for n in ('C7','CLAV')])
    for body,source,target in marker_map:
        if source in landmarks:
            groups[body]['markers'].append(dict(source=source,target=target,**landmarks[source]))
    for side,label in [('l','L'),('r','R')]:
        group = dict(canonical=label+'Foot', nodes=[label+'Foot'], markers=[])
        if family == 'bvh65':
            group['bvh_toebase'] = ('Left' if side=='l' else 'Right')+'ToeBase'
        else:
            names = [(side+'_foot_heel',label+'CAL'),(side+'_foot_toe',label+'TOE')] if family=='han_native_17' else [(label+'HEE',label+'CAL'),(label+'TOE',label+'TOE')]
            for source,target in names:
                if source in landmarks: group['markers'].append(dict(source=source,target=target,**landmarks[source]))
        groups['calcn_'+side] = group
        groups['hand_'+side] = dict(canonical=label+'Hand',nodes=[label+'Hand'],markers=[])
    return groups


def point_clouds(groups, records, receipt, basis, fk, model_path):
    """Use only calibration pose arrays and already-certified A geometry."""
    x = np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps = fk.forward(x)
    node_bodies = {'LThigh':'femur_l','RThigh':'femur_r','LShank':'tibia_l','RShank':'tibia_r',
        'LFoot':'talus_l','RFoot':'talus_r','LUpperArm':'humerus_l','RUpperArm':'humerus_r',
        'LForearm':'ulna_l','RForearm':'ulna_r','LHand':'hand_l','RHand':'hand_r'}
    xml = ET.parse(model_path)
    markers = {m.get('name'):np.fromstring(m.findtext('location'),sep=' ') for m in xml.findall('.//MarkerSet/objects/Marker')}
    result = {}
    for body,g in groups.items():
        canonical = g['canonical']; j = IDS[canonical]
        target = [local_point(rs,ps,body,ps[node_bodies[n]][0]) for n in g['nodes']]
        target += [markers[m['target']] for m in g['markers']]
        if g.get('bvh_toebase'):
            target.append(local_point(rs,ps,body,ps['toes_'+body[-1]][0]))
        per_motion=[]; measured=[]; counts=[]; rotation_counts=[]
        for rec in records:
            T=rec['frames'][:,j]; good=rec['position_valid'][:,j].copy()
            points=[]
            for n in g['nodes']:
                k=IDS[n];good=good&rec['position_valid'][:,k]
                points.append(np.einsum('nji,nj->ni',T[:,:3,:3],rec['frames'][:,k,:3,3]-T[:,:3,3]))
            for m in g['markers']:
                # Source canonical charts postmultiply by the declared basis.
                points.append(np.broadcast_to(basis.T@np.asarray(m['local_position_m']), (len(T),3)))
            if g.get('bvh_toebase'):
                sk=receipt['geometry'];i=sk['names'].index(g['bvh_toebase'])
                points.append(np.broadcast_to(basis.T@np.asarray(sk['offsets_m'][i]),(len(T),3)))
            P=np.stack(points,1);good &= np.isfinite(P).all((1,2));counts.append(int(good.sum()))
            rotation_counts.append(int(np.sum(good&rec['rotation_valid'][:,j])))
            if not good.any():raise ValueError('unobservable_required_calibration_cloud/'+body)
            per_motion.append(P[good].mean(0))
            measured.append([float(np.mean(np.sum((P[good,a]-P[good,b])**2,axis=-1))) for a,b in combinations(range(P.shape[1]),2)])
        result[body]=dict(target=np.asarray(target),source=np.mean(per_motion,axis=0),distance2=np.mean(measured,axis=0),counts=counts,rotation_counts=rotation_counts)
    return result


def trunk_translation(records,fk,name,body,nodes,rotation):
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps=fk.forward(x)
    body_for={'LThigh':'femur_l','RThigh':'femur_r','LUpperArm':'humerus_l','RUpperArm':'humerus_r'}
    physical=np.mean([local_point(rs,ps,body,ps[body_for[n]][0]) for n in nodes],axis=0)
    means=[];counts=[];j=IDS[name];ids=[IDS[n] for n in nodes]
    for r in records:
        valid=r['position_valid'][:,[j,*ids]].all(1)&r['rotation_valid'][:,j]
        if not valid.any():raise ValueError('unobservable_trunk_readout/'+name)
        T=r['frames'][valid,j];P=r['frames'][...,:3,3][valid][:,ids].mean(1)
        local=np.einsum('nji,nj->ni',T[:,:3,:3],P-T[:,:3,3])
        means.append(local.mean(0));counts.append(int(valid.sum()))
    observed=np.mean(means,axis=0);translation=physical-rotation@observed
    return translation,dict(source='bilateral_joint_proxy_centroid',nodes=nodes,valid_frames=counts,
        source_local_centroid_m=observed.tolist(),physical_local_centroid_m=physical.tolist(),
        rotation_source='v3_nonfoot_Wahba',local_translation_m=translation.tolist())


def initial_readouts(records,fk):
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps=fk.forward(x);segments={};details={}
    for name,body,nodes in [('Pelvis','pelvis',['LThigh','RThigh']),('Thorax','torso',['LUpperArm','RUpperArm'])]:
        p,detail=trunk_translation(records,fk,name,body,nodes,np.eye(3))
        segments[name]=dict(body=body,local_frame=frame(p));details[name]=detail
    for side,label in [('l','L'),('r','R')]:
        for name,body in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]:
            b=body+'_'+side;p=np.zeros(3)
            if name=='Forearm':p=local_point(rs,ps,b,ps['ulna_'+side][0])
            if name=='Foot':p=local_point(rs,ps,b,ps['talus_'+side][0])
            segments[label+name]=dict(body=b,local_frame=frame(p))
    return segments,details


def calibrate(source, records, output, protocol_ref):
    access=source.access;actor=access.actor_id
    expected=sorted(m for m,r in access.rows.items() if r['role']=='calibration')
    validate_calibration(actor,records,expected)
    if access.phase!='calibration':raise PermissionError('calibration_after_freeze')
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    reg=access.registration;domain=read(reg['model_contract']);o=osim()
    model=o.Model(reg['base_model']['path']);apply_contract(model,domain)
    model.setName(actor.replace('/','__')+'_protocol_d_v2')
    initial=save_model(model,dest/'registered_base.osim');base=TargetFK(initial,domain)
    native=getattr(source,'native',source);receipt=getattr(native,'receipt',None)
    if receipt is None:receipt=read(source.actor['actor_receipt'])
    family=source.mapping['family'];basis=np.asarray(getattr(native,'basis',np.eye(3)))
    scales,estimation=anatomical_rulers(records,base,receipt,family,initial['path'])
    estimate_ref=write_new(dest/'scale_estimation.json',dict(schema=VERSION+'-scales',actor_id=actor,
        **estimation,calibration_motions=expected,validation_frames_used=0))
    all_bodies=[model.getBodySet().get(i).getName() for i in range(model.getBodySet().getSize())]
    if set(scales)!=set(all_bodies):raise ValueError('all_22_body_scales_required')
    ss=o.ScaleSet()
    for body in all_bodies:
        s=o.Scale();s.setSegmentName(body);s.setScaleFactors(o.Vec3(*scales[body]));s.setApply(True);ss.cloneAndAppend(s)
    state=model.initSystem()
    if not model.scale(state,ss,True,-1.):raise RuntimeError('native_scale_failed')
    modelref=save_model(model,dest/'M_K_actor.osim')
    issues=verify_model(modelref['path'],domain)
    if issues:raise ValueError('scaled_model_contract_changed: '+str(issues))
    fk=TargetFK(modelref,domain)
    segments,readout=initial_readouts(records,fk)
    segments['Head']=dict(body='attachment:head',local_frame=frame())
    H=np.zeros((6,6));v=np.zeros(6);counts=[]
    for rec in records:
        good=rec['position_valid'][:,1]&rec['position_valid'][:,2]&rec['rotation_valid'][:,1]&rec['rotation_valid'][:,2]
        if not good.any():raise ValueError('unobservable_head_attachment')
        T=rec['frames'][good];A=np.concatenate((T[:,1,:3,:3],T[:,2,:3,:3]),axis=2)
        y=T[:,2,:3,3]-T[:,1,:3,3]
        H+=np.einsum('nij,nik->jk',A,A)/len(A)/len(records)
        v+=np.einsum('nij,ni->j',A,y)/len(A)/len(records);counts.append(int(good.sum()))
    beta=np.linalg.solve(H+1e-6*np.eye(6),v)
    attachment=write_new(dest/'head_neck_attachment.json',dict(schema='head-neck-attachment-v1',version=VERSION,actor_id=actor,m_k_actor=modelref,
        fixed=True,estimated_per_motion=False,parameters=dict(thorax_to_neck=frame(beta[:3]),neck_to_head=frame(beta[3:])),
        reference='canonical Thorax readout frame, not physical torso origin',new_mass_body=False,
        provenance=dict(calibration_motions=expected,valid_frames=counts,ridge=1e-6,validation_frames_used=0),**FLAGS))
    provisional_mapping=write_new(dest/'initial_mapping.json',dict(segments={k:segments[k] for k in CANONICAL_BODIES}))
    provisional=write_new(dest/'geometry_freeze.json',dict(model=modelref,mapping=provisional_mapping,attachment=attachment,variant='subtalar_locked'))
    settings=copy.deepcopy(reg);settings['solver']['maximum_iterations']=24
    projector=AnatomicalProjector(provisional,settings)
    calibration_fit=[]
    for index,record in enumerate(records):
        frames=[];statuses=[]
        for lo in range(0,len(record['time']),256):
            part={k:v[lo:lo+256] if isinstance(v,np.ndarray) and len(v)==len(record['time']) else v for k,v in record.items()}
            _,T,status,_,_=projector.solve(part);frames.append(T);statuses.append(status)
        record['v1_target']=np.concatenate(frames)
        path=dest/('calibration_template_%d.npz'%index)
        with path.open('xb') as h:np.savez_compressed(h,time=record['time'],target_transforms=record['v1_target'],status=np.concatenate(statuses))
        calibration_fit.append(asset(path))
        print(actor,'v3_readout_calibration',index+1,'/',len(records),flush=True)
    if actor.startswith('han/'):
        from ..core.han_actor_projection import calibrate_nonfoot_frames
    else:
        from ..core.development_projection_v3 import calibrate_nonfoot_frames
    conventions=calibrate_nonfoot_frames(records,expected)
    for name,spec in segments.items():
        L=np.asarray(spec['local_frame']);L[:3,:3]=L[:3,:3]@np.asarray(conventions['segments'][name]['rotation'])
        spec['local_frame']=L.tolist()
    # Refit only the observation-frame origins after rotation; physical frames stay frozen.
    for name,body,nodes in [('Pelvis','pelvis',['LThigh','RThigh']),('Thorax','torso',['LUpperArm','RUpperArm'])]:
        L=np.asarray(segments[name]['local_frame'])
        L[:3,3],detail=trunk_translation(records,fk,name,body,nodes,L[:3,:3])
        segments[name]['local_frame']=L.tolist();readout[name]=detail
    conventions['calibration_target_arrays']=calibration_fit
    cref=write_new(dest/'local_frame_conventions.json',conventions)
    mapping=write_new(dest/'canonical_mapping.json',dict(schema='canonical-target-mapping-v1',version=VERSION,actor_id=actor,m_k_actor=modelref,
        canonical_bodies=list(CANONICAL_BODIES),segments={k:segments[k] for k in CANONICAL_BODIES},public_features=source.mapping,
        reference_points={'pelvis':{'body':'pelvis','local_m':np.asarray(segments['Pelvis']['local_frame'])[:3,3].tolist()},'left_sole':{'status':'proxy'},'right_sole':{'status':'proxy'}},
        readout_fit=readout,local_frame_calibration=cref,foot_frame_policy='v1 local frame; no foot Wahba',physical_joint_anchor_overwrites=0,validation_frames_used=0,**FLAGS))
    provenance=write_new(dest/'parameter_sources.json',dict(schema=VERSION+'-parameters',actor_id=actor,scales={k:v.tolist() for k,v in scales.items()},
        scale_estimation=estimate_ref,scale_application='OpenSim Model.scale(state, ScaleSet, True, -1)',geometry_scale_applications=1,
        body_mass_policy='template fractions retained; physical dimensions and inertia scaled',
        calibration_motions=expected,validation_frames_used=0,height_used=False,physical_anchor_policy='native_scaled_template_only',**FLAGS))
    ref=write_new(dest/'freeze.json',dict(schema=VERSION+'-freeze',version=VERSION,variant='subtalar_locked',actor_id=actor,
        frozen=True,model=modelref,mapping=mapping,attachment=attachment,provenance=provenance,protocol=protocol_ref,
        registration=access.registration_ref,calibration_motions=expected,validation_frames_used=0,
        immutable_assets=[modelref,mapping,attachment,provenance,estimate_ref,cref,provisional_mapping,provisional,*calibration_fit,protocol_ref],**FLAGS))
    return ref


class AnatomicalProjector(Projector):
    """The old bounded solver, with initialization in physical body frames."""
    def initialize(self,record):
        corrected=dict(record);T=record['frames'].copy()
        for name,spec in self.segments.items():
            j=IDS[name];L=np.asarray(spec['local_frame'])
            inverse = np.linalg.inv(L)
            source = record['frames'][:, j]
            finite = np.isfinite(source).all(axis=(1, 2))
            # Keep the original GEMM accumulation order on ordinary samples.
            T[finite, j] = source[finite] @ inverse
            partial = source[~finite]
            rotation = partial[:, :3, :3]
            T[~finite, j, :3, :3] = rotation @ inverse[:3, :3]
            offset = inverse[:3, 3]
            if np.any(offset):
                T[~finite, j, :3, 3] = partial[:, :3, 3] + rotation @ offset
        corrected['frames']=T
        return super().initialize(corrected)


def derive_mx(freeze_ref, output, mass=None):
    frozen=read(freeze_ref)
    if frozen.get('version')!=VERSION:raise PermissionError('v2_scaled_parent_required')
    p=read(frozen['provenance'])
    if p['geometry_scale_applications']!=1:raise ValueError('single_geometry_scale_required')
    tree=ET.parse(frozen['model']['path']);before=copy.deepcopy(tree)
    bodies=tree.findall('.//BodySet/objects/Body');total=sum(float(b.findtext('mass')) for b in bodies)
    target=total if mass is None else float(mass)
    if not np.isfinite(target) or target<=0:raise ValueError('invalid_target_mass')
    alpha=target/total;rows=[]
    for b in bodies:
        old_mass=float(b.findtext('mass'));I=np.fromstring(b.findtext('inertia'),sep=' ')*alpha
        matrix=np.array([[I[0],I[3],I[4]],[I[3],I[1],I[5]],[I[4],I[5],I[2]]]);eig=np.linalg.eigvalsh(matrix)
        if eig.min()<=0 or eig.max()>eig.sum()-eig.max()+1e-12:raise ValueError('invalid_scaled_inertia/'+b.get('name'))
        b.find('mass').text=repr(alpha*old_mass);b.find('inertia').text=' '.join(map(repr,I.tolist()))
        rows.append(dict(body=b.get('name'),mass_kg=alpha*old_mass,COM_m=np.fromstring(b.findtext('mass_center'),sep=' ').tolist(),principal_inertias=eig.tolist()))
    for a,b in zip(before.findall('.//BodySet/objects/Body'),bodies):
        for k in ('mass','inertia'):a.find(k).text=b.findtext(k)
    if ET.tostring(before.getroot())!=ET.tostring(tree.getroot()):raise ValueError('MX_geometry_or_COM_changed')
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False);path=dest/'M_X.osim'
    with path.open('xb') as h:tree.write(h,encoding='utf-8',xml_declaration=True)
    return write_new(dest/'receipt.json',dict(schema=VERSION+'-MX',actor_id=frozen['actor_id'],parent=frozen['model'],model=asset(path),
        alpha=alpha,target_mass_kg=target,mass_source='registered_independent_mass' if mass is not None else 'template_mass_proxy',
        geometry_scale_applications_in_MX=0,COM_unchanged=True,geometry_identical=True,bodies=rows,**FLAGS))
