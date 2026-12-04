"""S7 native format adapter. No K4 runner, fitting, source R or scoring imports.

Legacy controlled inputs retain their exact serialized bytes and declared rig.
This reader transports native frames using only that input's declared gauges.
Position-only formats never receive an orientation observation.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .core._io import read, verify_asset
from .core.handoff_contract import CANONICAL_BODIES
from .core.k2_fixed_actor import ROTATION_METHODS,POSITION_METHODS,domain_diagnostic,architecture_channels
from .core import canonical_features,certification,osim_compiler

Y_TO_Z=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
HUMANML=['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2',
    'left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar',
    'head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
PARENTS22=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
SEGMENTS={'Pelvis':'pelvis','Thorax':'spine3','Head':'head',
    **{s+body:side+'_'+part for s,side in [('L','left'),('R','right')] for body,part in
       [('UpperArm','shoulder'),('Forearm','elbow'),('Hand','wrist'),('Thigh','hip'),('Shank','knee'),('Foot','ankle')]}}
ALIASES={'Hips':'pelvis','Spine3':'spine3','Chest':'spine3','Head':'head','Pelvis':'pelvis',
    **{pre+part:side+'_'+key for pre,side in [('Left','left'),('Right','right')] for part,key in
       [('Arm','shoulder'),('ForeArm','elbow'),('Hand','wrist'),('UpLeg','hip'),('Leg','knee'),('Foot','ankle'),('ToeBase','foot')]},
    **{pre+part:side+'_'+key for pre,side in [('L_','left'),('R_','right')] for part,key in
       [('Shoulder','shoulder'),('Elbow','elbow'),('Wrist','wrist'),('Hip','hip'),('Knee','knee'),('Ankle','ankle'),('Toe','foot')]}}


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def compose(local,parents):
    world=local.copy()
    for j,p in enumerate(parents):
        if p>=0:world[:,j]=world[:,p]@local[:,j]
    return world


def public_names(names):
    names=list(map(str,names));result=[ALIASES.get(n,n) for n in names]
    if 'left_wrist_body' in result:
        result=[n.replace('_wrist','_hand_point') if n in ('left_wrist','right_wrist') else n.replace('_wrist_body','_wrist') for n in result]
    return result


def decode(method,refs):
    """Explicit, hash-pinned input files only. Never discover sibling truth."""
    refs=[{k:r[k] for k in ('path','sha256')} for r in refs]
    def find(suffix,required=True):
        matches=[r for r in refs if r['path'].endswith('/'+suffix)]
        if len(matches)!=1:
            if not required and not matches:return None
            raise ValueError('Missing/ambiguous declared input '+suffix)
        return matches[0]
    file=find('factorial/reference.npz') if method=='primal' else find('motion.npz')
    z=arrays(file);rigref=find('input_rig.json',False);rig=None if rigref is None else read(rigref)
    if method=='primal':
        pose=z['pose'][0];P=z['joints'][0];names=HUMANML
        R=compose(Rotation.from_rotvec(pose[:,3:].reshape(-1,3)).as_matrix().reshape(-1,22,3,3),PARENTS22);rn=names
    elif method=='kimodo':
        P=z['posed_joints'];R=z['global_rot_mats'];names=rig['names'];rn=names
    else:
        P=z['joints']@Y_TO_Z;names=list(map(str,z['joint_names']));R=None;rn=[]
        if method=='ardy':R=Y_TO_Z.T@z['global_rotations'];rn=names
        elif method=='chois':R=Y_TO_Z.T@arrays(find('raw/native_prediction.npz'))['global_rotations'];rn=HUMANML
        elif method=='closd':
            native=arrays(find('native_physics.npz'));q=native['rotations_xyzw']
            R=Y_TO_Z.T@Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
            P=native['joints']@Y_TO_Z;names=list(map(str,native['body_names']));rn=names
        elif method=='dart':
            native=arrays(find('smplx_params.npz'))
            R=Y_TO_Z.T@compose(np.concatenate([native['global_orient'][:,None],native['body_pose']],axis=1),PARENTS22);rn=HUMANML
    t=z.get('times',np.arange(len(P))/float(z['fps']))
    pv=z.get('position_valid',np.isfinite(P).all(-1));rv=np.zeros((len(P),0),bool) if R is None else z.get('rotation_valid',np.isfinite(R).all((-1,-2)))
    if method in POSITION_METHODS:R=None;rv=np.zeros((len(P),0),bool)
    if rig is not None:
        right=np.array(rig['decoded_native_right_basis']);bases=np.array(rig['segment_frame_basis'])
        fk_r=None if R is None else R@right
        if R is not None:R=fk_r@bases.transpose(0,2,1)
        rest=np.array(rig['neutral_joints']);nn=public_names(rig['names'])
        if rig.get('version')=='source-rest-rig-3':
            basis=np.asarray(rig['canonical_basis'],float)
            if basis.shape!=(3,3) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-12,rtol=0) or np.linalg.det(basis)<0:
                raise ValueError('Invalid declared canonical right-handed basis')
        else:
            # Byte-identical historical inputs retain their original reader.
            up=rest[nn.index('spine3')]-rest[nn.index('pelvis')];up/=np.linalg.norm(up)
            right=rest[nn.index('right_hip')]-rest[nn.index('left_hip')];anterior=np.cross(up,right);anterior/=np.linalg.norm(anterior)
            basis=np.column_stack([anterior,up,np.cross(anterior,up)])
        native_r=None if R is None else R.copy()
        if R is not None:R=R@basis
        if 'observed_nodes' in rig and R is not None:rv &= np.array(rig['observed_nodes'])[None]
    else:basis=np.eye(3);native_r=None if R is None else R.copy();fk_r=native_r
    names=public_names(names);rn=public_names(rn)
    T=np.tile(np.eye(4),(len(P),15,1,1));pm=np.zeros((len(P),15),bool);rm=pm.copy()
    for i,body in enumerate(CANONICAL_BODIES):
        node=SEGMENTS[body]
        if node in names:
            j=names.index(node);pm[:,i]=pv[:,j];T[:,i,:3,3][pm[:,i]]=P[:,j][pm[:,i]]
        if R is not None and node in rn:
            j=rn.index(node);rm[:,i]=rv[:,j];T[:,i,:3,:3][rm[:,i]]=R[:,j][rm[:,i]]
    result=dict(time=np.asarray(t,float),frames=T,position_valid=pm,rotation_valid=rm)
    return result,dict(native_positions=P,native_rotations=native_r,fk_rotations=fk_r,native_names=names,rig=rig,rig_ref=rigref,canonical_basis=basis,
        native_rotation_available=R is not None,input_refs=refs,channels=architecture_channels(method))


def public_mapping(meta,method):
    """Same approved formulas, with axes declared by the D rig itself."""
    if method in POSITION_METHODS:return None
    rig=meta['rig'];names=public_names(rig['names']);rest=np.array(rig['neutral_joints']);B=meta['canonical_basis']
    parents=(-1,0,1,1,1,3,4,5,6,0,0,9,10,11,12)
    indices=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES];points=rest[indices]
    offsets=np.array([np.zeros(3) if p<0 else B.T@(points[j]-points[p]) for j,p in enumerate(parents)])
    sk=osim_compiler.FixedSkeleton(CANONICAL_BODIES,parents,offsets,('XYZ',)*15)
    forward={};hands={}
    for s,side in [('L','left'),('R','right')]:
        forward[s]=(B.T@(rest[names.index(side+'_foot')]-rest[names.index(side+'_ankle')])).tolist()
        candidates=[n for n in names if n in (side+'_hand',('Left' if s=='L' else 'Right')+'HandEnd',('Left' if s=='L' else 'Right')+'HandMiddle1')]
        if candidates:hands[s]=(B.T@(rest[names.index(candidates[0])]-rest[names.index(side+'_wrist')])).tolist()
    semantics=dict(family=method,segments=dict(zip(CANONICAL_BODIES,CANONICAL_BODIES)),axial_basis=np.eye(3).tolist(),
        foot_forward=forward,hand_down=hands,basis_provenance='declared D input rig; public canonical_features formulas')
    return canonical_features.build_mapping(sk,meta['rig_ref'],semantics)


def resample_observations(record,times):
    """Offline conversion/evaluation only; adjacent valid endpoints, no filling.

    The streaming fitter never calls this function or sees its full record.
    """
    t=record['time'];u=np.asarray(times);right=np.searchsorted(t,u,side='left');right=np.clip(right,0,len(t)-1)
    exact=np.isclose(t[right],u,atol=1e-10,rtol=0);left=np.where(exact,right,np.maximum(right-1,0))
    inside=(u>=t[0]-1e-10)&(u<=t[-1]+1e-10);dt=t[right]-t[left]
    weight=np.divide(u-t[left],dt,out=np.zeros_like(u),where=dt>0)
    from .core.continuity_projection_v3_3 import source_events
    events=source_events(record);continuous=exact|(~events['source_break'][right] & (dt<=.1))
    T=np.tile(np.eye(4),(len(u),15,1,1));masks={}
    for key in ('position_valid','rotation_valid'):
        masks[key]=record[key][left]&record[key][right]&inside[:,None]&continuous[:,None]
    for j in range(15):
        good=masks['position_valid'][:,j];a=record['frames'][left,j,:3,3];b=record['frames'][right,j,:3,3]
        T[good,j,:3,3]=((1-weight[:,None])*a+weight[:,None]*b)[good]
        good=masks['rotation_valid'][:,j];ids=np.flatnonzero(good)
        if len(ids):
            A=record['frames'][left[ids],j,:3,:3];B=record['frames'][right[ids],j,:3,:3]
            delta=Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()*weight[ids,None]
            T[ids,j,:3,:3]=A@Rotation.from_rotvec(delta).as_matrix()
    return dict(time=u.copy(),frames=T,**masks)


def native_public_readout(current,mapping,method):
    """Certified public formulas on native input; no target model or ROM clip."""
    diagnostic=domain_diagnostic(current)
    if method in POSITION_METHODS:return dict(geometry=diagnostic,features={},scope='positions_only; no full axial rotation observation')
    view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
    values=certification.evaluate(view,current['frames'],mapping);out={}
    for key,spec in mapping['features'].items():
        if key not in values:continue
        ids=[CANONICAL_BODIES.index(n) for n in spec.get('centres',[])]
        valid=current['position_valid'][:,ids].all(1) if ids else np.ones(len(current['time']),bool)
        for tag in ('proximal','distal'):
            if tag in spec:valid &= current['rotation_valid'][:,CANONICAL_BODIES.index(spec[tag])]
        raw=np.asarray(values[key]);out[key]=np.where(valid.reshape((-1,)+(1,)*(raw.ndim-1)),raw,np.nan)
    return dict(geometry=diagnostic,features=out,scope='native public angular formulas; no knee truncation; incomplete observed DOFs masked')
