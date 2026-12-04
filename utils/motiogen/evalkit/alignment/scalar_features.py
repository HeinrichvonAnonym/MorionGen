"""Scalar feature observations on one frozen actor, without inventing joints.

The signed knee expression is the approved sagittal projected angle. Foot and
toe frames stay complete observations until an independent axis and zero
binding supports a scalar interpretation. A compound ankle/foot rotation
does not declare a separate observed talus or subtalar coordinate.
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import time
import numpy as np

from .actor_features import ActorFeatureMap, read
from .artifacts import asset, verify_asset, write_new


def sagittal_flexion(proximal, distal):
    """Positive posterior bending in declared x-anterior/y-superior axes.

    Side reflection changes z only and does not change this signed expression.
    Directions with no sagittal projection remain unobservable.
    """
    u,v=np.asarray(proximal,float),np.asarray(distal,float)
    if u.shape!=v.shape or u.shape[-1:]!=(3,):
        raise ValueError('Paired anatomical limb directions required')
    valid=(np.isfinite(u).all(-1)&np.isfinite(v).all(-1)
           &(np.linalg.norm(u[...,:2],axis=-1)>0)&(np.linalg.norm(v[...,:2],axis=-1)>0))
    cross=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    dot=u[...,0]*v[...,0]+u[...,1]*v[...,1]
    return np.where(valid,-np.arctan2(cross,dot),np.nan),valid


class ActorScalarMap:
    def __init__(self, model, actor_binding, specification):
        self.frames=ActorFeatureMap(model,actor_binding)
        self.specification=specification
        for side,spec in specification['sides'].items():
            if side not in ('r','l'):raise ValueError('Declared bilateral scalar convention required')
            for key in ('femur','shank','foot','toe'):
                if spec[key] not in self.frames.names:raise ValueError('Declared scalar body is missing')
            for joint in spec['knee_centres']:
                if joint not in self.frames.centres:raise ValueError('A frozen model joint centre is required')

    def evaluate(self, frames):
        frames=np.asarray(frames,float);adapter=self.frames
        if frames.ndim!=4 or frames.shape[1:]!=(len(adapter.names),4,4) or np.isinf(frames).any():
            raise ValueError('Complete body layout with explicit missing observations required')
        knees={};rotations={}
        for side,spec in self.specification['sides'].items():
            a,b,c=[adapter.centre(frames,j) for j in spec['knee_centres']]
            proximal=frames[:,adapter.names.index(spec['femur']),:3,:3]@adapter.axes[spec['femur']]
            u=np.einsum('tji,tj->ti',proximal,b-a);v=np.einsum('tji,tj->ti',proximal,c-b)
            angle,observable=sagittal_flexion(u,v)
            knees[side]={'angle_rad':angle,'observable':observable}
            rotations[side]={}
            for feature,parent,child in [('ankle_foot',spec['shank'],spec['foot']),('foot_toe',spec['foot'],spec['toe'])]:
                p=frames[:,adapter.names.index(parent),:3,:3]@adapter.axes[parent]
                q=frames[:,adapter.names.index(child),:3,:3]@adapter.axes[child]
                rotations[side][feature]=p.swapaxes(-1,-2)@q
        return {'knees':knees,'relative_rotations':rotations,
                'independent_subtalar_observation':False,'physical_ROM_admission_allowed':False}


def known_state_check(adapter, config):
    """Native joint positions and relative-frame API on prescribed actor q."""
    import opensim as osim
    from .transforms import numerical_precision
    a=adapter.frames;model=osim.Model(a.binding['model']['path']);state=model.initSystem()
    coordinates=model.getCoordinateSet();bodies=model.getBodySet();joints=model.getJointSet()
    rng=np.random.default_rng(config['seed']);values=rng.uniform(-.6,.6,(config['known_states'],coordinates.getSize()))
    values[0]=0
    indices={coordinates.get(i).getName():i for i in range(coordinates.getSize())}
    for name in config['perturbation_coordinates']:
        probes=values[:8].copy();probes[:,indices[name]]+=config['perturbation_rad'];values=np.r_[values,probes]
    frames=[];reference_knee={s:[] for s in adapter.specification['sides']}
    reference_rotation={s:{'ankle_foot':[],'foot_toe':[]} for s in reference_knee}
    for row in values:
        for i,value in enumerate(row):coordinates.get(i).setValue(state,float(value),False)
        model.realizePosition(state);f=np.tile(np.eye(4),(len(a.names),1,1))
        for i,name in enumerate(a.names):
            transform=bodies.get(name).getTransformInGround(state)
            f[i,:3,:3]=[[transform.R().get(x,y) for y in range(3)] for x in range(3)]
            f[i,:3,3]=[transform.p().get(x) for x in range(3)]
        frames.append(f)
        for side,spec in adapter.specification['sides'].items():
            points=[]
            for name in spec['knee_centres']:
                value=joints.get(name).getChildFrame().getPositionInGround(state)
                points.append(np.array([value.get(i) for i in range(3)]))
            transform=bodies.get(spec['femur']).getTransformInGround(state)
            rotation=np.array([[transform.R().get(x,y) for y in range(3)] for x in range(3)])@a.axes[spec['femur']]
            # Independent projected native vectors: scalar cross/dot expression.
            u=rotation.T@(points[1]-points[0]);v=rotation.T@(points[2]-points[1])
            reference_knee[side].append(np.arctan2(u[1]*v[0]-u[0]*v[1],u[0]*v[0]+u[1]*v[1]))
            for feature,parent,child in [('ankle_foot',spec['shank'],spec['foot']),('foot_toe',spec['foot'],spec['toe'])]:
                transform=bodies.get(child).findTransformBetween(state,bodies.get(parent))
                rotation=np.array([[transform.R().get(x,y) for y in range(3)] for x in range(3)])
                reference_rotation[side][feature].append(a.axes[parent].T@rotation@a.axes[child])
    mapped=adapter.evaluate(np.asarray(frames));precision=numerical_precision(**config['numerical_budget'])
    knees={side:float(np.max(abs(mapped['knees'][side]['angle_rad']-reference_knee[side]))) for side in reference_knee}
    rotations={side:{name:float(np.max(abs(mapped['relative_rotations'][side][name]-value))) for name,value in fields.items()}
               for side,fields in reference_rotation.items()}
    return {'known_states':len(values),'knee_angle_error_max_rad':knees,'foot_rotation_matrix_error_max':rotations,
            'precision':vars(precision),'passed':(max(knees.values())<=precision.rotation_rad
                and max(v for side in rotations.values() for v in side.values())<=precision.matrix_element),
            'A_qualified':False,'physical_ROM_admission_allowed':False,
            'scope':'Known actor q and native OpenSim API; signed knee convention and compound foot/toe rotations, not independent physical axis identification.'}


def register(config, output):
    from osim_alignment import environment
    root=Path(__file__).resolve().parents[4];cfg=json.loads(Path(config).read_text())
    index_ref=asset(root/cfg['actor_feature_index']);index=read(index_ref)
    refs=[asset(config),index_ref];actors=[]
    for key in ('approved_gold','approved_signoff','source_scalar_validation'):
        cfg[key]=asset(root/cfg[key]);refs.append(cfg[key])
    reference=read(cfg['source_scalar_validation'])
    if not reference['all_source_semantics_passed']:raise ValueError('Approved scalar reference must first pass')
    for row in reference['objects']:
        value=read(row['result']);refs.extend([row['result'],value['object']['model']])
        verify_asset(value['object']['model'])
    for row in index['actors']:
        value=read(row['result']);refs.append(row['result'])
        actor={'actor_id':row['actor_id'],'feature_evidence':row['result'],
               'source_admission':value['source_admission']}
        if value['source_admission']['decision']=='admit':
            if not value['binding_checks_passed']:raise ValueError('Current actor feature binding must first pass')
            mapping=read(value['mapping']);refs.extend([value['mapping'],mapping['model'],mapping['native_mapping']])
            actor['feature_mapping']=value['mapping'];actor['model']=mapping['model']
            for key in ('model','native_mapping'):verify_asset(mapping[key])
        actors.append(actor)
    paths=[Path(__file__),root/'python/scripts/osim_functional_frame_alignment.py',root/'python/scripts/osim_alignment.py']
    paths.extend(root/'utils/motiogen/evalkit/alignment'/name for name in
        ('actor_features.py','artifacts.py','transforms.py','mvnx_anatomical.py','mvnx_kinematics.py',
         'source_observations.py','declared_observations.py','component_reuse.py','provided_joint.py'))
    paths.append(root/'utils/motiogen/evalkit/rom/geometry.py');refs.extend(asset(p) for p in paths)
    snapshot=Path(output).with_name(Path(output).stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('utils','python','config'):
            destination=snapshot/p.relative_to(root);destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,destination)
    return write_new(output,{'schema':'frozen-common-actor-scalar-registration-v1','config':cfg,'actors':actors,
        'identity':refs,'environment':environment(),'original_records':index['original_records'],
        'original_frames':index['original_frames'],'new_motion_exposure':False,'A_qualified':False,'K_allowed':False})


def run(registration, output):
    from osim_alignment import environment
    r=read(asset(registration));cfg=r['config'];output=Path(output)
    if environment()!=r['environment']:raise ValueError('Frozen scalar environment changed')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();rows=[]
    for actor in r['actors']:
        directory=output/actor['actor_id'].replace('/','_');directory.mkdir()
        if actor['source_admission']['decision']!='admit':
            result={**actor,'status':'source_excluded_no_mapping_grant','A_qualified':False,'K_allowed':False}
        else:
            binding=read(actor['feature_mapping']);adapter=ActorScalarMap(actor['model'],binding,cfg)
            mapping=write_new(directory/'scalar_mapping.json',{
                'schema':'frozen-common-actor-scalar-observations-v1','actor_id':actor['actor_id'],
                'model':actor['model'],'feature_mapping':actor['feature_mapping'],'native_mapping':binding['native_mapping'],
                'sides':cfg['sides'],'knee_convention':cfg['knee_convention'],'foot_capability':cfg['foot_capability'],
                'approved_gold':cfg['approved_gold'],'approved_signoff':cfg['approved_signoff'],
                'scalar_features':{'knee':'defined_observation_pending_physical_anatomy',
                    'ankle':'combined_foot_rotation_only','subtalar':'no_independently_observed_talus',
                    'mtp':'foot_toe_rotation_without_verified_pin_axis_and_zero'},
                'physical_ROM_admission_allowed':False,'A_qualified':False,'K_allowed':False})
            known=known_state_check(adapter,cfg)
            result={**actor,'mapping':mapping,'status':'scalar_observation_binding_passed' if known['passed'] else 'scalar_observation_binding_failed',
                    'implementation_checks':known,'A_qualified':False,'K_allowed':False}
        ref=write_new(directory/'result.json',result);rows.append({'actor_id':actor['actor_id'],'status':result['status'],'result':ref})
    for ref in r['identity']:verify_asset(ref)
    if environment()!=r['environment']:raise ValueError('Frozen scalar environment changed during run')
    return write_new(output/'index.json',{'registration':asset(registration),'actors':rows,
        'original_records':r['original_records'],'original_frames':r['original_frames'],'elapsed_s':time.monotonic()-started,
        'A_qualified':False,'K_allowed':False,'new_motion_exposure':False})
