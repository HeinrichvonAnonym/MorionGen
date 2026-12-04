"""Frozen common-actor frames, complete rotation chains and approved features.

An OSIM joint's child frame, not a same-named source point or body origin, defines
each model joint centre. Observed body frames remain observations; this module
does not solve K, change ROM, or assert that observations realize a legal q.
"""
from __future__ import annotations
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .artifacts import asset, verify_asset, write_new, identity
from .mvnx_anatomical import AXES, cached_joint_fields, declared_basis, relative_frames_and_bound
from .source_observations import native_observation_map
from .component_reuse import native_model_tree
from .provided_joint import offset_frame
from ..rom.geometry import ball_features, mirror


def read(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


class ActorFeatureMap:
    def __init__(self, model, binding):
        verify_asset(model)
        if binding['model'] != model: raise ValueError('Feature map belongs to a different frozen actor model')
        xml=ET.parse(model['path']).getroot().find('Model')
        if xml.get('name') != 'declared_actor_'+identity(binding['actor_id'])[:12]:
            raise ValueError('Wrong actor model identity')
        self.names=[b.get('name') for b in xml.findall('BodySet/objects/Body')]
        self.binding=binding; self.centres={}
        self.axes={name:np.asarray(value)[:3,:3] for name,value in binding['body_to_anatomical_frame'].items()}
        if set(self.axes)!=set(self.names): raise ValueError('Every original body needs its frozen anatomical basis')
        for axes in self.axes.values():
            if (axes.shape!=(3,3) or not np.isfinite(axes).all()
                    or np.linalg.norm(axes.T@axes-np.eye(3))>1e-12 or abs(np.linalg.det(axes)-1)>1e-12):
                raise ValueError('A proper frozen anatomical rotation is required')
        joints={j.get('name'):j for j in xml.findall('JointSet/objects/*')}
        required={j for f in binding['ball_features'].values() for j in f['joint_centres']}
        for name in required:
            node=joints[name]
            frames={f.get('name'):f for f in node.findall('frames/PhysicalOffsetFrame')}
            child=frames[node.findtext('socket_child_frame')]
            body=child.findtext('socket_parent').rsplit('/',1)[-1]
            translation,_=offset_frame(child)
            self.centres[name]=(self.names.index(body),translation)

    def centre(self, frames, joint):
        index,local=self.centres[joint]
        return np.einsum('tij,j->ti',frames[:,index,:3,:3],local)+frames[:,index,:3,3]

    def evaluate(self, frames):
        frames=np.asarray(frames,float)
        if frames.ndim!=4 or frames.shape[1:]!=(len(self.names),4,4) or np.isinf(frames).any():
            raise ValueError('Full body-name layout with finite-or-missing observed frames required')
        result={}
        for name,spec in self.binding['ball_features'].items():
            a,b,c=[self.centre(frames,j) for j in spec['joint_centres']]
            rotation=frames[:,self.names.index(spec['proximal']),:3,:3]@self.axes[spec['proximal']]
            segment=np.einsum('tji,tj->ti',rotation,b-a)
            distal=np.einsum('tji,tj->ti',rotation,c-b)
            segment,distal=mirror(segment,spec['side']),mirror(distal,spec['side'])
            valid=np.isfinite(segment).all(-1)&(np.linalg.norm(segment,axis=-1)>0)
            distal_valid=np.isfinite(distal).all(-1)&(np.linalg.norm(distal,axis=-1)>0)
            distal[~distal_valid]=np.nan
            angles=np.full((len(frames),3),np.nan)
            if valid.any():angles[valid]=np.stack(ball_features(segment[valid],distal[valid],spec['feature']),axis=-1)
            result[name]={'segment':segment,'distal':distal,'angles_deg':angles,
                'direction_observed':valid,'twist_observed':valid&np.isfinite(angles[:,2])}
        chains={}
        for name,spec in self.binding['rotation_chains'].items():
            first,last=spec['bodies'][0],spec['bodies'][-1]
            a=frames[:,self.names.index(first),:3,:3]@self.axes[first]
            b=frames[:,self.names.index(last),:3,:3]@self.axes[last]
            chains[name]=a.swapaxes(-1,-2)@b
        return {'features':result,'rotation_chains':chains}


def build_binding(candidate, anatomical, config):
    previous=read(anatomical)
    if previous['actor_id']!=candidate['actor_id'] or previous['native_mapping']!=candidate['mapping']:
        raise ValueError('Anatomical declaration belongs to a different actor/native mapping')
    verify_asset(previous['model']);verify_asset(candidate['model']);verify_asset(candidate['mapping'])
    if native_model_tree(Path(previous['model']['path']).read_bytes())!=native_model_tree(Path(candidate['model']['path']).read_bytes()):
        raise ValueError('Anatomical frame cannot be rebound across changed actor mechanics')
    return {'schema':'frozen-common-actor-feature-map-v1','actor_id':candidate['actor_id'],
        'model':candidate['model'],'native_mapping':candidate['mapping'],'anatomical_source':anatomical,
        'body_to_anatomical_frame':previous['OSIM_body_to_source_joint_frame'],
        'calibration_sources':previous['calibration_sources'],
        'ball_features':config['ball_features'],'rotation_chains':config['rotation_chains'],
        'approved_gold':config['approved_gold'],'approved_signoff':config['approved_signoff'],
        'centre_origin':'Child frames of the exact frozen actor OSIM joints; original source origins are not assumed to be joint centres.',
        'frame_origin':'Existing frozen declared anatomical axes, checked against both original Euler streams; no new pose calibration.',
        'feature_scope':'Approved shoulder/hip swing and conditional distal-hinge twist. Straight distal segments retain missing twist under the existing 20 degree observability rule.',
        'remaining_scalar_features':['knee','ankle','subtalar','mtp'],
        'physical_anatomical_qualification':False,'ROM_input_admission_allowed':False,
        'K_coordinates_solved':False,'A_qualified':False}


def source_chain_checks(definition,q,fields,anatomical,mapped,chain_specs):
    basis=np.asarray(anatomical['source_body_to_joint_basis'])
    if not np.array_equal(basis,declared_basis(definition)[0]):
        raise ValueError('Frozen anatomical declaration changed across source actions')
    _,bound=relative_frames_and_bound(definition,q,basis,np.asarray(anatomical['header_angular_radius_rad']))
    names=[j['name'] for j in definition['joints']];signs=np.asarray(anatomical['clinical_xyz_polarity'])
    if signs.shape!=(len(names),3) or not np.isin(signs,[-1,1]).all():
        raise ValueError('Fixed clinical component polarity is incomplete')
    for spec in chain_specs.values():
        if len(spec['bodies'])!=len(spec['joints'])+1:
            raise ValueError('Complete ordered rotation chain required')
        for parent,child,joint in zip(spec['bodies'],spec['bodies'][1:],spec['joints']):
            declaration=definition['joints'][names.index(joint)]
            if (parent!=declaration['parent'].split('/')[0] or child!=declaration['child'].split('/')[0]):
                raise ValueError('Rotation chain differs from original source joint topology')
    results={}
    for field,(sequence,order) in AXES.items():
        if fields[field].shape!=(len(q),len(names),3) or not np.isfinite(fields[field]).all():
            raise ValueError('Complete finite original Euler channels required')
        angles=fields[field]*signs
        decoded=Rotation.from_euler(sequence.upper(),angles[...,order].reshape(-1,3),degrees=True).as_matrix().reshape(len(q),len(names),3,3)
        checks={}
        for name,spec in chain_specs.items():
            ids=[names.index(j) for j in spec['joints']]
            product=np.broadcast_to(np.eye(3),(len(q),3,3)).copy()
            for j in ids:product=product@decoded[:,j]
            expected=mapped['rotation_chains'][name]
            chord=np.linalg.norm(product-expected,axis=(-1,-2))/(2*np.sqrt(2))
            error=2*np.arcsin(np.minimum(chord,1.))
            # Sum the already independently derived per-joint serialization
            # radii; add only multiplication roundoff, never measured residual.
            radius=np.nextafter(bound[:,ids].sum(1)+128*np.finfo(float).eps*len(ids),np.inf)
            checks[name]={'frames':len(q),'failed_frames':int((error>radius).sum()),
                'maximum_rotation_error_rad':float(error.max()),'maximum_input_bound_rad':float(radius.max()),
                'maximum_error_frame':int(error.argmax())}
        results[field]=checks
    return results


def known_state_check(adapter, config):
    """Independent native joint-frame API versus serialized XML attachments."""
    import opensim as osim
    from .transforms import numerical_precision
    model=osim.Model(adapter.binding['model']['path']);state=model.initSystem();coords=model.getCoordinateSet()
    rng=np.random.default_rng(config['seed']);n=config['known_states']
    # These are A coordinate-change probes, not physical motion or a K test.
    q=rng.uniform(-.6,.6,(n,coords.getSize()))
    q[0]=0.
    base=q.copy()
    perturbations=[]
    for name in config['perturbation_coordinates']:
        col=next(i for i in range(coords.getSize()) if coords.get(i).getName()==name)
        probe=base[:8].copy();probe[:,col]+=config['perturbation_rad'];perturbations.extend(probe)
    q=np.concatenate([q,np.asarray(perturbations)]);frames=[];reference=[];chain_reference=[]
    bodyset=model.getBodySet();jointset=model.getJointSet()
    for values in q:
        for i,value in enumerate(values):coords.get(i).setValue(state,float(value),False)
        model.realizePosition(state);f=np.tile(np.eye(4),(len(adapter.names),1,1))
        for i,name in enumerate(adapter.names):
            t=bodyset.get(name).getTransformInGround(state)
            f[i,:3,:3]=[[t.R().get(a,b) for b in range(3)] for a in range(3)]
            f[i,:3,3]=[t.p().get(a) for a in range(3)]
        frames.append(f);ref={}
        for name,spec in adapter.binding['ball_features'].items():
            points=[]
            for joint in spec['joint_centres']:
                point=jointset.get(joint).getChildFrame().getPositionInGround(state)
                points.append(np.array([point.get(i) for i in range(3)]))
            rotation=bodyset.get(spec['proximal']).getTransformInGround(state).R()
            matrix=np.array([[rotation.get(a,b) for b in range(3)] for a in range(3)])@adapter.axes[spec['proximal']]
            ref[name]=(mirror(matrix.T@(points[1]-points[0]),spec['side']),mirror(matrix.T@(points[2]-points[1]),spec['side']))
        reference.append(ref)
        chain_ref={}
        for name,spec in adapter.binding['rotation_chains'].items():
            first,last=spec['bodies'][0],spec['bodies'][-1]
            relative_transform=bodyset.get(last).findTransformBetween(state,bodyset.get(first))
            relative=relative_transform.R()
            matrix=np.array([[relative.get(a,b) for b in range(3)] for a in range(3)])
            chain_ref[name]=adapter.axes[first].T@matrix@adapter.axes[last]
        chain_reference.append(chain_ref)
    frames=np.asarray(frames);actual=adapter.evaluate(frames);precision=numerical_precision(**config['numerical_budget'])
    errors={name:max(float(np.linalg.norm(actual['features'][name][key]-np.asarray([r[name][i] for r in reference]),axis=-1).max())
        for i,key in enumerate(('segment','distal'))) for name in adapter.binding['ball_features']}
    # Apply one arbitrary scene SE(3); local features must remain unchanged.
    rotation=Rotation.from_rotvec([.3,-.7,.2]).as_matrix();moved=frames.copy()
    moved[...,:3,:3]=rotation@frames[...,:3,:3]
    moved[...,:3,3]=np.einsum('ij,tbj->tbi',rotation,frames[...,:3,3])+[3.,-4.,2.]
    shifted=adapter.evaluate(moved)
    gauge=max(float(np.nanmax(abs(actual['features'][name][key]-shifted['features'][name][key])))
              for name in errors for key in ('segment','distal'))
    chain_errors={name:float(np.max(abs(value-np.asarray([r[name] for r in chain_reference]))))
                  for name,value in actual['rotation_chains'].items()}
    chain_gauge=max(float(np.max(abs(value-shifted['rotation_chains'][name])))
                    for name,value in actual['rotation_chains'].items())
    return {'known_states':len(q),'feature_vector_error_max_m':errors,'scene_invariance_error_max_m':gauge,
        'rotation_chain_matrix_error_max':chain_errors,'rotation_chain_scene_error_max':chain_gauge,
        'perturbation_coordinates':config['perturbation_coordinates'],'perturbation_rad':config['perturbation_rad'],
        'precision':vars(precision),'passed':(max([gauge,*errors.values()])<=precision.translation_m
            and max([chain_gauge,*chain_errors.values()])<=precision.matrix_element),
        'reference':'Native OpenSim Joint child-frame API on prescribed q; no source motion or K fitting.',
        'A_qualified':False,'ROM_physical_range_tested':False}


def evaluate_actor(spec,cfg,directory):
    output=Path(directory)/spec['actor_id'].replace('/','_');output.mkdir(exist_ok=False)
    base={'actor_id':spec['actor_id'],'source_admission':spec['native_admission'],'A_qualified':False,'K_allowed':False,'K_used':False}
    if spec['native_admission']['decision']!='admit':
        value={**base,'status':'source_excluded_no_mapping_grant','original_records':spec['records']}
        write_new(output/'result.json',value);return value
    candidate=read(spec['candidate']);anatomical=read(spec['anatomical_mapping'])
    definition=build_binding(candidate,spec['anatomical_mapping'],cfg)
    mapping=write_new(output/'feature_mapping.json',definition);adapter=ActorFeatureMap(candidate['model'],definition)
    known=known_state_check(adapter,cfg);write_new(output/'known_states.json',known)
    rows=[];failed=0
    for row in spec['records']:
        source=read(row['result']);native=native_observation_map(candidate,source['definition'])
        with np.load(row['states']['path']) as z:q,p,indices=z['q_wxyz'],z['p_m'],z['indices']
        fields,_=cached_joint_fields(row,indices)
        observed=native.transport(q,p)
        frames=np.tile(np.eye(4),(len(q),len(native.names),1,1))
        frames[...,:3,:3]=observed['rotation'];frames[...,:3,3]=observed['origin_m']
        mapped=adapter.evaluate(frames)
        chains=source_chain_checks(source['definition'],q,fields,anatomical,mapped,cfg['rotation_chains'])
        errors=sum(v['failed_frames'] for c in chains.values() for v in c.values());failed+=errors
        features={name:{'frames':len(q),'direction_frames':int(v['direction_observed'].sum()),
            'twist_frames':int(v['twist_observed'].sum()),'missing_twist_frames':int((~v['twist_observed']).sum()),
            'ROM_verdict':'not_evaluated_until_A_qualification'} for name,v in mapped['features'].items()}
        result=write_new(output/(Path(row['member']).stem+'.json'),{**base,'member':row['member'],'role':row['role'],
            'source':row['result'],'states':row['states'],'frames':len(q),'mapping':mapping,
            'rotation_chain_checks':chains,'features':features,'failed_chain_frames':errors,
            'observation_state':'model-frame observations, not realized q','previously_exposed_development':True})
        rows.append({'member':row['member'],'frames':len(q),'result':result})
        tmp=output/'progress.tmp';tmp.write_text(json.dumps({'evaluated_frames':sum(r['frames'] for r in rows),'records':len(rows)}));tmp.replace(output/'progress.json')
    passed=bool(known['passed'] and not failed)
    value={**base,'status':'actor_feature_binding_passed' if passed else 'actor_feature_binding_failed',
        'binding_checks_passed':passed,'model':candidate['model'],'mapping':mapping,'records':rows,
        'known_state_implementation_passed':known['passed'],'failed_chain_frames':failed,
        'source_rotation_chains_consistent':not failed,'physical_anatomical_qualification':False,
        'ROM_input_admission_allowed':False}
    write_new(output/'result.json',value);return value
