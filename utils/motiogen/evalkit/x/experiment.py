"""Reproducible independent prediction entry, with held-out dataset lock."""
import json
from pathlib import Path

import numpy as np

from .common import identity, protocol, require_frozen, save_json, sha256
from .solver import Contact, solve
from .wrench import WrenchSeries, foot_components, required_wrench, shift_moment


def load_contacts(path, times):
    path=Path(path); metadata=json.loads(path.with_suffix('.json').read_text())
    contacts=[]
    with np.load(path,allow_pickle=False) as arrays:
        if not np.array_equal(times,arrays['times']): raise ValueError('Reference/contact clocks differ')
        for i,description in enumerate(metadata['contacts']):
            if not description.get('support_region_evidence') or not description.get('state_evidence'):
                raise ValueError('Contact state and allowed support region must have explicit source evidence')
            contacts.append(Contact(description=description,active=arrays[f'active_{i}'],reference=arrays[f'reference_{i}'],
                basis=arrays[f'basis_{i}'],vertices=arrays[f'vertices_{i}'] if f'vertices_{i}' in arrays else None,
                friction=description.get('friction',.8),max_force_N=description.get('max_force_N'),max_moment_Nm=description.get('max_moment_Nm')))
    return contacts


def save_contacts(contacts,times,path,extra_arrays=None):
    """Keep each region's own vertices; padding changes legacy coefficient costs."""
    path=Path(path);arrays=dict(extra_arrays or {},times=np.asarray(times))
    for i,c in enumerate(contacts):
        arrays.update({f'active_{i}':c.active,f'reference_{i}':c.reference,f'basis_{i}':c.basis})
        if c.vertices is not None:arrays[f'vertices_{i}']=c.vertices
    np.savez_compressed(path,**arrays)
    save_json(path.with_suffix('.json'),dict(contacts=[dict(c.description,friction=c.friction) for c in contacts],region_vertex_padding=False))


def load_pilot_contacts(pilot,gold,config):
    """Read current explicit contacts and retain the original diagnostic schema."""
    path=Path(pilot)/'given_contacts.npz'
    with np.load(path) as d:
        times=d['times']
        if 'active_0' in d:return load_contacts(path,times)
        vertices=d['vertices'];active=d['active']
    basis=np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(len(times),1,1))
    return [Contact(desc,active[:,i],vertices[:,i].mean(axis=1),basis,vertices[:,i],config['friction']) for i,desc in enumerate(gold.contacts)]


def legacy(times, force, moment, com, contacts, bw):
    from motiogen.biomech import estimate_grf
    if any(c.description['kind']!='foot' or c.description.get('contact_type')!='unilateral_region' for c in contacts):
        raise ValueError('Preserved legacy NNLS is foot-ground only; do not reinterpret it as a grasp model')
    floors=[];points={};masks={}
    for c in contacts:
        n=c.description['plane_normal']
        if not np.allclose(n,[0,1,0]): raise ValueError('Legacy requires horizontal ground, Y up')
        floors.append(c.description['plane_point_m'][1]);key=c.description['id']
        points[key]={'region':c.vertices};masks[key]={'region':c.active}
    if not np.allclose(floors,floors[0]): raise ValueError('Legacy supports a single floor height')
    values,rf,rm=estimate_grf(force,moment,com,points,masks,floors[0],bw,regularization=1e-4,moment_scale=10.)
    f=np.stack([values[c.description['id']]['force'] for c in contacts],axis=1)
    m0=np.stack([values[c.description['id']]['moment'] for c in contacts],axis=1)
    ref=np.stack([c.reference for c in contacts],axis=1);valid=np.ones(f.shape[:2],bool)
    m=shift_moment(f,m0,np.zeros_like(ref),ref)
    result=WrenchSeries(times,f,m,ref,valid,valid,[c.description for c in contacts],dict(candidate='legacy',
        friction=.8,regularization=1e-4,moment_scale=10.,discretization='four normalized friction rays at each supplied vertex',
        coefficient_penalty='legacy numerical convention; not a physical effort measure'))
    return result,rf,rm


def predict(reference_path, contact_path, output, dataset, height, candidate, weight, freeze_root, joint_map_path=None):
    frozen=require_frozen(freeze_root,dataset)
    if candidate not in protocol()['method']['candidates']:raise ValueError('Predictor candidate is not registered; physics-only is a separate diagnostic')
    if (candidate=='legacy' and weight!=0) or (candidate!='legacy' and weight not in protocol()['method']['prior_weight_grid']):
        raise ValueError('Use the registered shared prior-weight grid; legacy retains its original fixed parameters')
    if frozen is not None and (candidate!=frozen['method']['candidate'] or weight!=frozen['method']['weight']):
        raise ValueError('External validation must use the frozen method and shared parameters')
    if candidate.startswith('minimum_joint') and protocol()['method'].get('joint_moment_definition') is None:
        raise ValueError('Joint-moment candidate awaits the user-defined physical moment convention; do not silently choose a coordinate penalty')
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Use a new run directory; preserve prior feedback and pipeline failures')
    reference_path=Path(reference_path)
    meta=json.loads(reference_path.with_suffix('.json').read_text())
    if meta.get('qualification')!='qualified' or meta.get('dataset')!=dataset:
        raise ValueError('Prediction requires a qualified fixed reference for this dataset, not an unqualified diagnostic export')
    if not meta.get('physical_clock_evidence') or not meta.get('processing_history') or not meta.get('model_sha256'):
        raise ValueError('Reference clock/model/preprocessing audit incomplete')
    if not np.isclose(height,meta['height_m'],rtol=0,atol=1e-8):raise ValueError('Height must match the audited fixed reference')
    if frozen is not None:
        qualification=json.loads(Path(frozen['evidence_by_role']['qualification']).read_text())
        if meta['segment_id'] not in qualification['qualified_segments']:
            raise ValueError('Segment was not qualified before external predictions')
    dynamics_keys=('times','centers','rotations','masses','inertias_body','gravity')
    with np.load(reference_path,allow_pickle=False) as data:
        k={key:data[key] for key in dynamics_keys}
        if candidate.startswith('minimum_joint'):
            for key in ('body_names','body_parents','joint_names','joint_child_points'):
                if key not in data: raise ValueError('Fixed reference lacks audited physical joint geometry: '+key)
                k[key]=data[key]
    force,moment,com=required_wrench(**{key:k[key] for key in dynamics_keys})
    bw=float(meta['bw_N'])
    if bw<=0 or not meta.get('bw_evidence'):raise ValueError('BW must use independent recorded subject metadata, never evaluation-force fitting')
    contacts=load_contacts(contact_path,k['times'])
    from .identifiability import balance_spans
    output.mkdir(parents=True,exist_ok=True)
    save_json(output/'identifiability.json',balance_spans(contacts,com,height))
    # Physics diagnostic is always separate and has no behavior prior or force GT.
    physics,prf,prm=solve(k['times'],force,moment,com,contacts,bw,height,candidate='physics')
    output.mkdir(parents=True,exist_ok=True);physics.save(output/'physics_only.npz')
    joint_map=joint_offset=physical_joints=None
    if candidate.startswith('minimum_joint'):
        from .joint_moments import build, JointMomentMap, DEFINITION
        if protocol()['method']['joint_moment_definition']!=DEFINITION:
            raise ValueError('Only the user-confirmed three-dimensional physical moment convention is implemented')
        binding={}
        for key,path in [('reference',reference_path),('contacts',contact_path)]:
            binding[key+'_sha256']=sha256(path)
            binding[key+'_metadata_sha256']=sha256(Path(path).with_suffix('.json'))
        expected_joints=build(k,contacts,bw,height,binding)
        if joint_map_path is None:physical_joints=expected_joints
        else:
            physical_joints=JointMomentMap.load(joint_map_path,reference_path,contact_path,bw,height)
            if not np.array_equal(physical_joints.times,k['times']) or physical_joints.contact_ids != [c.description['id'] for c in contacts] or not np.array_equal(physical_joints.contact_references,np.stack([c.reference for c in contacts],axis=1)):
                raise ValueError('Physical joint map contact/clock mismatch')
            if physical_joints.joint_names!=expected_joints.joint_names or not np.allclose(physical_joints.mapping,expected_joints.mapping,rtol=0,atol=1e-12) or not np.allclose(physical_joints.offset,expected_joints.offset,rtol=0,atol=1e-12):
                raise ValueError('Cached joint map differs from independently rebuilt physical balance; opaque/fitted maps are not allowed')
        joint_map,joint_offset=physical_joints.mapping,physical_joints.offset
        physical_joints.save(output/'physical_joint_map.npz')
    elif joint_map_path is not None:
        raise ValueError('A joint map is only applicable to the joint-moment candidate family')
    if candidate=='legacy':
        prediction,rf,rm=legacy(k['times'],force,moment,com,contacts,bw)
    else:
        prediction,rf,rm=solve(k['times'],force,moment,com,contacts,bw,height,candidate,weight,joint_map,joint_offset)
    cop=np.full_like(prediction.force,np.nan);free=np.full_like(cop,np.nan);valid=np.zeros(prediction.force_valid.shape,bool)
    for i,c in enumerate(contacts):
        if c.description['kind']=='foot':
            cop[:,i],free[:,i],valid[:,i]=foot_components(prediction.force[:,i],prediction.moment[:,i],prediction.reference[:,i],
                np.asarray(c.description['plane_point_m']),np.asarray(c.description['plane_normal']),
                prediction.force_valid[:,i]&prediction.moment_valid[:,i],.05*bw)
    prediction.cop=cop;prediction.free_moment=free;prediction.cop_valid=valid;prediction.free_valid=valid
    prediction.metadata.update(reference_sha256=sha256(reference_path),contact_sha256=sha256(contact_path),
                               dataset=dataset,bw_N=bw,height_m=height,identity=identity())
    if physical_joints is not None:
        np.savez_compressed(output/'net_joint_moments.npz',times=k['times'],joint_names=np.array(physical_joints.joint_names),
            prediction_Nm=physical_joints.evaluate(prediction),physics_only_Nm=physical_joints.evaluate(physics))
        prediction.metadata['joint_moment_definition']=physical_joints.metadata
    prediction.save(output/'prediction.npz')
    np.savez_compressed(output/'residuals.npz',times=k['times'],prediction_force=rf,prediction_moment=rm,
                        physics_force=prf,physics_moment=prm)
    save_json(output/'run.json',prediction.metadata)
    return prediction.metadata
