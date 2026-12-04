"""Transport source observations onto frozen OSIM local sites, without IK.

Mapped body frames are observations, not asserted realizable OSIM FK states.
Observed segment translations survive; this module creates no joint freedom.
"""
from __future__ import annotations
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .artifacts import verify_asset, identity
from .declared_observations import marker_attachments
from .mvnx_kinematics import rotations_wxyz


def bind_actor_models(native_index,optical_index,output):
    """Version one model per natural actor, preserving both source-map identities."""
    from .artifacts import asset,write_new
    native=json.loads(native_index.read_text());optical=json.loads(optical_index.read_text())
    updates={r['actor_id']:r['result'] for r in optical['actors']};rows=[]
    if len(updates)!=len(optical['actors']) or not set(updates)<={r['actor_id'] for r in native['actors']}:
        raise ValueError('Common optical candidate has an unknown or repeated natural actor')
    output.mkdir(parents=True,exist_ok=False)
    def tree(e):return None if e is None else (e.tag,sorted(e.attrib.items()),(e.text or '').strip(),tuple(tree(x) for x in e))
    for original in native['actors']:
        verify_asset(original['result']);prior=json.loads(Path(original['result']['path']).read_text())
        value={**prior,'parent_candidate':original['result'],'A_qualified':False,'K_allowed':False}
        if original['actor_id'] in updates:
            ref=updates[original['actor_id']];verify_asset(ref);new=json.loads(Path(ref['path']).read_text())
            if new['status']=='fixed_cross_source_mapping_evaluated':
                bundle_ref=asset(Path(ref['path']).with_name('common_actor.json'));bundle=json.loads(Path(bundle_ref['path']).read_text())
                if (bundle['actor_id']!=original['actor_id'] or bundle['parent_actor']!=original['result']
                        or bundle['native_mapping']!=prior.get('mapping') or bundle['model']!=new['common_model']):
                    raise ValueError('Common model must extend the exact retained native actor')
                verify_asset(bundle['model']);verify_asset(prior['model']);verify_asset(bundle['optical_mapping'])
                old_xml=ET.parse(prior['model']['path']).getroot().find('Model')
                new_xml=ET.parse(bundle['model']['path']).getroot().find('Model')
                if any(tree(old_xml.find(k))!=tree(new_xml.find(k)) for k in ('BodySet','JointSet','ConstraintSet')):
                    raise ValueError('Cross-source observation version changed actor mechanics')
                value.update(status='fixed_common_observation_candidate',model=bundle['model'],
                    observation_bundle=bundle_ref,optical_evidence=ref,source_mappings={
                        'andy_xsens:MVNX':prior['mapping'],'andy_optical:CSV':bundle['optical_mapping']})
        result=write_new(output/(original['actor_id'].replace('/','_')+'.json'),value)
        rows.append({'actor_id':original['actor_id'],'result':result})
    return write_new(output/'index.json',{'native_index':asset(native_index),'optical_index':asset(optical_index),
        'implementation':asset(Path(__file__)),'actors':rows,'new_motion_exposure':False,'A_qualified':False,'K_allowed':False})


def bind_mapping_evidence(candidate_index, evidence_index, source_key, output):
    """Add a source mapping to the exact existing common model, never a grant."""
    from .artifacts import asset,write_new
    candidates=json.loads(candidate_index.read_text());evidence=json.loads(evidence_index.read_text())
    results={r['actor_id']:r['result'] for r in evidence['actors']}
    if len(results)!=len(evidence['actors']) or set(results)!={r['actor_id'] for r in candidates['actors']}:
        raise ValueError('Mapping evidence must account for the complete original actor roster')
    output.mkdir(parents=True,exist_ok=False);rows=[]
    for entry in candidates['actors']:
        verify_asset(entry['result']);prior=json.loads(Path(entry['result']['path']).read_text())
        ref=results[entry['actor_id']];verify_asset(ref);result=json.loads(Path(ref['path']).read_text())
        value={**prior,'parent_candidate':entry['result'],'A_qualified':False,'K_allowed':False}
        if result.get('mapping'):
            verify_asset(result['mapping']);mapping=json.loads(Path(result['mapping']['path']).read_text())
            if (result['actor_id']!=entry['actor_id'] or mapping['actor_id']!=entry['actor_id']
                    or result['model']!=prior.get('model') or mapping['model']!=prior.get('model')
                    or mapping['native_mapping']!=prior.get('mapping')
                    or result['source_admission']['decision']!='admit'):
                raise ValueError('New source map must bind the same admitted actor and unchanged model')
            value['source_mappings']={**prior.get('source_mappings',{'andy_xsens:MVNX':prior['mapping']}),source_key:result['mapping']}
            value['source_mapping_evidence']={**prior.get('source_mapping_evidence',{}),source_key:ref}
        rows.append({'actor_id':entry['actor_id'],'result':write_new(output/(entry['actor_id'].replace('/','_')+'.json'),value)})
    return write_new(output/'index.json',{'parent_index':asset(candidate_index),'evidence_index':asset(evidence_index),
        'source_key':source_key,'actors':rows,'implementation':asset(Path(__file__)),
        'model_geometry_changed':False,'A_qualified':False,'K_allowed':False})


def native_observation_map(candidate, definition):
    """Model-site declarations are not permission to consume an optical source."""
    return NativeObservationMap(candidate['actor_id'], candidate['model'], candidate['mapping'], definition,
        candidate.get('observation_bundle'), model_observation_bundle=candidate.get('model_observation_bundle'))


class NativeObservationMap:
    def __init__(self, actor_id, model, mapping, definition, observation_bundle=None, *, model_observation_bundle=None):
        if observation_bundle is not None and model_observation_bundle is not None:
            raise ValueError('One explicit model observation definition is required')
        verify_asset(model);verify_asset(mapping)
        frozen=json.loads(Path(mapping['path']).read_text())
        if frozen['actor_id']!=actor_id:
            raise ValueError('Mapping belongs to another actor')
        if ET.parse(model['path']).getroot().find('Model').get('name') != 'declared_actor_'+identity(actor_id)[:12]:
            raise ValueError('Frozen OSIM model belongs to another actor')
        self.actor_id=actor_id;self.model=model;self.mapping=mapping
        self.names=definition['tree']['names']
        if set(frozen['source_to_OSIM_body'])!=set(self.names):
            raise ValueError('Body-frame mapping omitted original source bodies')
        self.transforms=np.asarray([frozen['source_to_OSIM_body'][n] for n in self.names])
        # This registered candidate uses translations of local origins only.
        # Other frame rotations require a new, fully propagated precision rule.
        if (not np.isfinite(self.transforms).all()
                or not np.array_equal(self.transforms[:,:3,:3],np.tile(np.eye(3),(len(self.names),1,1)))
                or not np.array_equal(self.transforms[:,3],np.tile([0,0,0,1],(len(self.names),1)))):
            raise ValueError('Unregistered local mapping rotation or invalid affine frame')
        attachments=marker_attachments(Path(model['path']).read_bytes())
        expected={s['name']+'__'+n:(s['name'],p['pos_b_m']) for s in definition['segments'] for n,p in s['points'].items()}
        additional={}
        model_bundle = observation_bundle or model_observation_bundle
        if model_bundle is not None:
            verify_asset(model_bundle);bundle=json.loads(Path(model_bundle['path']).read_text())
            if bundle['actor_id']!=actor_id or bundle['model']!=model or bundle['native_mapping']!=mapping:
                raise ValueError('Common observation bundle does not bind this actor, model and native mapping')
            verify_asset(bundle['optical_mapping']);optical=json.loads(Path(bundle['optical_mapping']['path']).read_text())
            if optical['actor_id']!=actor_id or optical['native_mapping']!=mapping:
                raise ValueError('Optical and native observations belong to different actor mappings')
            if set(optical['local_sites_m'])!=set(optical['attachments']):
                raise ValueError('Every additional observation must have an explicit frozen attachment')
            for name,point in optical['local_sites_m'].items():
                body=optical['attachments'][name]['body'];site=body+'__optical_'+name
                if body not in self.names or site in expected or site in additional or not np.isfinite(point).all():
                    raise ValueError('Invalid or colliding additional observation identity')
                additional[site]={'body':body,'local_m':point}
            if any(attachments.get(n)!=value for n,value in additional.items()):
                raise ValueError('Additional observation is not the frozen OSIM local site')
        if set(attachments)!=set(expected)|set(additional):
            raise ValueError('OSIM model omitted or added original local observations')
        self.observation_bundle=observation_bundle
        self.model_observation_bundle=model_observation_bundle
        self.site_names=list(expected);self.body_indices=[];self.original_local=[];self.target_local=[]
        for name,(body,point) in expected.items():
            row=attachments[name];index=self.names.index(body);source_name=name.split('__',1)[1]
            if row['body']!=body or row['local_m']!=frozen['landmarks_in_OSIM_frames'][body][source_name]:
                raise ValueError('OSIM local site is not the frozen mapped source site')
            point=np.asarray(point);local=np.asarray(row['local_m']);shift=self.transforms[index,:3,3]
            bound=4*np.finfo(float).eps*(abs(point)+abs(shift))+16*np.nextafter(0.,1.)
            if np.any(abs(local-(point-shift))>bound):
                raise ValueError('Changed geometry or body frame without rebasing all local sites')
            self.body_indices.append(index);self.original_local.append(point);self.target_local.append(local)
        self.body_indices=np.asarray(self.body_indices)
        self.original_local=np.asarray(self.original_local);self.target_local=np.asarray(self.target_local)
        self.parents=definition['tree']['parents']

    def transport(self,quaternions,positions):
        q,p=np.asarray(quaternions),np.asarray(positions)
        if q.shape!=(len(p),len(self.names),4) or p.shape[1:]!=(len(self.names),3) or not np.isfinite(p).all():
            raise ValueError('Complete registered body observations required')
        r=rotations_wxyz(q)
        t=p+np.einsum('tbij,bj->tbi',r,self.transforms[:,:3,3])
        point=r[:,self.body_indices]@self.target_local[None,:,:,None]
        point=point[...,0]+t[:,self.body_indices]
        # Keep all original body translations; do not replace them by joint FK.
        return {'rotation':r,'origin_m':t,'point_m':point,'site_names':self.site_names,
                'actor_id':self.actor_id,'model':self.model,'mapping':self.mapping,
                'observation_bundle':self.observation_bundle,
                'model_observation_bundle':self.model_observation_bundle,
                'observation_source':'andy_xsens:MVNX',
                'frame_semantics':'observed_OSIM_body_frames_not_realized_kinematic_states',
                'K_coordinates_solved':False,'K_degrees_of_freedom_added':0,'A_qualified':False}

    def independent_point_check(self,q,p,mapped):
        """Extended-precision quaternion-vector action, independent of matrix FK.

        gamma_64 bounds <=24 steps in each normalized quaternion matrix entry,
        the local subtraction and two affine applications. The factor 8 covers
        component sums, numerator cancellation and both paths. The bound uses
        magnitudes of inputs only, never observed discrepancy. It conditions on
        the stored source values and fixed mapping, not their physical accuracy.
        """
        if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
            raise ValueError('Independent wider arithmetic unavailable')
        q=np.asarray(q);p=np.asarray(p);norm=np.sum(q*q,axis=-1)
        if np.any((norm<.5)|(norm>2.)):
            raise ValueError('Outside the registered quaternion arithmetic domain')
        qs=q[:,self.body_indices].astype(np.longdouble);x=self.original_local.astype(np.longdouble)[None]
        v=qs[...,1:];w=qs[...,:1];n=np.sum(qs*qs,axis=-1,keepdims=True)
        reference=x+2*(w*np.cross(v,x)+np.cross(v,np.cross(v,x)))/n
        reference+=p[:,self.body_indices].astype(np.longdouble)
        difference=abs(np.asarray(mapped['point_m'],np.longdouble)-reference)
        u=np.finfo(float).eps/2;gamma=64*u/(1-64*u)
        shift=self.transforms[self.body_indices,:3,3]
        scale=abs(p[:,self.body_indices])+8*(np.sum(abs(self.original_local),axis=-1)+np.sum(abs(shift),axis=-1))[None,:,None]
        bound=gamma*scale+64*np.nextafter(0.,1.)
        return {'passed':bool(np.all(difference<=bound)),
            'maximum_component_m':float(np.max(difference)),
            'maximum_distance_m':float(np.max(np.sqrt(np.sum(difference*difference,axis=-1)))),
            'maximum_bound_component_m':float(np.max(bound)),
            'failed_components':int(np.count_nonzero(difference>bound)),
            'per_site_maximum_m':np.max(np.sqrt(np.sum(difference*difference,axis=-1)),axis=0).astype(float).tolist(),
            'precision_scope':'Stored-value coordinate conversion only; no measurement, actor anatomy or ROM qualification'}
