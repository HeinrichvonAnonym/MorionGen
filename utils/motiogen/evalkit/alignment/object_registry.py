"""Concrete A object contracts reconstructed from frozen source ledgers.

No receipt becomes qualified by being indexed. Missing models or mappings remain
explicit prerequisites, and changing a candidate creates a new object version.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path

from .artifacts import identity, verify_asset, write_new


def read(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


def source_roster(spec):
    document = read(spec['inventory'])
    rows = document
    for key in spec['rows_path']:
        rows = rows[key]
    result = {}
    for row in rows:
        if spec.get('collection_identity'):
            actor = row['actor']+'/collection-'+row['competition']
        else:
            actor = spec.get('actor_prefix', '')+row['actor_id']
        decision = row.get('decision', 'retained_pending_admission')
        if decision not in ('admit', 'exclude', 'retained_pending_admission'):
            raise ValueError('Unknown source admission state')
        value = {'actor_id': actor, 'decision': decision, 'inventory': spec['inventory'],
                 'natural_identity_verified': not spec.get('collection_identity', False)}
        if actor in result and (not spec.get('record_rows') or result[actor] != value):
            raise ValueError('Duplicate or contradictory actor roster')
        result[actor] = value
    if not result:
        raise ValueError('An empty roster cannot silently resolve a retained source')
    return result


def object_specs(inputs):
    from .requirements import checked_requirements
    historical = read(inputs['previous_requirements'])
    old = checked_requirements(historical)
    protocol = read(inputs['protocol']); pid = identity(protocol)
    expected_sources = {s['id'] for s in protocol['gold_sources']}-{'orthoload'}
    if {s['source'] for s in inputs['sources']} != expected_sources:
        raise ValueError('Every non-deferred gold source needs a frozen roster')
    if len({(s['source'], s['representation']) for s in inputs['sources']}) != len(inputs['sources']):
        raise ValueError('Duplicate source representation')
    candidates = {key[6:]: deepcopy(value) for key,value in old.items() if key.startswith('actor:')}
    for ref in inputs['candidate_indexes']:
        for row in read(ref)['actors']:
            value = read(row['result'])
            if value.get('model'):
                actor = value['actor_id']; verify_asset(value['model'])
                if actor in candidates and candidates[actor]['model'] != value['model']:
                    raise ValueError('Multiple candidate models for one natural actor')
                candidates[actor] = {'actor_id':actor, 'model':value['model'],
                    'mapping':value.get('mapping'), 'candidate_evidence':row['result']}
                if value.get('actor_feature_mapping'):
                    feature=read(value['actor_feature_mapping']);evidence=read(value['actor_feature_evidence'])
                    if (feature['actor_id']!=actor or feature['model']!=value['model']
                            or feature['native_mapping']!=value['mapping'] or evidence['actor_id']!=actor
                            or evidence['model']!=value['model'] or evidence['mapping']!=value['actor_feature_mapping']
                            or evidence['source_admission']['decision']!='admit'
                            or evidence['binding_checks_passed']!=value['actor_feature_binding_passed']):
                        raise ValueError('Actor feature binding or evidence identity differs')
                    for key in ('actor_feature_mapping','actor_feature_evidence'):
                        candidates[actor][key]=value[key]
                if value.get('actor_scalar_mapping'):
                    scalar=read(value['actor_scalar_mapping']);evidence=read(value['actor_scalar_evidence'])
                    if (scalar['actor_id']!=actor or scalar['model']!=value['model']
                            or scalar['native_mapping']!=value['mapping']
                            or scalar['feature_mapping']!=value.get('actor_feature_mapping')
                            or evidence['actor_id']!=actor or evidence['model']!=value['model']
                            or evidence['mapping']!=value['actor_scalar_mapping']
                            or evidence['source_admission']['decision']!='admit'
                            or evidence['implementation_checks']['passed']!=value['actor_scalar_binding_passed']):
                        raise ValueError('Actor scalar binding or evidence identity differs')
                    for key in ('actor_scalar_mapping','actor_scalar_evidence'):
                        candidates[actor][key]=value[key]
                if value.get('source_mappings'):
                    allowed={s['source']+':'+s['representation'] for s in inputs['sources']}
                    if not set(value['source_mappings'])<=allowed:
                        raise ValueError('Candidate mapping refers to an unregistered source representation')
                    for mapping in value['source_mappings'].values():
                        document=read(mapping)
                        if document.get('actor_id')!=actor:raise ValueError('Source mapping belongs to another actor')
                        if document.get('model') and document['model']!=value['model']:
                            raise ValueError('Source mapping belongs to another frozen common model')
                    candidates[actor]['source_mappings']=value['source_mappings']
                if value.get('observation_bundle'):
                    bundle=read(value['observation_bundle'])
                    if bundle['actor_id']!=actor or bundle['model']!=value['model'] or bundle['native_mapping']!=value['mapping']:
                        raise ValueError('Common observation identities differ from the actor candidate')
                    expected={'andy_xsens:MVNX':bundle['native_mapping'],'andy_optical:CSV':bundle['optical_mapping']}
                    if any(value.get('source_mappings',{}).get(k)!=v for k,v in expected.items()):
                        raise ValueError('Common bundle must explicitly preserve both source mappings')
                    candidates[actor]['observation_bundle']=value['observation_bundle']
                if value.get('model_observation_bundle'):
                    bundle=read(value['model_observation_bundle'])
                    if (value.get('observation_bundle') or bundle['actor_id']!=actor
                            or bundle['model']!=value['model'] or bundle['native_mapping']!=value['mapping']
                            or value.get('optical_source_allowed') is not False
                            or 'andy_optical:CSV' in value.get('source_mappings',{})):
                        raise ValueError('Passive model-site definition cannot restore excluded optical eligibility')
                    candidates[actor]['model_observation_bundle']=value['model_observation_bundle']
    objects = {}; roster = {}; actors = {}
    for key,value in old.items():
        if key.startswith('actor:'):
            continue
        kind = ('gold_aggregate' if key.startswith('gold:') else 'source_inventory' if key.startswith('actor_catalog:')
                else 'baseline_mapping' if key.startswith('baseline:') else 'actor_compatibility' if key.startswith('actor_compatibility:')
                else 'exposure_inventory')
        objects[key] = {**deepcopy(value), 'protocol':pid, 'object_kind':kind}
        if kind == 'baseline_mapping':
            method=value['method']; matches=[c for c in candidates.values() if method in c.get('methods',[])]
            if len(matches)!=1:raise ValueError('Baseline must name its actual unique virtual actor')
            c=matches[0];objects[key].update(actor_id=c['actor_id'],model=c['model'],mapping=None,
                source_definition=c['actor_receipt'],observables=protocol['baseline_representations'][method])
    source_definition = {s['id']:s for s in protocol['gold_sources']}
    for spec in inputs['sources']:
        source=spec['source']; representation=spec['representation']; rows=source_roster(spec)
        roster[source+':'+representation] = rows
        for aid,row in sorted(rows.items()):
            if row['decision']=='exclude':
                continue
            a=actors.setdefault(aid, {'actor_id':aid, 'sources':[], 'source_evidence':[],
                                      'natural_identity_verified':row['natural_identity_verified']})
            if source not in a['sources']:a['sources'].append(source)
            if spec['inventory'] not in a['source_evidence']:a['source_evidence'].append(spec['inventory'])
            candidate = candidates.get(aid,{})
            mapping = candidate.get('mapping') if source=='collaborate_bvh' or representation=='MVNX' else None
            mapping = candidate.get('source_mappings',{}).get(source+':'+representation,mapping)
            objects['gold_map:'+source+':'+representation+':'+aid] = {
                'object_kind':'gold_mapping','actor_id':aid,'source':source,'representation':representation,
                'protocol':pid,'model':candidate.get('model'),'mapping':mapping,
                'source_definition':spec['inventory'],'source_admission':row['decision'],
                'reference_class':source_definition[source]['reference_class'],
                'observables':spec['observables'],'body_scope':spec.get('body_scope','full_body')}
            if candidate.get('observation_bundle'):
                objects['gold_map:'+source+':'+representation+':'+aid]['observation_bundle']=candidate['observation_bundle']
            if candidate.get('model_observation_bundle'):
                objects['gold_map:'+source+':'+representation+':'+aid]['model_observation_bundle']=candidate['model_observation_bundle']
    for aid,candidate in candidates.items():
        if aid.startswith('virtual/'):
            actors[aid]={'actor_id':aid,'sources':[],'methods':candidate['methods'],
                         'source_evidence':[candidate['actor_receipt']],'natural_identity_verified':False}
    for aid,actor in actors.items():
        candidate=candidates.get(aid,{})
        body_scope='limited_observation' if set(actor['sources']) <= {'falling_heads_2d','neck_perturbation_positions'} and actor['sources'] else 'full_body'
        objects['actor:'+aid]={**actor,'object_kind':'actor','protocol':pid,'body_scope':body_scope,
            'model':candidate.get('model'),'candidate_evidence':candidate.get('candidate_evidence',candidate.get('actor_receipt')),
            'candidate_is_A_certificate':False}
        if candidate.get('observation_bundle'):
            objects['actor:'+aid]['observation_bundle']=candidate['observation_bundle']
        if candidate.get('model_observation_bundle'):
            objects['actor:'+aid]['model_observation_bundle']=candidate['model_observation_bundle']
        for key in ('actor_feature_mapping','actor_feature_evidence','actor_scalar_mapping','actor_scalar_evidence'):
            if candidate.get(key):objects['actor:'+aid][key]=candidate[key]
    # Every object is versioned by all of its bound identities, including absence.
    for key,binding in objects.items():
        binding['object_id']=key;binding['version']=identity(binding)
    return dict(sorted(objects.items())),roster


def contract_for(binding):
    kind=binding['object_kind']; full=binding.get('body_scope','full_body')=='full_body'
    if kind=='actor':
        names=['identity_and_parameter_provenance','fixed_geometry_and_identifiability','frames_axes_zero_lock_coupling',
               'approved_ROM_coordinate_binding','cross_action_common_model','independent_reference_and_exposure']
        if full:names+=['complete_shoulder_connections','complete_head_neck_chain','complete_lower_limb_chain']
        else:names+=['supported_structure_and_unobservable_quantities']
        assets=['model'];grants=['frozen_actor_with_declared_support']
    elif kind in ('gold_mapping','baseline_mapping'):
        names=['all_native_fields_and_decoder','clock_units_and_world_axes','local_points_and_frame_semantics',
               'cross_pose_and_cross_action_fixed_mapping','relative_frames_and_known_perturbations',
               'observable_mask_and_missing_rotation','source_precision_basis','independent_reference_and_exposure',
               'actor_identity_and_model_binding']
        if full:names+=['complete_shoulder_observations','complete_head_neck_observations','complete_lower_limb_observations']
        assets=['model','mapping','source_definition'];grants=['mapping_of_explicitly_qualified_observables']
    elif kind=='actor_compatibility':
        names=['actual_baseline_asset_identity','all_retained_actor_pairings','fixed_geometry_compatibility_or_explicit_virtual_identity']
        assets=[];grants=['explicit_actor_correspondence_scope']
    else:
        names=['complete_original_denominator','all_retained_objects_accounted','source_exclusions_do_not_grant_qualification',
               'exposure_history_and_independent_reference']
        assets=[];grants=['complete_object_accounting']
    if binding.get('observation_bundle'):assets+=['observation_bundle']
    if binding.get('model_observation_bundle'):assets+=['model_observation_bundle']
    for key in ('actor_feature_mapping','actor_feature_evidence','actor_scalar_mapping','actor_scalar_evidence'):
        if binding.get(key):assets+=[key]
    checks={n:{'reference_class':'contract_evidence','reference_origins':['raw_source','native_provided','independent_measurement','known_state','immutable_ledger']} for n in names}
    if 'source_precision_basis' in checks:
        measured=binding.get('reference_class')=='measurement'
        checks['source_precision_basis']={'reference_class':'measurement' if measured else 'deterministic',
            'reference_origins':['independent_measurement'] if measured else ['native_provided','known_state'],
            'rule':'Freeze independent calibration/repeated-measurement accuracy; current alignment residuals cannot define the bound.' if measured else 'Freeze floating, serialization and quantization error propagation; structural approximation is not numerical error.'}
    return {'schema':'osim-alignment-acceptance-contract-v1','object_id':binding['object_id'],
        'object_version':binding['version'],'checks':checks,'grants':grants,'required_binding_assets':assets,
        'scope':binding.get('observables',binding.get('body_scope','accounting')),
        'rules':{'missing_evidence':'unqualified','K_reference_forbidden':True,'measurement_accuracy_not_inferred_from_residual':True,
            'no_SE3_from_positions_alone':True,'calibration_action_balanced':True,'candidate_pool_selection_forbidden':True,
            'source_origin_is_not_joint_centre':True,'source_segment_translation_is_observation_not_K_DOF':True,
            'zero_translation_joint_closure_is_not_a_universal_mapping_test':True,
            'whole_shoulder_not_proven_by_five_body_origins':True}}


def build_registry(inputs, output):
    specs,roster=object_specs(inputs);objects={}
    for key,binding in specs.items():
        ref=write_new(Path(output)/'contracts'/(identity(key)+'.json'),contract_for(binding))
        objects[key]={**binding,'acceptance_contract':ref}
    return {'schema':'osim-alignment-object-registry-v2','inputs':inputs,'source_rosters':roster,
        'required_objects':objects,'historical_requirements':inputs['previous_requirements'],
        'index_is_A_certificate':False,'A_passed':False,'k2_0_allowed':False}


def checked_registry(document):
    specs,roster=object_specs(document['inputs']);actual=document['required_objects']
    if set(actual)!=set(specs) or document['source_rosters']!=roster:
        raise ValueError('Frozen required objects or source rosters changed')
    for key,binding in specs.items():
        submitted=deepcopy(actual[key]);ref=submitted.pop('acceptance_contract',None)
        if submitted!=binding or not ref or read(ref)!=contract_for(binding):
            raise ValueError('Object identity or complete acceptance contract changed')
    return actual
