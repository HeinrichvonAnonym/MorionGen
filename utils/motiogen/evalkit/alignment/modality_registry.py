"""Explicit user-authorized modality split and representation-only A scope."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from .artifacts import asset, identity, write_new
from .object_registry import read


def articulated_policy_checked(ref):
    p=read(ref)
    if (p.get('schema')!='osim-optical-articulated-policy-v1'
            or p.get('authority')!='explicit_user_instruction'
            or p.get('source')!='andy_optical'
            or p.get('pose_solver')!='global_articulated_OSIM_IK'
            or p.get('segment_minimum_marker_gate') is not False
            or p.get('engineering_threshold_status')!='pending_user_confirmation_after_distributions'
            or p.get('engineering_acceptance') is not None
            or p.get('optical_model_uses_IMU') is not False
            or p.get('repaired_values_in_acceptance') is not False):
        raise ValueError('Articulated optical scope or pending threshold authority changed')
    return p


def policy_checked(ref):
    p=read(ref)
    if (p.get('schema')!='osim-representation-mapping-policy-v1' or p.get('authority')!='explicit_user_instruction'
            or p['optional_sources']!=['andy_xsens'] or p['optical_model_uses_IMU'] is not False
            or p['cross_modal_agreement_required'] is not False or p['absolute_anatomy_required'] is not False
            or p['independent_sensor_accuracy_required'] is not False
            or p['engineering_acceptance']['position_p95_m']!=.005
            or p['engineering_acceptance']['rotation_geodesic_p95_deg']!=1.
            or p['repair']['maximum_endpoint_interval_s']!=.1
            or p['repair']['repaired_values_in_alignment_acceptance'] is not False):
        raise ValueError('User-approved modality or representation qualification boundary changed')
    return p


def specs(inputs):
    from .requirements import checked_requirements
    p=policy_checked(inputs['policy']);previous=checked_requirements(read(inputs['previous_requirements']))
    workflow=inputs.get('optical_workflow_policy')
    if workflow:articulated_policy_checked(workflow)
    protocol=identity(read(inputs['protocol']))
    roster=read(inputs['original_optical_inventory']);records=roster['records']
    actors=sorted({r['actor_id'] for r in records})
    if (len(records)!=p['optical_original_records'] or len(actors)!=p['optical_original_actors']
            or len({r['member'] for r in records})!=len(records)):
        raise ValueError('Original optical denominator must be preserved')
    objects={}
    for key,value in previous.items():
        v=deepcopy(value)
        inherited_precision=None
        if inputs.get('preserve_deterministic_precision') and v.get('acceptance_contract'):
            rule=read(v['acceptance_contract']).get('checks',{}).get('source_precision_basis')
            if rule and rule.get('reference_class')=='deterministic':inherited_precision=rule
        for field in ('acceptance_contract','object_id','version'):v.pop(field,None)
        if inherited_precision:v['source_precision_rule']=inherited_precision
        if key.startswith('actor:andy/'):
            if 'andy_xsens' not in v.get('sources',[]):continue
            natural=v['actor_id'];key='actor:'+natural+':imu'
            v.update(natural_actor_id=natural,modality='imu',sources=['andy_xsens'],participation='optional')
            v.pop('observation_bundle',None);v.pop('model_observation_bundle',None)
        elif v.get('source')=='andy_optical' and v.get('object_kind')=='gold_mapping':continue
        elif v.get('source')=='andy_xsens':
            v.update(modality='imu',participation='optional')
            if v.get('actor_id'):v.update(natural_actor_id=v['actor_id'],actor_object_id='actor:'+v['actor_id']+':imu')
        if v.get('source')=='andy_optical':
            v.update(modality='optical',source_review='all_original_records_pending_reassessment',
                     source_definition=inputs['original_optical_inventory'])
        v.setdefault('participation','mandatory');objects[key]=v
    for natural in actors:
        actor_key='actor:'+natural+':optical'
        objects[actor_key]={'object_kind':'actor','actor_id':natural,'natural_actor_id':natural,
            'modality':'optical','sources':['andy_optical'],'body_scope':'full_body',
            'model':None,'mapping':None,'participation':'mandatory','candidate_is_A_certificate':False,
            'source_evidence':[inputs['original_optical_inventory']],'source_review':'pending_reassessment'}
        objects['gold_map:andy_optical:CSV:'+natural]={'object_kind':'gold_mapping','actor_id':natural,
            'natural_actor_id':natural,'actor_object_id':actor_key,'modality':'optical','source':'andy_optical',
            'representation':'CSV','participation':'mandatory','body_scope':'full_body','model':None,'mapping':None,
            'source_definition':inputs['original_optical_inventory'],'source_admission':'retained_pending_admission',
            'observables':'All 43 named original point fields; independently supported directions/frames only.'}
    for ref in inputs.get('optical_candidate_indexes',[]):
        for row in read(ref)['actors']:
            c=read(row['result']);natural=c['natural_actor_id']
            if workflow and c.get('pose_solver')!='global_articulated_OSIM_IK':
                raise ValueError('Stopped cluster-placement candidates cannot bind the articulated workflow')
            if workflow and articulated_policy_checked(workflow).get('model_family'):
                if c.get('model_family') != articulated_policy_checked(workflow)['model_family']:
                    raise ValueError('Stopped model family cannot bind the current optical workflow')
            if natural not in actors or c.get('modality')!='optical' or c.get('uses_IMU') is not False:
                raise ValueError('Optical candidate must be independent of IMU and belong to the original roster')
            model=c.get('model');mapping=c.get('mapping')
            if model:
                from .artifacts import verify_asset
                verify_asset(model);m=read(mapping)
                if (m.get('natural_actor_id')!=natural or m.get('modality')!='optical'
                        or m.get('model')!=model or m.get('uses_IMU') is not False):
                    raise ValueError('Optical model and mapping identities differ')
                for key in ('actor:'+natural+':optical','gold_map:andy_optical:CSV:'+natural):
                    objects[key].update(model=model,mapping=mapping,candidate_evidence=row['result'])
    for key,v in objects.items():
        if workflow and (v.get('source')=='andy_optical' or v.get('sources')==['andy_optical']):
            v['optical_workflow_policy']=workflow
        v['protocol']=protocol
        v['qualification_policy']=inputs['policy'];v['qualification_scope']='representation_to_fixed_OSIM'
        v['object_id']=key;v['version']=identity(v)
    return dict(sorted(objects.items()))


def contract(binding, policy):
    kind=binding['object_kind'];assets=[]
    if kind=='actor':
        names=['identity_and_parameter_provenance','frozen_model_geometry_and_frames','declared_observation_support',
               'cross_action_fixed_model','calibration_validation_separation']
        assets=['model'];grants=['fixed_representation_actor_with_declared_support']
    elif kind in ('gold_mapping','baseline_mapping'):
        names=['native_fields_clock_units_axes','fixed_local_observation_mapping','cross_action_and_pose_consistency',
               'independent_original_validation_observations','known_state_roundtrip_and_perturbations',
               'observable_mask_and_repair_separation','actor_modality_model_identity']
        assets=['model','mapping','source_definition'];grants=['qualified_representation_observables_only']
    elif kind=='actor_compatibility':
        names=['actual_asset_identity','explicit_actor_and_modality_pairings','geometry_compatibility_or_virtual_identity']
        grants=['explicit_actor_correspondence_scope']
    else:
        names=['complete_original_denominator','all_required_objects_accounted','source_disposition_and_exposure_history']
        grants=['complete_object_accounting']
    result={'schema':'osim-alignment-acceptance-contract-v1','object_id':binding['object_id'],
        'object_version':binding['version'],'required_binding_assets':assets,'grants':grants,
        'checks':{n:{'reference_class':'representation_mapping','reference_origins':
            ['raw_source','known_state','native_provided','immutable_ledger']} for n in names},
        'engineering_acceptance':policy['engineering_acceptance'],
        'unproven_separate_claims':['absolute_anatomical_accuracy','independent_sensor_accuracy','K','X','KX','load_validity'],
        'rules':{'cross_modal_reference_required':False,'K_reference_forbidden':True,
            'repaired_values_are_independent_reference':False,'support_points_are_sole_validation':False,
            'no_rotation_grant_from_positions_alone':True,'source_origins_are_not_joint_centres':True}}
    if binding.get('source_precision_rule'):
        result['checks']['source_precision_basis']=binding['source_precision_rule']
        result['engineering_acceptance']=None
        result['precision_scope']='Retain the independently frozen numerical/serialization bound; optical 5mm/1degree does not relax deterministic representations.'
    if binding.get('optical_workflow_policy'):
        workflow=articulated_policy_checked(binding['optical_workflow_policy'])
        result['engineering_acceptance']=None
        result['engineering_threshold_status']=workflow['engineering_threshold_status']
        result['rules'].update(support_points_are_sole_validation=True,
            per_segment_independent_holdout_required=False,
            reconstruction_is_independent_pose_truth=False,
            global_articulated_OSIM_IK_required=True)
        result['checks'].pop('independent_original_validation_observations',None)
        for name in ('raw_reliable_cross_action_marker_reconstruction',
                     'frozen_whole_body_geometry_and_marker_attachments',
                     'observed_and_prior_constrained_DOF_disclosure',
                     'native_FK_and_legal_coordinate_checks',
                     'user_confirmed_engineering_thresholds'):
            result['checks'][name]={'reference_class':'articulated_optical_mapping',
                'reference_origins':['raw_source','known_state','native_provided','immutable_ledger']}
        result['unproven_separate_claims']+=['independent_joint_pose_accuracy','bone_fixed_marker_attachments']
    return result


def build(inputs, output):
    policy=policy_checked(inputs['policy']);objects=specs(inputs)
    for key,v in objects.items():
        v['acceptance_contract']=write_new(Path(output)/'contracts'/(identity(key)+'.json'),contract(v,policy))
    return {'schema':'osim-modality-object-registry-v3','inputs':inputs,'required_objects':objects,
            'historical_results_preserved':True,'A_passed':False,'k2_0_allowed':False}


def checked(document):
    expected=specs(document['inputs']);policy=policy_checked(document['inputs']['policy'])
    if set(expected)!=set(document['required_objects']):raise ValueError('Required modality object set changed')
    for key,value in expected.items():
        actual=deepcopy(document['required_objects'][key]);ref=actual.pop('acceptance_contract',None)
        if actual!=value or not ref or read(ref)!=contract(value,policy):raise ValueError('Modality object or contract changed')
    return document['required_objects']
