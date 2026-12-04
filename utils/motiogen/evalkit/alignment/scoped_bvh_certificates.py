"""Close retained BVH representation objects without enabling global K or loads."""
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read
from .articulated import FixedSkeleton
from .certificates import certificate_issues
from .fixed_skeleton_features import build_mapping,rom_report,evaluate,DENIALS
from .fixed_feature_validation import validate,prescribed_states
from .fixed_tree_ik import forward


def scoped_issues(binding,certificate):
    issues=certificate_issues(binding,certificate)
    try: contract=read(binding['acceptance_contract'])
    except (OSError,ValueError,TypeError,KeyError): return issues+['invalid_scoped_contract']
    for flag in contract['required_false_flags']:
        if certificate.get(flag) is not False:issues.append('unauthorized_scope:'+flag)
    if certificate.get('scope')!=contract['object_scope']:issues.append('object_scope_changed')
    return issues


def source_evidence_ok(row,sk):
    records=row['recordings'];p=row['precision']
    return (row['status']=='passed' and row['source_mapping_fixed'] is True
        and row['independent_reference'] is True and row['k_fit_used'] is False
        and row['optimization_used'] is False and set(row['parts'])==set(sk.names)
        and row['known_states']['status']=='passed'
        and row['known_states']['perturbation_response']['status']=='passed'
        and len(records)>0 and all(r['status']=='passed' and r['fixed_geometry_passed']
            and r['maximum_all_frame_geometry_error_m']<=p['translation_m']
            and r['translation_max_m']<=p['translation_m'] and r['rotation_max_rad']<=p['rotation_rad'] for r in records))


def run(output,root):
    from osim_alignment import environment
    output.mkdir(parents=True,exist_ok=False)
    base=root/'develop_logs/test_runs/20261125_osim_admitted_actors'
    models=read(asset(base/'models_v3/index.json'));validation=read(asset(base/'validation_v4/index.json'))
    old={r['actor_id']:r for r in validation['actors']}
    contract_ref=asset(root/'config/evalkit_osim_alignment_v1/bvh_public_binding_acceptance_v1.json');contract=read(contract_ref)
    rom_ref=asset(root/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json');rom=read(rom_ref)
    rom_sets={'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']};verify_asset(rom_sets)
    policy_ref=asset(root/'config/evalkit_osim_alignment_v1/fixed_skeleton_public_features_v1.json')
    paths=[Path(__file__),root/'utils/motiogen/evalkit/alignment/fixed_skeleton_features.py',
        root/'utils/motiogen/evalkit/alignment/fixed_feature_validation.py',root/'utils/motiogen/evalkit/alignment/certificates.py',
        root/'utils/motiogen/evalkit/alignment/articulated.py',root/'utils/motiogen/evalkit/alignment/fixed_tree_ik.py',
        root/'utils/motiogen/evalkit/rom/geometry.py',root/'utils/motiogen/evalkit/rom/sets.py',
        root/'python/scripts/osim_bvh_public_closure.py']
    refs=[asset(p) for p in paths]+[contract_ref,rom_ref,rom_sets,policy_ref,asset(base/'models_v3/index.json'),asset(base/'validation_v4/index.json')]
    for p in paths:
        target=output/'implementation'/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    for a in models['actors']:
        refs.extend([a['model'],a['receipt'],a['mapping'],old[a['actor_id']]['result']])
    for ref in refs:verify_asset(ref)
    registration=write_new(output/'registration.json',{'actors':[a['actor_id'] for a in models['actors']],
        'acceptance_contract':contract_ref,'identities':refs,'environment':environment(),
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'preregistered_before_feature_validation':True,**DENIALS})
    rows=[]
    if len(models['actors'])!=16 or set(old)!={a['actor_id'] for a in models['actors']}:raise ValueError('Retained BVH roster changed')
    for actor in models['actors']:
        folder=output/actor['actor_id'].replace('/','__');folder.mkdir();receipt=read(actor['receipt']);sk=FixedSkeleton.from_dict(receipt['geometry'])
        prior=read(old[actor['actor_id']]['result']);source_v3=read(actor['mapping']);source_v4=read(prior['mapping'])
        verify_asset(prior['model']);verify_asset(prior['mapping'])
        same_model=actor['model']['sha256']==prior['model']['sha256']
        same_map={k:v for k,v in source_v3.items() if k!='model'}=={k:v for k,v in source_v4.items() if k!='model'}
        equivalence=write_new(folder/'version_equivalence.json',{'model_v3':actor['model'],'validated_model_v4':prior['model'],
            'model_content_equal':same_model,'mapping_v3':actor['mapping'],'validated_mapping_v4':prior['mapping'],
            'mapping_semantics_equal_except_model_path':same_map,'validation':old[actor['actor_id']]['result']})
        mapping=build_mapping(sk,actor['model'],'bvh65');mapping_ref=write_new(folder/'public_features.json',mapping)
        binding={'object_id':actor['actor_id']+':kinematic_and_public_ROM','actor_id':actor['actor_id'],
            'model':actor['model'],'actor_receipt':actor['receipt'],'source_mapping':actor['mapping'],
            'source_validation':old[actor['actor_id']]['result'],'version_equivalence':equivalence,
            'public_features':mapping_ref,'ROM_contract':rom_ref,'ROM_sets':rom_sets,'feature_policy':policy_ref,
            'implementation_registration':registration,'acceptance_contract':contract_ref}
        # Freeze the concrete object before evaluating its new formula probes.
        write_new(folder/'object.json',binding)
        probes=validate(sk,mapping,receipt);probe_ref=write_new(folder/'feature_probes.json',probes)
        local,cases=prescribed_states(sk,mapping);R,P=forward(sk,local,np.zeros((len(local),3)))
        T=np.broadcast_to(np.eye(4),(*P.shape[:2],4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=P
        rom_result=rom_report(evaluate(sk,T,mapping),mapping,rom)
        rom_result['input_scope']='prescribed validation states, not observed motion';rom_diag=write_new(folder/'known_state_ROM.json',rom_result)
        ranges={n for n,s in mapping['features'].items() if s['approved_range']}
        policy=read(policy_ref)
        ok_rom=(ranges==set(policy['approved_range_bindings'])
            and sorted(n for n,s in mapping['features'].items() if s['approved_range'] is None)==sorted(policy['reported_no_approved_range'])
            and mapping['unobservable']==policy['unobservable'])
        statuses={'model_and_mapping_equivalence':same_model and same_map,
            'all_native_parts_and_source_geometry':source_evidence_ok(prior,sk),
            'signed_axes_zero_known_states_and_perturbations':probes['status']=='passed',
            'approved_ROM_asset_and_coverage':ok_rom}
        claims={}
        for name,passed in statuses.items():
            claims[name]={'status':'passed' if passed else 'failed','qualification':'A_check','k_fit_used':False,
                'independent_reference':True,'reference_class':'deterministic',
                'reference_origin':contract['checks'][name]['reference_origins'][0],'binding':binding}
        evidence=write_new(folder/'evidence.json',{'qualification_claims':claims,'feature_probes':probe_ref,
            'known_state_ROM':rom_diag,'prior_source_evidence':old[actor['actor_id']]['result'],
            'version_equivalence':equivalence,'all_native_parts':list(sk.names),
            'source_frames_geometry_checked':sum(r['all_source_frames'] for r in prior['recordings']),
            'source_frames_native_FK_sampled':sum(r['frames'] for r in prior['recordings']),
            'source_motion_ROM_inside_all_frames':'not_claimed'})
        cert={'schema':'osim-alignment-certificate-v1','binding':binding,'status':'passed' if all(statuses.values()) else 'failed',
            'independent_validation':True,'qualification_scope':'complete_A_object','scope':contract['object_scope'],
            'grants':contract['grants'],'checks':{n:{'asset':evidence,'claim_id':n} for n in statuses},
            'k_fit_used':False,'kinematic_representation_qualified':all(statuses.values()),
            'available_ROM_binding_qualified':all(statuses.values()),'all_motion_frames_ROM_qualified':False,**DENIALS}
        cert_ref=write_new(folder/'certificate.json',cert);issues=scoped_issues(binding,cert)
        gate=write_new(folder/'gate.json',{'object':binding,'certificate':cert_ref,'issues':issues,'passed':not issues,**DENIALS})
        rows.append({'actor_id':actor['actor_id'],'certificate':cert_ref,'gate':gate,'passed':not issues,
            'feature_probes':probe_ref,'formula_max_error_deg':probes['formula_max_error_deg'],
            'native_FK_max_m':probes['native_FK_position_max_m'],'native_matrix_max':probes['native_FK_matrix_max'],
            'source_geometry_frames':sum(r['all_source_frames'] for r in prior['recordings']),
            'source_FK_sampled_frames':sum(r['frames'] for r in prior['recordings']),
            'recordings':len(prior['recordings'])})
        print(json.dumps({'actor':actor['actor_id'],'gate_passed':not issues,'issues':issues}),flush=True)
    for ref in refs:verify_asset(ref)
    return write_new(output/'index.json',{'actors':rows,'registration':registration,'passed':all(r['passed'] for r in rows),
        'scope':contract['object_scope'],'global_A_qualified':False,'historical_assets_unchanged':True,**DENIALS})
