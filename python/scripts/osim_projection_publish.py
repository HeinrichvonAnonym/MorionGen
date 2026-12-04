"""Publish two independently audited, immutable pilot targets to the live registry."""
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS,CACHE_FIELDS,target_fingerprint,request_actor,HandoffRejected
from motiogen.evalkit.alignment.core.partitions import PILOT_ACTORS

OUT=ROOT/'develop_logs/test_runs/20261128_dev_actor_projection_pilot'
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def replace_json(path,doc):
    temp=path.with_suffix('.pending');temp.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def main():
    regref=asset(OUT/'registration.json');reg=read(regref)
    contract=json.loads((CFG/'a_to_k_skeleton_contract_v1.json').read_text())
    registry=read(contract['target_registry']);actors={}
    for actor in reg['actors']:
        aid=actor['actor_id'];folder=OUT/aid.replace('/','__')
        freeze_ref=json.loads((folder/'selected_freeze.json').read_text());freeze=read(freeze_ref)
        audit_selector=folder/'selected_audit_v2.json'
        if not audit_selector.exists():audit_selector=folder/'selected_audit.json'
        audit_ref=json.loads(audit_selector.read_text());audit=read(audit_ref)
        geo_ref=json.loads((folder/'selected_geometry.json').read_text());geo=read(geo_ref)
        evaluation=read(audit['source_evaluation'])
        if (audit['actor_id']!=aid or geo['actor_id']!=aid or audit['noncalibration_parameter_updates']!=0
                or audit['heldout_motion_reads']!=0 or audit['all_frame_native_body_count']!=22
                or audit['all_original_frames']!=evaluation['all_original_frames']
                or max(audit['native_export_position_max_m'],audit['native_export_matrix_max'],
                       audit['canonical_position_max_m'],audit['canonical_matrix_max'])>1e-10):
            raise ValueError('Pilot audit incomplete')
        evidence=[audit_ref,geo_ref,audit['source_evaluation'],geo['definition']]
        for summary in [audit,evaluation,geo]:
            if {read(r)['motion_id'] for r in summary['records']}!={r['motion_id'] for r in actor['motions']}:
                raise ValueError('Original motion denominator changed')
            for ref in summary['records']:
                r=read(ref);evidence.extend([ref,r.get('states',r.get('errors'))])
        for ref in [*evidence,*freeze['immutable_assets']]:verify_asset(ref)
        public=copy.deepcopy(audit)
        for scope in public['scopes']:public['scopes'][scope]['sole_proxy']=geo['scopes'][scope]
        public['sole_proxy_definition']=geo['definition'];public['sole_proxy_result']=geo_ref
        summary_ref=write_new(folder/'publication_summary.json',public)
        receipt=write_new(folder/'frozen_actor_receipt.json',{'schema':'a-to-k-frozen-actor-v1',
            'source_id':actor['source_id'],'actor_id':aid,'partition':'development','version':'v1',
            'target_family':contract['target_family'],'base_model':contract['base_model'],'model_contract':contract['model_contract'],
            'actor_certificate':actor['certificate'],'m_a_native':actor['model'],'m_k_actor':freeze['model'],
            'head_neck_attachment':freeze['attachment'],'mapping':freeze['mapping'],'calibration_only':True,'frozen':True,
            'fixed_configuration_sha256':target_fingerprint(freeze['model']['path']),
            'calibration_evidence':[regref,freeze_ref,*freeze['immutable_assets']],
            'independent_validation':[summary_ref,*evidence],
            'target_ready_scope':'content/structure/independent native readback; NOT universal pose accuracy or dynamics',
            'public_ROM_contract':actor['ROM_contract'],'public_ROM_sets':actor['ROM_sets'],**FLAGS})
        entry=next(e for e in registry['actors'] if e['actor_id']==aid)
        if entry.get('receipt') is not None:raise ValueError('A target for this actor/version is already registered')
        entry.update(receipt=receipt,state='target_ready')
        actors[aid]={'receipt':receipt,'evaluation':summary_ref,'audit':audit_ref,'geometry':geo_ref,'freeze':freeze_ref}
    if set(actors)!=set(PILOT_ACTORS):raise ValueError('Exactly two pilot targets required')
    index=write_new(OUT/'handoff_index.json',{'schema':'development-projection-pilot-index-v1','actors':actors,
        'development_count':16,'heldout_sealed_count':9,'target_ready_count':2,'global_A_qualified':False,
        'other_development_runs':0,'baseline_degradation_fits':0,'dynamics_runs':0,
        'strict_mathematical_lower_bound_proved':False,'registration':regref})
    registry.update(state='two_development_pilots_ready',actor_projection_performed=True)
    replace_json(CFG/'k_actor_registry_v1.json',registry)
    contract['target_registry']=asset(CFG/'k_actor_registry_v1.json')
    contract['lifecycle']['projection_executed_this_round']=True
    contract['target_definition']['head_pose_operator']='independent_SO3_head_relative_to_torso; fixed geometry, report-only, no added base body or coordinate'
    contract['error_accounts']['projection_background'].update(status='two_development_pilots_measured',pilot_index=index)
    contract['error_accounts']['projection_background']['causes_scope']='Listed model simplifications are candidate contributors; their separate causal effects were not isolated.'
    contract['gate_semantics']['heldout_test']='sealed throughout development; no caller boolean can unseal'
    contract['gate_semantics']['pilot_scope']='only the two registered development actors were calibrated/projected; other 14 Dev remain target_not_ready'
    replace_json(CFG/'a_to_k_skeleton_contract_v1.json',contract)
    cref=asset(CFG/'a_to_k_skeleton_contract_v1.json');gate_rows=[]
    for row in contract['allowlist']:
        try:
            target=request_actor(cref,row['source_id'],row['actor_id'],row['motions'][0],actor_version='v1',solver_config=regref)
            hashes=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,
                target.model.sha256,target.attachment.sha256,target.mapping.sha256,cref['sha256'],regref['sha256']]))
            gate_rows.append({'actor_id':row['actor_id'],'partition':row['partition'],'state':'target_ready',
                'actor_version':'v1','cache_key':target.cache_identity,'cache_fields':hashes})
        except HandoffRejected as e:
            expected='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready'
            if row['actor_id'] in PILOT_ACTORS or e.reason!=expected:raise
            gate_rows.append({'actor_id':row['actor_id'],'partition':row['partition'],'state':e.reason})
    write_new(OUT/'two_layer_gate.json',{'contract':cref,'actors':gate_rows,'target_ready':2,'heldout_sealed':9,'development_unready':14})
    dashboard=json.loads((CFG/'dashboard_closure_v1.json').read_text())
    dashboard['handoff'].update(contract=cref,solver_identity=regref,run_relative='develop_logs/test_runs/20261128_dev_actor_projection_pilot')
    dashboard['development_pilot']={'index':index,'historical_roster_reader_disabled':True}
    replace_json(CFG/'dashboard_closure_v1.json',dashboard)
    write_new(OUT/'publication.json',{'contract':cref,'registry':asset(CFG/'k_actor_registry_v1.json'),
        'dashboard_config':asset(CFG/'dashboard_closure_v1.json'),'handoff_index':index})
    print('Published 2/16 development targets; 9 held-out actors sealed; 14 development actors unready.')


if __name__=='__main__':main()
