"""Publish only completed, audited Dev v3 targets; small Git-facing identities."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS,CACHE_FIELDS,HandoffRejected,target_fingerprint
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import request_v3_3_actor,verify_final_receipt,validate_reuse
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_3_blackout_break_refresh')
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def compact_scope(s):
    result={k:s[k] for k in ('frames','convergence_fraction','fit_unresolved_frames','target_not_met_frames','target_met_fraction','pooled_position_mm','pooled_relative_rotation_deg','geometry','boundary_frames')}
    body=max(s['position_mm'],key=lambda k:s['position_mm'][k]['p95'] or -1)
    result['worst_position_segment']=dict(body=body,p95_mm=s['position_mm'][body]['p95'])
    result['LUpperArm_p95_mm']=s['position_mm']['LUpperArm']['p95']
    return result


def publication():
    regref=asset(OUT/'registration.json');reg=read(regref);protocol=read(reg['protocol']);contract=copy.deepcopy(read(protocol['v3_contract']));old_registry=read(contract['target_registry']);registry=copy.deepcopy(old_registry);actors={}
    if [a['actor_id'] for a in reg['actors']]!=list(DEV_ACTORS):raise ValueError('Wrong admitted Dev scope')
    for row in registry['actors']:row.update(version='v3.3',receipt=None,state='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready')
    for a in reg['actors']:
        aid=a['actor_id'];folder=OUT/aid.replace('/','__');freeze_ref=read(asset(folder/'selected_freeze_v3_3.json'));freeze=read(freeze_ref)
        audit_ref=read(asset(folder/'selected_audit.json'));audit=read(audit_ref);expected=sum(m['expected_frames'] for m in a['motions'])
        if audit['frames']!=expected or len(audit['records'])!=len(a['motions']):raise ValueError('Incomplete denominator')
        if any(audit[k] is not True for k in ('model_hashes_unchanged','input_hashes_unchanged','all_original_frames_retained')):raise ValueError('Preservation failed')
        if audit['noncalibration_parameter_updates'] or audit['causality_future_reads']:raise ValueError('Leakage detected')
        for n in audit['native_audits']:
            if max(n[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))>1e-10:raise ValueError('Native mismatch')
            if n['constraint_satisfaction_fraction']!=1 or any(n['locked_coordinate_movement_rad'].values()) or n['coupling_max_error_rad']>1e-12:raise ValueError('Constraint failed')
        proxy_ref=asset(folder/'foot_proxy_definition.json')
        event_ref=asset(folder/'events/result.json');event_check=read(event_ref)
        reuse_ref=asset(folder/'reuse_receipt.json') if (folder/'reuse_receipt.json').exists() else None
        if reuse_ref:validate_reuse(reuse_ref)
        prior_root=Path(protocol['v3_1_registration']['path']).parent/aid.replace('/','__')
        prior_audit=read(asset(prior_root/'audit/result.json'))
        v32_root=Path(protocol['v3_2_registration']['path']).parent/aid.replace('/','__')
        v32_audit=read(read(asset(v32_root/'selected_audit.json')))
        v32_events=read(asset(v32_root/'events/result.json'))
        evidence=[audit_ref,proxy_ref,audit['unresolved_ledger'],*read(proxy_ref)['geometry_sources']];jumps={}
        for ref in audit['records']:
            record=read(ref);evidence += [ref,record['states'],record['errors'],record['dynamics']['arrays'],record['dynamics']['derivatives']]
            if record['history']['future_reads']!=0:raise ValueError('Future read')
        for role in ('calibration','validation'):
            rows=[read(r) for r in audit['records'] if read(r)['role']==role]
            jumps[role]=dict(adjacent_pairs=sum(r['jumps']['source_continuous_pairs']['adjacent_pairs'] for r in rows),over_5deg_pairs=sum(r['jumps']['source_continuous_pairs']['any_coordinate_over_5deg_pairs'] for r in rows),maximum_deg=max((r['jumps']['source_continuous_pairs']['maximum_coordinate_jump_deg'] for r in rows if r['jumps']['source_continuous_pairs']['maximum_coordinate_jump_deg'] is not None),default=None))
            jumps[role].update(all_adjacent_pairs=sum(r['jumps']['all_original_pairs']['adjacent_pairs'] for r in rows),
                all_over_5deg_pairs=sum(r['jumps']['all_original_pairs']['any_coordinate_over_5deg_pairs'] for r in rows),
                all_maximum_deg=max((r['jumps']['all_original_pairs']['maximum_coordinate_jump_deg'] for r in rows if r['jumps']['all_original_pairs']['maximum_coordinate_jump_deg'] is not None),default=None))
        evidence += [event_ref,*event_check['records'],*[read(r)['events'] for r in event_check['records']]]
        if reuse_ref:evidence += [reuse_ref,read(reuse_ref)['previous_audit'],read(reuse_ref)['previous_solve'],*read(reuse_ref)['inputs_and_geometry']]
        for ref in evidence+freeze['immutable_assets']:verify_asset(ref)
        display={role:{**audit['scopes'][role]['all'],**compact_scope(audit['scopes'][role]['all']),'motions':sum(r['role']==role for r in a['motions'])} for role in ('calibration','validation')}
        dynamics=dict(samples=sum(r['samples'] for r in audit['dynamics']),linear_peak_N=max((r['linear_peak_N'] for r in audit['dynamics'] if r['linear_peak_N'] is not None),default=None),rotation_peak_Nm=max((r['rotation_peak_Nm'] for r in audit['dynamics'] if r['rotation_peak_Nm'] is not None),default=None),
            alarm_motions=[r['motion_id'] for r in audit['dynamics'] if r['linear_spike_alarm']],finite=True,force_eligible=False,
            old_v3_alarm_motions=sum(r['old_v3_raw_alarm'] for r in audit['dynamics']),new_unsegmented_derivatives_computed=False,
            undefined_frames=sum(r['undefined_frames'] for r in audit['dynamics']),defined_frames=sum(r['defined_frames'] for r in audit['dynamics']),
            unassessable_motions=sum(r['linear_spike_alarm'] is None for r in audit['dynamics']),source_segments_only=True,
            v3_1_alarm_motions=sum(bool(r['linear_spike_alarm']) for r in prior_audit['dynamics']),v3_1_samples=sum(r['samples'] for r in prior_audit['dynamics']),v3_2_alarm_motions=sum(bool(r['linear_spike_alarm']) for r in v32_audit['dynamics']),v3_2_samples=sum(r['samples'] for r in v32_audit['dynamics']))
        old_audit=read(audit['old_v3_audit'])
        summary=write_new(folder/'publication_summary_v3_3.json',dict(actor_id=aid,version='v3.3',scopes=display,records=audit['records'],model_hashes_unchanged=True,full_audit=audit_ref,foot_proxy_definition=proxy_ref,
            domain_rows={role:{kind:compact_scope(s) for kind,s in audit['scopes'][role]['domain'].items()} for role in display},
            standing={role:{side:compact_scope(s) for side,s in audit['scopes'][role]['standing'].items()} for role in display},
            fixed_v3_standing={role:{side:compact_scope(s) for side,s in audit['scopes'][role]['fixed_v3_standing'].items()} for role in display},
            comparison_v3={role:compact_scope(old_audit['scopes'][role]['all']) for role in display},
            comparison_v3_1={role:compact_scope(prior_audit['scopes'][role]['all']) for role in display},
            comparison_v3_2={role:compact_scope(v32_audit['scopes'][role]['all']) for role in display},
            projection_mode='reused_v3_1' if reuse_ref else 'rerun',source_events=dict(v3_1=event_check['previous_source_breaks'],v3_2=v32_events['source_breaks'],v3_3=event_check['source_breaks']),
            standing_cohort='Own v3.3 target and separately frozen-v3 target cohorts; knee <=15 deg and abs(hip flexion)<=15 deg; not measured contact truth',jumps=jumps,dynamics=dynamics,
            native_max_m=max(n['canonical_position_max_m'] for n in audit['native_audits']),future_reads=0,all_original_frames_retained=True))
        receipt=write_new(folder/'target_evidence_v3_3.json',dict(schema='a-to-k-frozen-actor-v1',geometry_version='v3',v3_geometry_evidence=next(r['receipt'] for r in old_registry['actors'] if r['actor_id']==aid),source_id=a['source_id'],actor_id=aid,partition='development',version='v3.3',
            projection_mode='reused_v3_1' if reuse_ref else 'rerun',reused_projection=reuse_ref,source_event_check=event_ref,
            target_family=contract['target_family'],base_model=contract['base_model'],model_contract=contract['model_contract'],actor_certificate=a['certificate'],m_a_native=a['model'],
            m_k_actor=freeze['model'],head_neck_attachment=freeze['attachment'],mapping=freeze['mapping'],calibration_only=True,frozen=True,
            fixed_configuration_sha256=target_fingerprint(freeze['model']['path']),calibration_evidence=[regref,freeze_ref,*freeze['immutable_assets']],independent_validation=[summary,*evidence],
            target_ready_scope='Frozen source/geometry/domain/attachment/identity and all-frame native readback; not universal pose accuracy or dynamics eligibility',
            public_ROM_contract=a['ROM_contract'],public_ROM_sets=a['ROM_sets'],**FLAGS))
        next(r for r in registry['actors'] if r['actor_id']==aid).update(receipt=receipt,state='target_ready')
        actors[aid]=dict(receipt=receipt,evaluation=summary,audit=audit_ref,freeze=freeze_ref)
    registry.update(version='v3.3',state='sixteen_development_ready_nine_heldout_sealed',v3_unchanged=read(protocol['v3_contract'])['target_registry'])
    rr=write_new(CFG/'k_actor_registry_v3_3.json',registry)
    # No detached seven-hash receipt in this hash graph: registry -> target
    # evidence -> evaluation. Final receipts bind the resulting contract.
    contract.update(target_registry=rr,actor_version='v3.3',active_actor_version='v3.3',v3_3_run_root=str(OUT),solver_identity=reg['protocol'],development_projection_actors=list(DEV_ACTORS),reused_geometry_contract=protocol['v3_contract'],previous_projection_contract=protocol['v3_2_contract'],reused_projection_run_roots=[str(Path(protocol['v3_1_registration']['path']).parent)],geometry_version='v3')
    contract['error_accounts']['projection_background'].update(status='sixteen_development_source_continuity_refresh_measured')
    contract['error_accounts']['projection_background'].pop('pilot_index',None)
    cref=write_new(CFG/'a_to_k_skeleton_contract_v3_3.json',contract);gates=[]
    for row in contract['allowlist']:
        try:
            target=request_v3_3_actor(cref,row['source_id'],row['actor_id'],row['motions'][0],reg['protocol'])
            hashes=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,target.model.sha256,target.attachment.sha256,target.mapping.sha256,cref['sha256'],reg['protocol']['sha256']]))
            final=write_new(OUT/row['actor_id'].replace('/','__')/'frozen_actor_receipt_v3_3.json',dict(schema='frozen-actor-cache-receipt-v3.3',actor_id=row['actor_id'],version='v3.3',geometry_version='v3',target_evidence=target.receipt.as_dict(),
                contract=cref,solver=reg['protocol'],cache_fields=hashes,cache_key=target.cache_identity,model=target.model.as_dict(),attachment=target.attachment.as_dict(),**FLAGS))
            verify_final_receipt(target,final);actors[row['actor_id']]['final_receipt']=final
            gates.append(dict(actor_id=row['actor_id'],partition='development',state='target_ready',cache_key=target.cache_identity,cache_fields=hashes))
        except HandoffRejected as e:
            if row['partition']!='heldout_test' or e.reason!='heldout_test_sealed':raise
            gates.append(dict(actor_id=row['actor_id'],partition=row['partition'],state=e.reason))
    index=write_new(OUT/'handoff_index_v3_3.json',dict(schema='development-projection-index-v3.3',actors=actors,registration=regref,contract=cref,
        development_count=16,heldout_sealed_count=9,target_ready_count=16,global_A_qualified=False,baseline_degradation_fits=0,native_dynamics_audit_only=True))
    write_new(OUT/'two_layer_gate_v3_3.json',dict(contract=cref,actors=gates,target_ready=16,heldout_sealed=9,development_unready=0))
    cfg=read(asset(CFG/'dashboard_closure_v1.json'));cfg['handoff'].update(contract=cref,solver_identity=reg['protocol'],actor_version='v3.3',external_run_root=str(OUT),run_relative='__external_s6_v3_3__',frozen_run_roots=contract['reused_projection_run_roots'])
    cfg['development_pilot']=dict(index=index,historical_roster_reader_disabled=True)
    path=CFG/'dashboard_closure_v1.json';path.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
    write_new(OUT/'publication_v3_3.json',dict(contract=cref,registry=rr,index=index,dashboard=asset(path)))


def main():
    os.chdir(OUT);denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v2.json')),OUT/'publication_denied.jsonl')
    publication()
    write_new(OUT/'publication_completed.json',dict(heldout_denied=denied))


if __name__=='__main__':main()
