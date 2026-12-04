"""Compact paired evidence and preservation; never solve or update geometry."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh')
CFG=ROOT/'config/evalkit_osim_alignment_v1'
NOTE=ROOT/'develop_logs/notes/20261128_s6_v3_1_continuity_refresh'


def dist(s):return {k:s[k] for k in ('n','rms','p50','p95')}


def compact(s):
    return {**{k:s[k] for k in ('frames','converged_frames','fit_unresolved_frames','no_observation_frames','convergence_fraction')},
        **{k:dist(s[k]) for k in ('pooled_position_mm','pooled_relative_rotation_deg')},
        **{k:{body:dist(v) for body,v in s[k].items()} for k in ('position_mm','relative_rotation_deg','geometry')}}


def geom(s):
    keep=('pelvis_root_position_mm','left_ankle_position_mm','right_ankle_position_mm','LFoot_sole_proxy_height_mm','RFoot_sole_proxy_height_mm','LFoot_sole_proxy_horizontal_mm','RFoot_sole_proxy_horizontal_mm')
    return dict(frames=s['frames'],geometry={k:{metric:s['geometry'][k][metric] for metric in ('rms','p95')} for k in keep},unresolved=s['fit_unresolved_frames'])


def summarize():
    reg=read(asset(OUT/'registration.json'));rows={};alarms=[];unresolved=[];special=[];total=motions=0;oldalarms=newalarms=undefined=noobs=breaks=0;native=position=matrix=0.;tables=[]
    sampling=[]
    tables+=['|演员／集合|帧数|v3 位置 P50 / RMS / P95 (mm)|v3.1 位置 P50 / RMS / P95 (mm)|最差体段 P95：v3 → v3.1 (mm)|未收敛 v3 → v3.1|','|---|---:|---:|---:|---|---:|']
    for actor in DEV_ACTORS:
        folder=OUT/actor.replace('/','__');new=read(asset(folder/'audit/result.json'));old=read(new['old_v3_audit']);total+=new['frames'];motions+=len(new['records'])
        a=dict(frames=new['frames'],audit=asset(folder/'audit/result.json'),geometry=asset(folder/'geometry_reuse_receipt.json'),scopes={},domain={},fixed_v3_standing={},jumps={})
        u=read(new['unresolved_ledger']);unresolved.extend(dict(actor_id=actor,**r) for r in u['frames']);special.extend(dict(actor_id=actor,**r) for r in u['MCSWS01G01R06_recheck'])
        for role in ('calibration','validation'):
            before,after=old['scopes'][role]['all'],new['scopes'][role]['all'];assert before['frames']==after['frames'];a['scopes'][role]=dict(v3=compact(before),v3_1=compact(after))
            a['domain'][role]={kind:geom(s) for kind,s in new['scopes'][role]['domain'].items()}
            a['fixed_v3_standing'][role]={side:geom(s) for side,s in new['scopes'][role]['fixed_v3_standing'].items()}
            def triple(s):return ' / '.join(f"{s['pooled_position_mm'][k]:.2f}" for k in ('p50','rms','p95'))
            def worst(s):
                body=max(s['position_mm'],key=lambda b:s['position_mm'][b]['p95'] or -1);return body+f" {s['position_mm'][body]['p95']:.2f}"
            tables.append(f"|{actor} / {'校准' if role=='calibration' else '验证'}|{before['frames']}|{triple(before)}|{triple(after)}|{worst(before)} → {worst(after)}|{before['fit_unresolved_frames']} → {after['fit_unresolved_frames']}|")
        ds=new['dynamics'];oldalarms+=sum(d['old_v3_raw_alarm'] for d in ds);newalarms+=sum(bool(d['linear_spike_alarm']) for d in ds)
        assert all(d['new_unsegmented_derivatives_computed'] is False for d in ds)
        undefined+=sum(d['undefined_frames'] for d in ds);noobs+=sum(d['no_observation_frames'] for d in ds)
        a['dynamics']=dict(motions=len(ds),old_v3_alarms=sum(d['old_v3_raw_alarm'] for d in ds),segmented_alarms=sum(bool(d['linear_spike_alarm']) for d in ds),
            undefined_frames=sum(d['undefined_frames'] for d in ds),defined_frames=sum(d['defined_frames'] for d in ds),samples=sum(d['samples'] for d in ds),
            unassessable_motions=sum(d['linear_spike_alarm'] is None for d in ds),linear_peak_N=max((d['linear_peak_N'] for d in ds if d['linear_peak_N'] is not None),default=None),
            old_raw_peak_N=max(d['old_v3_raw_peak_N'] for d in ds))
        for d in ds:
            if d['linear_spike_alarm']:alarms.append(dict(actor_id=actor,**d))
            # This is a read-only intersection of already computed samples,
            # not a new derivative or a filter based on a K residual.
            verify_asset(d['arrays'])
            with np.load(d['arrays']['path'],allow_pickle=False) as z:
                oldidx=z['old_v3_indices'];indices=z['indices'];forces=z['raw_ID'];oldforces=z['old_v3_raw_ID'];names=z['coordinate_names'].tolist()
                linear=[names.index(n) for n in ('pelvis_tx','pelvis_ty','pelvis_tz')];lookup={int(i):j for j,i in enumerate(indices)}
                common=np.array([int(i) in lookup for i in oldidx]);newrows=[lookup[int(i)] for i in oldidx[common]]
                assert int(common.sum())==d['original_v3_samples_defined']
                oldpeak=float(abs(oldforces[common][:,linear]).max()) if common.any() else None
                newpeak=float(abs(forces[newrows][:,linear]).max()) if common.any() else None
            sampling.append(dict(actor_id=actor,motion_id=d['motion_id'],old_samples=len(oldidx),shared_source_defined_samples=int(common.sum()),old_samples_source_undefined=int((~common).sum()),
                expanded_segmented_samples=d['samples'],frozen_v3_shared_index_peak_N=oldpeak,v3_1_shared_index_peak_N=newpeak,v3_1_expanded_peak_N=d['linear_peak_N']))
        own=[s for s in sampling if s['actor_id']==actor]
        a['dynamics'].update(shared_index_alarm_motions=sum(s['v3_1_shared_index_peak_N'] is not None and s['v3_1_shared_index_peak_N']>=10000 for s in own),
            old_samples=sum(s['old_samples'] for s in own),shared_source_defined_samples=sum(s['shared_source_defined_samples'] for s in own))
        for ref in new['records']:
            record=read(ref);assert record['source_audit']['all_events_identical'];breaks+=record['source_audit']['source_breaks']
            group=a['jumps'].setdefault(record['role'],dict(all_pairs=0,all_over5=0,continuous_pairs=0,continuous_over5=0,all_max_deg=0.,continuous_max_deg=0.))
            allj=record['jumps']['all_original_pairs'];cj=record['jumps']['source_continuous_pairs'];group['all_pairs']+=allj['adjacent_pairs'];group['all_over5']+=allj['any_coordinate_over_5deg_pairs'];group['continuous_pairs']+=cj['adjacent_pairs'];group['continuous_over5']+=cj['any_coordinate_over_5deg_pairs'];group['all_max_deg']=max(group['all_max_deg'],allj['maximum_coordinate_jump_deg'] or 0);group['continuous_max_deg']=max(group['continuous_max_deg'],cj['maximum_coordinate_jump_deg'] or 0)
        for audit in new['native_audits']:
            native=max(native,*(audit[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max')))
            position=max(position,audit['native_export_position_max_m'],audit['canonical_position_max_m']);matrix=max(matrix,audit['native_export_matrix_max'],audit['canonical_matrix_max'])
            assert audit['constraint_satisfaction_fraction']==1 and not any(audit['locked_coordinate_movement_rad'].values()) and audit['coupling_max_error_rad']<=1e-12
        rows[actor]=a
    assert (motions,total,oldalarms,undefined)==(929,1720965,783,6796)
    alarmref=write_new(OUT/'remaining_force_alarms.json',dict(motions=len(alarms),alarms=alarms,threshold_N=10000,sampled_only=True))
    unresolvedref=write_new(OUT/'unresolved_ledger.json',dict(frames=len(unresolved),all_frames=unresolved,MCSWS01G01R06_recheck=special))
    samplingref=write_new(OUT/'sampling_comparison.json',dict(rows=sampling,rule='Same frozen v3 indices intersect source-defined segments; no new unsegmented derivative; primary results retain all preregistered expanded samples.'))
    summary=dict(schema='s6-v3.1-paired-summary',baseline='4c9a187a',registration=asset(OUT/'registration.json'),actors=rows,total_motions=motions,total_frames=total,
        old_v3_alarm_motions=oldalarms,new_segmented_alarm_motions=newalarms,new_unsegmented_derivatives_computed=False,undefined_derivative_frames=undefined,no_observation_frames=noobs,
        source_breaks=breaks,fit_unresolved_frames=len(unresolved),native_all_frame_max=native,native_position_max_m=position,native_matrix_max=matrix,geometry_recalibrations=0,source_cut_events_identical_to_4c9a187a=True,
        remaining_force_alarms=alarmref,unresolved_ledger=unresolvedref,heldout_payload_reads=0,baseline_degradation_fits=0,A_qualified=False,inertia_verified=False,force_eligible=False)
    summary.update(sampling_comparison=samplingref,shared_original_index_alarm_motions=sum(s['v3_1_shared_index_peak_N'] is not None and s['v3_1_shared_index_peak_N']>=10000 for s in sampling),
        shared_index_unassessable_motions=sum(s['v3_1_shared_index_peak_N'] is None for s in sampling),original_v3_ID_samples=sum(s['old_samples'] for s in sampling),
        shared_source_defined_ID_samples=sum(s['shared_source_defined_samples'] for s in sampling),expanded_segmented_ID_samples=sum(s['expanded_segmented_samples'] for s in sampling))
    ref=write_new(OUT/'paired_summary.json',summary)
    (OUT/'paired_tables.md').write_text('\n'.join(tables)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='actors'},indent=2),flush=True)


def preserve():
    reg=read(asset(OUT/'registration.json'));cfg=read(reg['protocol']);index=read(reg['v3_artifact_index']);refs={r['path']:r for r in index['artifacts']}
    live={str(ROOT/p) for p in ('config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py','utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs')}
    for r in reg['protected_previous']:
        if r['path'] not in live:refs[r['path']]=r
    for ref in (cfg['v3_contract'],cfg['v3_summary'],cfg['forensics_registration'],cfg['forensics_summary']):refs[ref['path']]=ref
    for ref in refs.values():verify_asset(ref)
    events=[]
    for a in reg['actors']:
        actor=a['actor_id'];allowed={m['motion_id']:m for m in a['motions']}
        for p in (OUT/actor.replace('/','__')).glob('*_access.jsonl'):
            for line in p.read_text().splitlines():
                e=json.loads(line);assert e['actor_id']==actor and e['motion_id'] in allowed and e['phase']=='evaluation';verify_asset(e['cache']);events.append((actor,e['motion_id']))
    completed=[read(asset(p)) for p in OUT.glob('completed_*.json')]
    assert len(completed)==33 and all(not x['heldout_denied'] for x in completed)
    for p in OUT.glob('*denied.jsonl'):assert not p.read_text().strip()
    assert read(asset(OUT/'preregistration_receipt.json'))['protocol']==reg['protocol']==asset(CFG/'s6_projection_v3_1.json')
    write_new(OUT/'final_preservation.json',dict(original_v3_assets_verified=len(index['artifacts']),total_distinct_previous_assets_verified=len(refs),all_hashes_unchanged=True,
        checked_assets=list(refs.values()),geometry_recalibrations=0,access_events=len(events),distinct_actor_motion_pairs=len(set(events)),heldout_payload_reads=0,
        heldout_policy='No heldout payload checksum reread; existing sealed registrations only',completed_phases=33,all_original_frames_retained=True,protocol_changed_after_preregistration=False))
    print('Preservation passed',len(refs),flush=True)


def final_index():
    assert read(asset(OUT/'regression_result.json'))['exit_code']==0
    assert read(asset(OUT/'http_check_final/result.json'))['page_script_exit_code']==0
    assert read(asset(OUT/'live_dashboard_validation.json'))['page_script_exit_code']==0
    preserved=read(asset(OUT/'final_preservation.json'));assert preserved['all_hashes_unchanged']
    paths=[OUT/p for p in ('registration.json','environment.json','preregistration_receipt.json','preservation_before.json','final_preservation.json','paired_summary.json','remaining_force_alarms.json','unresolved_ledger.json','sampling_comparison.json',
        'publication_v3_1.json','handoff_index_v3_1.json','two_layer_gate_v3_1.json','regression_result.json','regression_old_result.json','regression_old_recheck_result.json','regression_new_result.json','pytest_results_old.xml','pytest_results_old_recheck.xml','pytest_results_new.xml','http_check_final/result.json','live_dashboard_validation.json',
        'paired_denominator_validation.json','diagnostic_tables.md')]
    for actor in DEV_ACTORS:
        paths.extend(p for p in (OUT/actor.replace('/','__')).rglob('*') if p.is_file())
    paths.extend([OUT/'audit_policy_correction.json',OUT/'discarded_attempt_01_unsegmented_diagnostic/ABORTED.json',OUT/'discarded_attempt_01_unsegmented_diagnostic/preregistered_config_original_bytes.json'])
    refs=[asset(p) for p in sorted(set(paths))];index=write_new(OUT/'artifact_index_v3_1.json',dict(artifacts=refs,geometry_version='v3',heavy_assets_external_only=True))
    summary=read(asset(OUT/'paired_summary.json'));summary.update(artifact_index=index,preservation=asset(OUT/'final_preservation.json'),regression=asset(OUT/'regression_result.json'),http=asset(OUT/'http_check_final/result.json'),live=asset(OUT/'live_dashboard_validation.json'))
    summary['discarded_attempt_correction']=asset(OUT/'audit_policy_correction.json')
    path=Path(str(NOTE)+'.summary.json');payload=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(payload.encode())>=500000:raise ValueError('Compact Git summary exceeds 500 KB')
    with path.open('x') as handle:handle.write(payload)
    print('Compact summary bytes',path.stat().st_size,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['summarize','preserve','index']);a=ap.parse_args();os.chdir(OUT)
    install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v3.json')),OUT/'reporting_denied.jsonl')
    {'summarize':summarize,'preserve':preserve,'index':final_index}[a.phase]()


if __name__=='__main__':main()
