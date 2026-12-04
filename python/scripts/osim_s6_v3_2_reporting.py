"""Read-only three-version summaries, reuse preservation and lightweight index."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core.continuity_projection_v3_2 import validate_protocol,validate_reuse
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_2_root_break_refresh')
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def dist(d):return {k:d[k] for k in ('n','rms','p50','p95')}


def compact(s,full=False):
    worst=max(s['position_mm'],key=lambda k:s['position_mm'][k]['p95'] or -1)
    d={k:s[k] for k in ('frames','converged_frames','fit_unresolved_frames','no_observation_frames','convergence_fraction')}
    d.update(pooled_position_mm=dist(s['pooled_position_mm']),pooled_relative_rotation_deg=dist(s['pooled_relative_rotation_deg']),
        worst_segment=dict(body=worst,**dist(s['position_mm'][worst])),geometry={k:dist(v) for k,v in s['geometry'].items()})
    if full:d.update(position_mm={k:dist(v) for k,v in s['position_mm'].items()},relative_rotation_deg={k:dist(v) for k,v in s['relative_rotation_deg'].items()})
    return d


def geometry(s):
    keys=('pelvis_root_position_mm','left_ankle_position_mm','right_ankle_position_mm','LFoot_sole_proxy_height_mm','RFoot_sole_proxy_height_mm','LFoot_sole_proxy_horizontal_mm','RFoot_sole_proxy_horizontal_mm')
    return dict(frames=s['frames'],no_observation_frames=s['no_observation_frames'],unresolved=s['fit_unresolved_frames'],
        geometry={k:{m:s['geometry'][k][m] for m in ('rms','p95')} for k in keys})


def dynamics(rows):
    return dict(motions=len(rows),alarm_motions=sum(bool(r['linear_spike_alarm']) for r in rows),unassessable_motions=sum(r['linear_spike_alarm'] is None for r in rows),
        samples=sum(r['samples'] for r in rows),undefined_frames=sum(r['undefined_frames'] for r in rows) if all('undefined_frames' in r for r in rows) else None,
        linear_peak_N=max((r['linear_peak_N'] for r in rows if r['linear_peak_N'] is not None),default=None))


def summarize():
    reg=read(asset(OUT/'registration.json'));cfg=validate_protocol(reg['protocol']);plan=read(asset(OUT/'execution_plan.json'))
    actors={};alarms=[];unresolved=[];sample_rows=[];gaps=[];native=0.;denominator_checks=0;tables=[]
    prior_root=Path(cfg['v3_1_registration']['path']).parent;native_rows=[]
    tables=['|演员／集合|帧数|v3 P50 / RMS / P95 mm|v3.1 P50 / RMS / P95 mm|v3.2 P50 / RMS / P95 mm|v3.2 最差体段 P95 mm|未收敛 v3 / v3.1 / v3.2|','|---|---:|---:|---:|---:|---|---:|']
    for actor in DEV_ACTORS:
        parent=OUT/actor.replace('/','__');newref=read(asset(parent/'selected_audit.json'));new=read(newref);old=read(new['old_v3_audit'])
        previous=read(asset(prior_root/actor.replace('/','__')/'audit/result.json'));events=read(plan['event_checks'][actor])
        r=dict(frames=new['frames'],mode='reused_v3_1' if actor in plan['reused_actors'] else 'rerun',audit=newref,event_check=plan['event_checks'][actor],
            source_breaks=dict(v3=None,v3_1=events['previous_source_breaks'],v3_2=events['source_breaks']),scopes={},domain={},fixed_v3_standing={},jumps={})
        for role in ('calibration','validation'):
            rows=[x['scopes'][role]['all'] for x in (old,previous,new)];assert len({x['frames'] for x in rows})==1
            for group in ('position_mm','relative_rotation_deg','geometry'):
                for key in rows[0][group]:assert len({x[group][key]['n'] for x in rows})==1;denominator_checks+=1
            r['scopes'][role]={v:compact(x,full=v=='v3_2') for v,x in zip(('v3','v3_1','v3_2'),rows)}
            r['domain'][role]={k:geometry(x) for k,x in new['scopes'][role]['domain'].items()}
            r['fixed_v3_standing'][role]={k:geometry(x) for k,x in new['scopes'][role]['fixed_v3_standing'].items()}
            triple=lambda x:' / '.join(f"{x['pooled_position_mm'][k]:.2f}" for k in ('p50','rms','p95'))
            worst=r['scopes'][role]['v3_2']['worst_segment'];fails=' / '.join(str(x['fit_unresolved_frames']) for x in rows)
            tables.append(f"|{actor} / {'校准' if role=='calibration' else '验证'}|{rows[0]['frames']}|"+'|'.join(triple(x) for x in rows)+f"|{worst['body']} {worst['p95']:.2f}|{fails}|")
        r['dynamics']=dict(v3=dynamics(old['dynamics']),v3_1=dynamics(previous['dynamics']),v3_2=dynamics(new['dynamics']))
        failed=read(new['unresolved_ledger']);unresolved.extend(dict(actor_id=actor,**x) for x in failed['frames'])
        for i,d in enumerate(new['dynamics']):
            assert not d['new_unsegmented_derivatives_computed']
            if d['linear_spike_alarm']:alarms.append(dict(actor_id=actor,**d))
            before=previous['dynamics'][i];assert before['motion_id']==d['motion_id']
            for ref in (before['arrays'],d['arrays']):verify_asset(ref)
            with np.load(before['arrays']['path'],allow_pickle=False) as a,np.load(d['arrays']['path'],allow_pickle=False) as b:
                common,ia,ib=np.intersect1d(a['indices'],b['indices'],return_indices=True);names=b['coordinate_names'].tolist();cols=[names.index(n) for n in ('pelvis_tx','pelvis_ty','pelvis_tz')]
                peak=lambda z,ids:float(abs(z['raw_ID'][ids][:,cols]).max()) if len(ids) else None
                sample_rows.append(dict(actor_id=actor,motion_id=d['motion_id'],v3_1_samples=len(a['indices']),v3_2_samples=len(b['indices']),shared_samples=len(common),v3_1_shared_peak_N=peak(a,ia),v3_2_shared_peak_N=peak(b,ib)))
        for ref in new['records']:
            rec=read(ref);j=r['jumps'].setdefault(rec['role'],dict(pairs=0,over_5deg=0,maximum_deg=0.,all_pairs=0,all_over_5deg=0,all_maximum_deg=0.))
            for prefix,key in (('','source_continuous_pairs'),('all_','all_original_pairs')):
                q=rec['jumps'][key];j[prefix+'pairs']+=q['adjacent_pairs'];j[prefix+'over_5deg']+=q['any_coordinate_over_5deg_pairs'];j[prefix+'maximum_deg']=max(j[prefix+'maximum_deg'],q['maximum_coordinate_jump_deg'] or 0)
            if actor=='andy/5319' and rec['motion_id']=='S2T1':
                with np.load(rec['states']['path'],allow_pickle=False) as z:
                    missing=~z['observed'];starts=np.flatnonzero(missing&~np.r_[False,missing[:-1]]);ends=np.flatnonzero(missing&~np.r_[missing[1:],False])+1
                    for lo,hi in zip(starts,ends):
                        gaps.append(dict(actor_id=actor,motion_id='S2T1',start_frame=int(lo),end_frame_exclusive=int(hi),frames=int(hi-lo),
                            all_status_minus_one=bool(np.all(z['solver_status'][lo:hi]==-1)),initializations=int(z['initializations'][lo:hi].sum()),
                            held_q_exact=bool(lo and np.all(z['q'][lo:hi]==z['q'][lo-1])),entry_break=bool(z['source_break'][lo]),
                            reentry_break=bool(z['source_break'][hi]) if hi<len(missing) else None,reentry_warm=bool(z['warm_start'][hi]) if hi<len(missing) else None))
                r['S2T1_dynamics']=rec['dynamics']
        for n in new['native_audits']:
            native=max(native,n['native_export_position_max_m'],n['canonical_position_max_m'])
            assert n['constraint_satisfaction_fraction']==1 and not any(n['locked_coordinate_movement_rad'].values()) and n['coupling_max_error_rad']<=1e-12
        actors[actor]=r
    totals={v:dict(alarm_motions=sum(r['dynamics'][v]['alarm_motions'] for r in actors.values()),samples=sum(r['dynamics'][v]['samples'] for r in actors.values()),
        undefined_frames=sum(r['dynamics'][v]['undefined_frames'] for r in actors.values()) if v!='v3' else None,fit_unresolved_frames=sum(x[v]['fit_unresolved_frames'] for r in actors.values() for x in r['scopes'].values())) for v in ('v3','v3_1','v3_2')}
    assert sum(r['frames'] for r in actors.values())==1720965 and sum(r['dynamics']['v3_2']['motions'] for r in actors.values())==929
    assert len(unresolved)==totals['v3_2']['fit_unresolved_frames']
    alarmref=write_new(OUT/'remaining_force_alarms.json',dict(motions=len(alarms),alarms=alarms,threshold_N=10000,sampled_only=True))
    uref=write_new(OUT/'unresolved_ledger.json',dict(frames=len(unresolved),all_frames=unresolved))
    gapref=write_new(OUT/'andy_5319_S2T1_gaps.json',dict(gaps=gaps,source_observation_unchanged=True,no_new_unsegmented_differences=True))
    overlap=write_new(OUT/'sampling_comparison.json',dict(rows=sample_rows,rule='Intersection of already computed v3.1/v3.2 segment-only ID samples; no new forces or derivatives.'))
    # Avoid repeating the long S2T1 alarm windows inside the Git summary.
    for r in actors.values():
        if 'S2T1_dynamics' in r:r['S2T1_dynamics']={k:v for k,v in r['S2T1_dynamics'].items() if k!='alarm_samples'}
    s=dict(schema='s6-v3.2-three-version-summary',registration=asset(OUT/'registration.json'),execution_plan=asset(OUT/'execution_plan.json'),actors=actors,totals=totals,
        total_frames=1720965,total_motions=929,reused_actor_count=len(plan['reused_actors']),reused_motions=855,reused_frames=698564,rerun_actor_count=len(plan['rerun_actors']),rerun_motions=74,rerun_frames=1022401,
        bvh_source_breaks=791,andy_v3_1_source_breaks=sum(r['source_breaks']['v3_1'] for a,r in actors.items() if a.startswith('andy/')),andy_v3_2_source_breaks=sum(r['source_breaks']['v3_2'] for a,r in actors.items() if a.startswith('andy/')),
        native_position_max_m=native,all_domain_satisfied=True,locked_coordinate_movement=0,geometry_recalibrations=0,heldout_payload_reads=0,future_reads=0,
        valid_count_triplets_checked=denominator_checks,remaining_force_alarms=alarmref,unresolved_ledger=uref,andy_5319_gap_audit=gapref,sampling_comparison=overlap,
        new_unsegmented_derivatives_computed=False,A_qualified=False,inertia_verified=False,force_eligible=False,baseline_degradation_fits=0)
    write_new(OUT/'paired_summary.json',s);(OUT/'paired_tables.md').write_text('\n'.join(tables)+'\n')
    print(json.dumps({k:v for k,v in s.items() if k!='actors'},indent=2),flush=True)


def preserve():
    reg=read(asset(OUT/'registration.json'));cfg=validate_protocol(reg['protocol']);refs={};counts={}
    for key in ('v3_artifact_index','v3_1_artifact_index'):
        rows=read(reg[key])['artifacts'];counts[key]=len(rows);refs.update({r['path']:r for r in rows})
    live={str(ROOT/p) for p in ('config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py','utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs')}
    refs.update({r['path']:r for r in reg['protected_previous'] if r['path'] not in live})
    for key in ('v3_1_protocol','v3_1_contract','v3_1_summary','v3_contract','v3_summary'):refs[cfg[key]['path']]=cfg[key]
    for r in refs.values():verify_asset(r)
    plan=read(asset(OUT/'execution_plan.json'));events=[]
    for a in reg['actors']:
        actor=a['actor_id'];parent=OUT/actor.replace('/','__');allowed={m['motion_id'] for m in a['motions']}
        for path in parent.glob('*_access.jsonl'):
            for line in path.read_text().splitlines():
                e=json.loads(line);assert e['actor_id']==actor and e['motion_id'] in allowed and e['phase']=='evaluation';verify_asset(e['cache']);events.append((actor,e['motion_id']))
        if actor in plan['reused_actors']:validate_reuse(asset(parent/'reuse_receipt.json'));assert not (parent/'solve').exists() and not (parent/'audit').exists()
    phases=[read(asset(p)) for p in OUT.glob('completed_*.json')];assert len(phases)==2+2*len(plan['rerun_actors']) and all(not p['heldout_denied'] for p in phases)
    for p in OUT.glob('*denied.jsonl'):assert not p.read_text().strip()
    assert read(asset(OUT/'preregistration_receipt.json'))['protocol']==reg['protocol']==asset(CFG/'s6_projection_v3_2.json')
    write_new(OUT/'final_preservation.json',dict(counts=counts,total_distinct_previous_assets_verified=len(refs),all_hashes_unchanged=True,checked_assets=list(refs.values()),
        access_events=len(events),distinct_actor_motion_pairs=len(set(events)),geometry_recalibrations=0,bvh_production_projection_calls=0,bvh_new_full_native_readback_calls=0,bvh_new_ID_calls=0,
        completed_phases=len(phases),heldout_payload_reads=0,all_original_frames_retained=True,protocol_changed_after_preregistration=False))
    print('Preservation passed',len(refs),flush=True)


def index():
    for name in ('regression_result.json','http_check_final/result.json','live_dashboard_validation.json'):
        r=read(asset(OUT/name));assert r.get('exit_code',r.get('page_script_exit_code'))==0
    assert read(asset(OUT/'final_preservation.json'))['all_hashes_unchanged']
    assert read(asset(OUT/'post_test_preservation.json'))['all_hashes_unchanged']
    selected=['registration.json','environment.json','preregistration_receipt.json','preservation_before.json','execution_plan.json','final_preservation.json','paired_summary.json','paired_tables.md','remaining_force_alarms.json','unresolved_ledger.json','andy_5319_S2T1_gaps.json','sampling_comparison.json','publication_v3_2.json','handoff_index_v3_2.json','two_layer_gate_v3_2.json','regression_result.json','http_check_final/result.json','live_dashboard_validation.json']
    selected += ['post_test_preservation.json','diagnostic_tables.md','final_domain_and_foot_tables.md','build_report.py']
    paths=[OUT/x for x in selected]+list(OUT.glob('pytest_results_*.xml'))
    for actor in DEV_ACTORS:paths.extend(p for p in (OUT/actor.replace('/','__')).rglob('*') if p.is_file())
    ref=write_new(OUT/'artifact_index_v3_2.json',dict(artifacts=[asset(p) for p in sorted(set(paths))],geometry_version='v3',heavy_assets_external_only=True))
    s=read(asset(OUT/'paired_summary.json'));s.update(artifact_index=ref,preservation=asset(OUT/'final_preservation.json'),post_test_preservation=asset(OUT/'post_test_preservation.json'),regression=asset(OUT/'regression_result.json'),http=asset(OUT/'http_check_final/result.json'),live=asset(OUT/'live_dashboard_validation.json'))
    payload=json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n';assert len(payload.encode())<500000
    path=ROOT/'develop_logs/notes/20261128_s6_v3_2_root_break_refresh.summary.json'
    with path.open('x') as handle:handle.write(payload)
    print('Compact summary bytes',len(payload.encode()),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['summarize','preserve','index']);args=ap.parse_args();os.chdir(OUT)
    install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v3_1.json')),OUT/'reporting_denied.jsonl')
    {'summarize':summarize,'preserve':preserve,'index':index}[args.phase]()


if __name__=='__main__':main()
