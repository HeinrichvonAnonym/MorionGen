"""Frozen five-way accounting and preregistered production recommendation.

No fitting, calibration, retuning or production-family promotion occurs here.
All detailed tables stay on the registered external volume.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_temporal_and_subtalar_final')
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274');ROLES=('calibration','validation')
METHODS=('c9_locked','c9_unlocked','g1_locked_causal','g2_unlocked_causal','g3_unlocked_causal_neutral')
GEOMETRY=('pelvis_root_position_mm','left_ankle_position_mm','right_ankle_position_mm')
G1,G3=METHODS[2],METHODS[4]


def compact(s):
    return {k:s[k] for k in ('frames','fit_unresolved_frames','convergence_fraction','target_not_met_frames','target_met_fraction','boundary_frames','geometry')}


def coordinate_diagnostics(q,time,names):
    """Declared rotational coordinates, including dependent ones; no unwrap."""
    cols=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]
    dt=np.diff(time);step=abs(np.degrees(np.diff(q[:,cols],axis=0)))
    if np.any(dt<=0):raise ValueError('Nonmonotonic audit clock')
    return dict(adjacent_pairs=len(dt),any_rotation_over_5deg_pairs=int(np.any(step>5,axis=1).sum()),
                per_coordinate={names[col]:dict(over_5deg_pairs=int((step[:,j]>5).sum()),
                    velocity_abs_max_deg_s=float(np.max(step[:,j]/dt))) for j,col in enumerate(cols)})


def ledger_audit(rows):
    records=[]
    for row in rows:
        verify_asset(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:
            entry=dict(motion_id=row['motion_id'],role=row['role'],frames=len(z['time']),
                       coordinates=coordinate_diagnostics(z['q'],z['time'],z['coordinate_names'].tolist()))
            if 'data_projected_gradient' in z:
                entry['objectives']=dict(total_stationary_frames=int((z['projected_gradient']<=1e-6).sum()),
                    data_only_stationary_frames=int((z['data_projected_gradient']<=1e-6).sum()),
                    data_only_pg_p95=float(np.percentile(z['data_projected_gradient'],95)),
                    mean_data=float(z['data_objective'].mean()),mean_temporal=float(z['temporal_objective'].mean()),mean_neutral=float(z['neutral_objective'].mean()))
            records.append(entry)
    return records


def movement(rows):
    result={}
    for side in ('l','r'):
        vals=[r['movement'][side] for r in rows]
        countkeys=('adjacent_pairs','subtalar_over_5deg_pairs','foot_world_over_5deg_pairs','source_world_over_5deg_pairs','source_observed_pairs','fixed_c9_unlocked_jump_pairs')
        result[side]={k:sum(v[k] for v in vals) for k in countkeys}
        result[side].update({k:max(v[k] for v in vals) for k in ('subtalar_velocity_abs_max_deg_s','foot_world_velocity_abs_max_deg_s')})
        fixed=[v['fixed_pair_target_foot_step_deg']['p95'] for v in vals if v['fixed_c9_unlocked_jump_pairs']]
        result[side]['worst_motion_fixed_pair_foot_step_p95_deg']=max(fixed) if fixed else None
    return result


def diagnostic_scope(rows):
    occupancy={}
    for side in ('l','r'):
        vals=[r['warning_grid_occupancy'][side] for r in rows]
        sums={k:sum(v[k] for v in vals) for k in ('frames','nearest_cell_warning_frames','local_support_frames','unsupported_frames','local_warning_frames')}
        sums.update(nearest_cell_warning_fraction=sums['nearest_cell_warning_frames']/sums['frames'],
                    local_warning_fraction_supported=sums['local_warning_frames']/sums['local_support_frames'] if sums['local_support_frames'] else None)
        occupancy[side]=sums
    return dict(frames=sum(r['frames'] for r in rows),samples=sum(r['sample_count'] for r in rows),
                ID_linear_peak_N=max(r['ID_linear_peak_N'] for r in rows),ID_rotation_peak_Nm=max(r['ID_rotation_peak_Nm'] for r in rows),
                native_path_warning_samples=sum(r['native_path_warning_samples'] for r in rows),
                native_path_max_derivative_error_m=max(r['native_path_max_derivative_error_m'] for r in rows),
                movement=movement(rows),warning_grid=occupancy,
                warm_frames=sum(r['history']['warm_frames'] for r in rows if r['history']),
                previous_not_converged=sum(r['history']['previous_not_converged'] for r in rows if r['history']),
                clock_gap_fallback=sum(r['history']['clock_gap_fallback'] for r in rows if r['history']),
                lag_by_motion={r['motion_id']:{k:{name:v.get(name) for name in ('frames','best_lag_ms','evidenced_lag_ms','relative_improvement_vs_zero','source_motion_variation_rms')}
                                             for k,v in r['lag'].items()} for r in rows})


def extra_lag(candidate,reference):
    """Same motion/channel comparisons, no averaging over task or actor."""
    rows=[]
    for motion,channels in candidate['diagnostics']['all']['lag_by_motion'].items():
        for channel,value in channels.items():
            other=reference['diagnostics']['all']['lag_by_motion'][motion][channel]
            if value['frames']!=other['frames']:raise ValueError('Lag denominator mismatch')
            a,b=value['evidenced_lag_ms'],other['evidenced_lag_ms']
            rows.append(dict(motion=motion,channel=channel,frames=value['frames'],candidate_ms=a,reference_ms=b,
                             additional_ms=None if a is None or b is None else max(0,a-b),
                             scan_edge=value['best_lag_ms'] in (-50,50)))
    return rows


def decide(actors,config,integrity):
    rules=config['production_decision'];required=rules['g3_required'];gates=[]
    def check(dest,name,actual,limit,mode='max'):
        passed=actual is not None and (actual<=limit if mode=='max' else actual>=limit)
        dest.append(dict(name=name,actual=actual,limit=limit,comparison=mode,passed=bool(passed)))
    check(gates,'identity_domain_causality',int(integrity),1,'min')
    assert required['validation_root_and_each_ankle_p95_vs_g1']=='At most 1.10 * G1 + 1 mm, per actor/channel; fixed denominator.'
    for actor,methods in actors.items():
        first,third=methods[G1],methods[G3]
        for key in GEOMETRY:
            a=third['scopes']['validation']['all'];b=first['scopes']['validation']['all']
            if a['frames']!=b['frames']:raise ValueError('Accuracy denominator mismatch')
            check(gates,actor+'/'+key,a['geometry'][key]['p95'],1.10*b['geometry'][key]['p95']+1)
        for role in ROLES:
            for side in ('l','r'):
                sub=third['scopes'][role]['subtalar'][side]
                check(gates,actor+'/'+role+'/'+side+'/boundary',sub['lower_fraction']+sub['upper_fraction'],required['subtalar_each_side_each_role_boundary_max_fraction'])
        for side in ('l','r'):
            check(gates,actor+'/'+side+'/subtalar_jumps',third['diagnostics']['all']['movement'][side]['subtalar_over_5deg_pairs'],required['subtalar_adjacent_over_5deg_pairs_max'])
        for key in ('ID_linear_peak_N','ID_rotation_peak_Nm'):
            check(gates,actor+'/'+key,third['diagnostics']['all'][key],required['raw_ID_each_actor_peak_vs_g1_max_ratio']*first['diagnostics']['all'][key])
        for row in extra_lag(third,first):check(gates,actor+'/'+row['motion']+'/'+row['channel']+'/lag',row['additional_ms'],required['additional_lag_ms_max'])
    for side in ('l','r'):
        first=actors['andy/2274'][G1]['scopes']['validation']['standing_shank'][side];third=actors['andy/2274'][G3]['scopes']['validation']['standing_shank'][side]
        if first['frames']!=third['frames']:raise ValueError('Standing denominator mismatch')
        check(gates,'andy/standing/'+side,third['p50_mm'],required['andy_standing_each_side_p50_vs_g1_max_ratio']*first['p50_mm'])
    for i,label in enumerate(('LFoot','RFoot')):
        check(gates,'bvh/'+label+'/sole_height',actors['bvh/AirplaneRiveting/S01'][G3]['scopes']['validation']['all']['geometry'][label+'_sole_proxy_height_mm']['rms'],required['bvh_validation_sole_height_rms_max_mm'][i])
    chosen=G3 if all(g['passed'] for g in gates) else rules['default'];release=[];rr=rules['release_checks']
    check(release,'identity_domain_causality',int(integrity),1,'min')
    for actor,methods in actors.items():
        selected=methods[chosen];baseline=methods['c9_locked' if chosen==G1 else 'c9_unlocked']
        for key in ('ID_linear_peak_N','ID_rotation_peak_Nm'):
            ratio=baseline['diagnostics']['all'][key]/selected['diagnostics']['all'][key]
            check(release,actor+'/'+key+'/reduction_factor',ratio,rr['peak_raw_ID_reduction_vs_matching_c9_min_factor'],'min')
        check(release,actor+'/validation_convergence',selected['scopes']['validation']['all']['convergence_fraction'],rr['validation_convergence_fraction_min'],'min')
        for side in ('l','r'):
            val=selected['diagnostics']['all']['movement'][side]['worst_motion_fixed_pair_foot_step_p95_deg']
            if val is not None:check(release,actor+'/'+side+'/fixed_bad_pair_P95',val,rr['fixed_bad_pair_target_foot_step_p95_max_deg'])
        for row in extra_lag(selected,baseline):check(release,actor+'/'+row['motion']+'/'+row['channel']+'/lag',row['additional_ms'],rr['additional_lag_ms_max'])
    return dict(recommended_production_default=chosen,g3_eligible=all(g['passed'] for g in gates),g3_gates=gates,
                S6_ready=all(g['passed'] for g in release),release_gates=release,production_family_promoted=False)


def table(lines,header,rows):
    lines.extend(['','|'+'|'.join(header)+'|','|'+'|'.join(['---']*len(header))+'|'])
    lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)


def cell(v):return 'N/A' if v is None else f'{v:.3f}'


def highlighted_pairs(actor,rows):
    motion,side=('AirplaneRiveting/S01/PLNS01P01R03.bvh','r') if actor.startswith('bvh/') else ('S1T2','l')
    return [r for r in rows if r['motion_id']==motion and r['side']==side]


def aggregate():
    reg=read(asset(OUT/'registration.json'));config=read(reg['temporal_protocol']);actors={};audits=[];details=['# 五组同分母明细','',
        'all 为完整原分母；own In-Domain 与 below-knee-upper 是各解自己的子集，不能直接作为配对收益。fixed_c9_locked_* 严格使用原锁定对照掩码。',
        '骨盆是根点，公共踝点不同于解锁后的 talus；足底是冻结参考点代理，不是真实接触。所有缺失值保持 N/A。']
    for actor in ACTORS:
        parent=OUT/actor.replace('/','__');diagref=asset(parent/'diagnostics/result.json');diag=read(diagref);methods={}
        for method in METHODS:
            rows=[read(r) for r in diag['records'][method]]
            if method.startswith('c9_'):
                scopes=diag['baseline_scopes'][method];result_ref=diagref
            else:
                result_ref=asset(parent/method/'audit/result.json');result=read(result_ref);scopes=result['scopes'];audits.extend(result['native_audits'])
                assert all(r['history']['one_initialization_per_frame'] and r['history']['no_future_predecessors'] for r in rows)
            for r in rows:assert r['all_native_outputs_finite']
            method_scopes={}
            for role in ROLES:
                s=scopes[role];method_scopes[role]=dict(all=compact(s['all']),cohorts={k:compact(v) for k,v in s['cohorts'].items()},
                    standing_shank={side:dict(frames=s['v1_near_standing'][side]['frames'],p50_mm=s['v1_near_standing'][side]['position_mm'][label+'Shank']['p50']) for side,label in [('l','L'),('r','R')]},
                    foot_rotation_rms_deg={label:s['all']['relative_rotation_deg'][label]['rms'] for label in ('LFoot','RFoot')},
                    subtalar={side:dict(distribution_deg=v['distribution_deg'],
                        lower_fraction=v['lower_boundary_fraction'] if 'lower_boundary_fraction' in v else v['lower_fraction'],
                        upper_fraction=v['upper_boundary_fraction'] if 'upper_boundary_fraction' in v else v['upper_fraction']) for side,v in s['subtalar'].items()})
            diagnostics={role:diagnostic_scope([r for r in rows if r['role']==role]) for role in ROLES};diagnostics['all']=diagnostic_scope(rows)
            methods[method]=dict(result=result_ref,diagnostic_records=diag['records'][method],scopes=method_scopes,diagnostics=diagnostics,
                ledger_audits=ledger_audit(rows),
                fixed_jump_pairs=[dict(motion_id=r['motion_id'],role=r['role'],side=side,**r['movement'][side]) for r in rows for side in ('l','r') if r['movement'][side]['fixed_c9_unlocked_jump_pairs']])
            details.extend(['',f'## {actor} / {method}'])
            table(details,['划分','队列','帧','未收敛','根 P95 mm','左踝 P95','右踝 P95','左足底水平/高度 RMS','右足底水平/高度 RMS'],[
                [role,kind,s['frames'],s['fit_unresolved_frames'],*[cell(s['geometry'][key]['p95']) for key in GEOMETRY],
                 *['/'.join(cell(s['geometry'][label+'_sole_proxy_'+direction+'_mm']['rms']) for direction in ('horizontal','height')) for label in ('LFoot','RFoot')]]
                for role in ROLES for kind,s in [('all',method_scopes[role]['all'])]+list(method_scopes[role]['cohorts'].items())])
            table(details,['划分','侧','subtalar P5/P50/P95/Max °','下/上边界 %','足旋转 RMS °','固定站立小腿 P50 mm'],[
                [role,side,'/'.join(cell(s['subtalar'][side]['distribution_deg'][k]) for k in ('p5','p50','p95','max')),
                 '/'.join(cell(100*s['subtalar'][side][k]) for k in ('lower_fraction','upper_fraction')),cell(s['foot_rotation_rms_deg'][label]),cell(s['standing_shank'][side]['p50_mm'])]
                for role,s in method_scopes.items() for side,label in [('l','LFoot'),('r','RFoot')]])
        actors[actor]=methods
    for a in audits:
        assert a['constraint_satisfaction_fraction']==1 and not any(a['locked_coordinate_movement_rad'].values()) and a['coupling_max_error_rad']==0
        assert max(a[k] for k in ('native_export_position_max_m','canonical_position_max_m'))<=1e-10
    assert sum(a['frames'] for a in audits)==3*(29429+200540)
    native=dict(frames=sum(a['frames'] for a in audits),records=len(audits),domain_fraction=1,locked_movement_rad=0,coupling_max_error_rad=0,
                native_export_max_m=max(a['native_export_position_max_m'] for a in audits),public_FK_max_m=max(a['canonical_position_max_m'] for a in audits))
    decision=decide(actors,config,True)
    tables=OUT/'diagnostic_tables.md';tables.write_text('\n'.join(details)+'\n')
    write_new(OUT/'accounting.json',dict(actors=actors,native=native,decision=decision,diagnostic_tables=asset(tables)))
    print(json.dumps(dict(native=native,decision={k:v for k,v in decision.items() if not k.endswith('gates')},
                          g3_failed=[g for g in decision['g3_gates'] if not g['passed']],release_failed=[g for g in decision['release_gates'] if not g['passed']]),ensure_ascii=False))


def finalize():
    reg=read(asset(OUT/'registration.json'));account=read(asset(OUT/'accounting.json'));inputs={}
    implementation_paths={p.name:p for p in (ROOT/'python/scripts/osim_pilot_temporal.py',ROOT/'utils/motiogen/evalkit/alignment/core/causal_projection.py',ROOT/'utils/motiogen/evalkit/alignment/projection_sources_temporal.py')}
    runs=[]
    for path in sorted(OUT.glob('*/g*/run_registration.json')):
        r=read(asset(path));assert r['protocol']==reg['temporal_protocol'] and r['candidates']==1 and r['maximum_iterations']==120
        for ref in r['implementation']:
            verify_asset(ref);assert ref['sha256']==asset(implementation_paths[Path(ref['path']).name])['sha256']
        for ref in read(r['freeze'])['immutable_assets']:verify_asset(ref)
        runs.append(asset(path))
    assert len(runs)==6
    for path in OUT.rglob('source_access.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line);assert row['actor_id'] in ACTORS
            for ref in row.get('assets',[]):inputs[ref['path']]=ref
    for ref in reg['protected_previous']:verify_asset(ref)
    for ref in inputs.values():verify_asset(ref)
    verify_asset(reg['temporal_protocol'])
    completions=[read(asset(p)) for p in OUT.glob('completed_*.json')]
    assert len(completions)==13 and all(not r['heldout_denied'] for r in completions)
    regression=read(asset(OUT/'regression_result.json'));assert regression['exit_code']==0
    xml=ET.parse(OUT/'pytest_results.xml').getroot();suites=list(xml.iter('testsuite'))
    assert all(int(s.get(k,0))==0 for s in suites for k in ('errors','failures','skipped'))
    passed=sum(int(s.get('tests',0)) for s in suites)
    preservation=write_new(OUT/'preservation.json',dict(protected_previous=len(reg['protected_previous']),previous_hashes_unchanged=True,
        input_assets_rehashed=len(inputs),heldout_actor_payload_opens=0,heldout_task_rows_opened=0,
        old3350_fully_rehashed=False,note='No sealed payload traversal; only registered authorized previous references rehashed.',
        other_development_actors_loaded=0,models_recalibrated=0,active_dashboard_changed=False,
        frozen_solver_implementations_verified=runs,
        source_access_logs=[asset(p) for p in sorted(OUT.rglob('source_access.jsonl'))],native=account['native']))
    # Pin complete audit evidence and explicitly retain pytest logs/XML; exclude
    # only disposable temporary/cache trees and the still-open finalize stdout.
    excluded=('pytest_system_tmp','pytest_final_tmp','pytest_final_cache','pytest_audit_tmp','pytest_initial_tmp','pytest_initial_cache','pytest_audit_cache','__pycache__')
    paths=[p for p in OUT.rglob('*') if p.is_file() and not set(p.relative_to(OUT).parts)&set(excluded) and p.name not in ('finalize.log','artifact_index.json')]
    index=write_new(OUT/'artifact_index.json',dict(artifacts=[asset(p) for p in sorted(paths)],pytest_evidence_included=True))
    # Full per-motion lag/ID detail is external. The repository gets only
    # bounded summaries and hash-bound indices, never raw array copies.
    actors={a:{m:{'result':v['result'],'scopes':{role:{k:val for k,val in s.items() if k!='cohorts'} for role,s in v['scopes'].items()},
                  'diagnostics':{role:{k:val for k,val in s.items() if k!='lag_by_motion'} for role,s in v['diagnostics'].items()},
                  'highlighted_fixed_jump_pairs':highlighted_pairs(a,v['fixed_jump_pairs'])} for m,v in methods.items()} for a,methods in account['actors'].items()}
    out=dict(schema='causal-temporal-subtalar-final-summary-v1',baseline=reg['baseline'],registration=asset(OUT/'registration.json'),protocol=reg['temporal_protocol'],
             actors=actors,decision=account['decision'],native=account['native'],accounting=asset(OUT/'accounting.json'),
             diagnostic_tables=account['diagnostic_tables'],tracking_tradeoff=asset(OUT/'tracking_tradeoff.json'),preservation=preservation,artifact_index=index,regression=asset(OUT/'regression_result.json'),pytest_passed=passed,
             A_qualified=False,inertia_verified=False,force_eligible=False,active_dashboard_changed=False,production_family_promoted=False)
    encoded=json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n';assert len(encoded.encode())<500_000
    path=ROOT/'develop_logs/notes/20261128_pilot_temporal_and_subtalar_final.summary.json';path.write_text(encoded)
    print(json.dumps(dict(summary=str(path),bytes=path.stat().st_size,pytest_passed=passed,preserved=len(reg['protected_previous']))))


def tracking():
    """Read-only follow-up: total-objective convergence is not pose fidelity."""
    reg=read(asset(OUT/'registration.json'));actors={}
    for row in reg['actors']:
        actor=row['actor_id'];result={}
        for method in METHODS:
            if method.startswith('c9_'):
                variant='subtalar_locked' if method=='c9_locked' else 'subtalar_unlocked_native_domain'
                run=read(row['c9_groups'][variant]['result'])
            else:run=read(asset(OUT/actor.replace('/','__')/method/'audit/result.json'))
            chunks={role:[] for role in ROLES}
            for ref in run['records']:
                rec=read(ref);verify_asset(rec['errors'])
                with np.load(rec['errors']['path'],allow_pickle=False) as z:
                    chunks[rec['role']].append({k:z[k] for k in ('position_error_mm','relative_rotation_error_deg','target_met')})
            result[method]={role:{k:np.concatenate([c[k] for c in values]) for k in values[0]} for role,values in chunks.items()}
        actors[actor]={}
        for method in METHODS:
            roles={}
            for role in ROLES:
                a=result[method][role];base=result['c9_locked' if method in ('c9_locked',G1) else 'c9_unlocked'][role]
                pe=np.sqrt(np.nanmean(a['position_error_mm']**2,axis=1));re=np.sqrt(np.nanmean(a['relative_rotation_error_deg']**2,axis=1))
                met=(pe<=20)&(re<=5);assert np.array_equal(met,a['target_met'])
                def distribution(x):return dict(n=int(np.isfinite(x).sum()),p50=float(np.nanmedian(x)),p95=float(np.nanpercentile(x,95)),rms=float(np.sqrt(np.nanmean(x*x))))
                roles[role]=dict(frames=len(pe),position_frame_RMS_mm=distribution(pe),observable_rotation_frame_RMS_deg=distribution(re),
                    joint_target_observable_frames=int((np.isfinite(pe)&np.isfinite(re)).sum()),unobservable_target_frames=int((~(np.isfinite(pe)&np.isfinite(re))).sum()),
                    position_target_failed=int((pe>20).sum()),rotation_target_failed=int((re>5).sum()),both_failed=int(((pe>20)&(re>5)).sum()),
                    target_met_frames=int(met.sum()),lost_vs_matching_c9=int((base['target_met']&~met).sum()),gained_vs_matching_c9=int((~base['target_met']&met).sum()),
                    matched_baseline='c9_locked' if method in ('c9_locked',G1) else 'c9_unlocked',
                    body_position_rms_mm=[float(np.sqrt(np.nanmean(a['position_error_mm'][:,i]**2))) if np.isfinite(a['position_error_mm'][:,i]).any() else None for i in range(15)],
                    body_rotation_rms_deg=[float(np.sqrt(np.nanmean(a['relative_rotation_error_deg'][:,i]**2))) if np.isfinite(a['relative_rotation_error_deg'][:,i]).any() else None for i in range(15)])
            actors[actor][method]=roles
    write_new(OUT/'tracking_tradeoff.json',dict(actors=actors,read_only_followup=True,preregistered_thresholds_changed=False,
        whole_body_lag_proved=False,body_order=['Pelvis','Thorax','Head','LUpperArm','RUpperArm','LForearm','RForearm','LHand','RHand','LThigh','RThigh','LShank','RShank','LFoot','RFoot']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['aggregate','tracking','finalize']);args=ap.parse_args();os.chdir(OUT)
    install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'reporting_denied.jsonl')
    if args.phase=='aggregate':aggregate()
    elif args.phase=='tracking':tracking()
    else:finalize()


if __name__=='__main__':main()
