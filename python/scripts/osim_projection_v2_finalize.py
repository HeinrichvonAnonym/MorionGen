"""Compact v2 handoff, explicit denominators, and read-only preservation audit."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.actor_projection_v2 import ProjectorV2
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_dev_actor_projection_pilot_v2')
BASELINE='ca1a18c5abad6cb02bec9d6c4f75cc25cb38d0a4'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')
ROLES=('calibration','validation')
KINDS=('all','In-Domain','domain_bound_limited')
STAGES=('v1_split_readout','v2_frames_24','v2_frames_120')


def compact(s):
    return {k:s[k] for k in ('frames','convergence_fraction','fit_unresolved_frames','target_not_met_frames',
        'boundary_frames','pooled_position_mm','pooled_relative_rotation_deg','geometry','geometric_channels')}


def cell(v):
    return 'N/A' if v is None else f'{v:.3f}'


def table(lines,headers,rows):
    lines.extend(['','|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|'])
    lines.extend('|'+'|'.join(map(str,r))+'|' for r in rows)


def main():
    os.chdir(OUT)
    reg=read(asset(OUT/'registration_v2.json'))
    contract=read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json'))
    denied=install_heldout_read_seal(contract,OUT/'denied_finalize.jsonl')
    for ref in reg['protected_v1_assets']:verify_asset(ref)
    chain=read(asset(OUT/'reviewed_source_chain_check.json'))
    assert chain['native_A_cache_records_verified']==24 and chain['changed_cache_records']==0
    verify_asset(chain['prior_committed_summary']);verify_asset(chain['preservation'])
    publication=read(asset(OUT/'publication_v2.json'))
    for ref in publication.values():verify_asset(ref)
    gate=read(asset(OUT/'two_layer_gate_v2.json'))
    assert (gate['target_ready'],gate['development_unready'],gate['heldout_sealed'])==(2,14,9)
    http=read(asset(OUT/'http_check_v2/result.json'))
    assert http['page_script_exit_code']==0 and len(http['fail_closed'])==8
    pytest_log=(OUT/'pytest_gates.log').read_text()
    assert '33 passed' in pytest_log and '114 passed' in (OUT/'pytest_final.log').read_text()
    lines=['# V2 完整分账表','',
        '全部原始帧保留。In-Domain 表示本次求解未触任何独立自由坐标边界，不是已证明源姿态域内。',
        'domain_bound_limited 是边界接触，不等于误差全由边界引起。固定 v1 分组另列，避免变动分母冒充改善。',
        '足底是同一冻结偏移在公共读出架中的参考点代理，不是测得接触点或实体足底；骨盆为根点，不是质心。']
    actors={};audit_rows=[]
    for actor in ACTORS:
        folder=OUT/actor.replace('/','__');aref=asset(folder/'audit_v2/result.json');a=read(aref)
        freeze=read(asset(folder/'selected_freeze_v2.json'));f=read(freeze)
        for ref in f['immutable_assets']:verify_asset(ref)
        p=ProjectorV2(freeze,reg);native=read(a['native_audit'])
        assert native['all_original_frames']==a['all_original_frames']
        assert max(native[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))<=1e-10
        assert all(r['constraint_satisfaction_fraction']==1 and not any(r['locked_coordinate_movement_rad'].values()) and r['coupling_max_error_rad']<=1e-12 for r in native['records'])
        sr=next(r for r in reg['actors'] if r['actor_id']==actor)
        for key in ('source_cache','v1_evaluation','v1_freeze','foot_proxy_definition'):verify_asset(sr[key])
        run=read(asset(folder/'solve_v2/run.json'))
        assert run['registration']==f['registration']==asset(OUT/'registration_v2.json')
        for ref in run['implementation']:verify_asset(ref)
        assert f['model']['sha256']==read(sr['v1_freeze'])['model']['sha256']
        expected={m['motion_id'] for m in sr['motions'] if m['role']=='calibration'}
        access=[json.loads(s) for s in (folder/'access.jsonl').read_text().splitlines()]
        assert all(r['actor_id']==actor and (r['phase']!='calibration' or (r['role']=='calibration' and r['motion'] in expected)) for r in access)
        refs={v['path']:v for r in access for v in r['assets']}
        for ref in refs.values():verify_asset(ref)
        audit_rows.append(dict(actor_id=actor,access_events=len(access),unique_input_assets_rehashed=len(refs),
            calibration_motions=sorted(expected),validation_calibration_events=0,model_bytes_identical_to_v1=True,
            native_position_max_m=native['native_export_position_max_m'],canonical_position_max_m=native['canonical_position_max_m'],
            constraint_satisfaction_fraction=1.,locked_movement=0.,native_audit=a['native_audit']))
        actors[actor]=dict(frames=a['all_original_frames'],full_audit=aref,native_audit=a['native_audit'],
            all_frame_ablations={s:{r:compact(a['ablations'][s][r]['all']) for r in ROLES} for s in STAGES},
            final_domain_rows={r:{k:compact(a['ablations']['v2_frames_120'][r][k]) for k in KINDS} for r in ROLES},
            standing_shank_p50={s:{r:{side:dict(frames=a['ablations'][s][r]['v1_near_standing_fixed_cohort'][side]['frames'],
                p50_mm=a['ablations'][s][r]['v1_near_standing_fixed_cohort'][side]['position_mm'][label+'Shank']['p50'])
                for side,label in [('l','L'),('r','R')]} for r in ROLES} for s in STAGES},
            boundary_coordinate_order=p.fk.free,
            final_boundary_counts={r:dict(zip(p.fk.free,a['ablations']['v2_frames_120'][r]['all']['coordinate_boundary_counts'])) for r in ROLES})
        lines.extend(['',f'## {actor}'])
        for stage in STAGES:
            lines.extend(['',f'### {stage}：主表'])
            rows=[];sole=[]
            for role in ROLES:
                for kind in KINDS:
                    s=a['ablations'][stage][role][kind];g=s['geometry']
                    rows.append([role,kind,s['frames'],s['fit_unresolved_frames'],
                        *[cell(g[k]['rms'])+'/'+cell(g[k]['p95'])+'/'+cell(g[k]['max']) for k in
                          ('pelvis_root_position_mm','left_ankle_position_mm','right_ankle_position_mm')]])
                    sole.append([role,kind,s['frames'],*[cell(g[b+'_sole_proxy_'+k+'_mm']['rms'])+'/'+cell(g[b+'_sole_proxy_'+k+'_mm']['p95'])
                        for b in ('LFoot','RFoot') for k in ('horizontal','height')]])
            table(lines,['划分','域分组','帧数','未收敛','根 RMS/P95/Max mm','左踝 RMS/P95/Max mm','右踝 RMS/P95/Max mm'],rows)
            table(lines,['划分','域分组','帧数','左代理水平 RMS/P95','左代理高 RMS/P95','右代理水平 RMS/P95','右代理高 RMS/P95'],sole)
        lines.extend(['','### 固定 v1 域分组：跨阶段同分母对照'])
        table(lines,['阶段','划分','v1 分组','帧数','左踝 RMS mm','右踝 RMS mm'],[
            [s,r,k,a['ablations'][s][r]['paired_v1_cohorts'][k]['frames'],
             cell(a['ablations'][s][r]['paired_v1_cohorts'][k]['geometry']['left_ankle_position_mm']['rms']),
             cell(a['ablations'][s][r]['paired_v1_cohorts'][k]['geometry']['right_ankle_position_mm']['rms'])]
            for s in STAGES for r in ROLES for k in KINDS[1:]])
        lines.extend(['','完整逐段位置/相对旋转、原带符号与新增几何角的 n/RMS/P50/P95/P99/Max，以及逐坐标触边计数见 '+str(aref['path'])+'。',
            '触边计数列顺序（独立自由坐标）：`'+', '.join(p.fk.free)+'`。'])
    axis=read(asset(OUT/'foot_axis_check_v2/result.json'))
    lines.extend(['','## 单轴踝相容性（只读静态圆轨迹，不是拟合误差下界）'])
    table(lines,['演员','版本','划分','侧','v1近站立方向差 P50°','条件端点弦长 P50 mm'],[
        [actor,version,role,side,cell(d['scopes'][role][version][side]['v1_standing']['latitude_gap_deg']['p50']),
         cell(d['scopes'][role][version][side]['v1_standing']['conditional_endpoint_chord_mm']['p50'])]
        for actor,d in axis['actors'].items() for version in ('v1','v2') for role in ROLES for side in ('l','r')])
    gold=read(asset(OUT/'gold_domain_screen_v2/result.json'))
    lines.extend(['','## 金标侧逐动作几何阈值筛查'])
    table(lines,['演员','动作','划分','全部帧','膝>140°帧','膝比例','髋屈代理超[-30,120]帧','髋代理比例'],[
        [actor,r['motion_id'],r['role'],r['frames'],r['unions']['knee_either']['outside_frames'],
         cell(r['unions']['knee_either']['fraction_all_frames']*100)+'%',r['unions']['hip_flexion_proxy_either']['outside_frames'],
         cell(r['unions']['hip_flexion_proxy_either']['fraction_all_frames']*100)+'%'] for actor,d in gold['actors'].items() for r in d['records']])
    task=read(asset(OUT/'task_domain_screen_v2.json'))
    lines.extend(['','## 任务侧：六个方法均无明确 development 样例，无法统计'])
    table(lines,['方法','任务族','帧分母','clip 分母','超域比例'],[[r['method'],'无法读取/未登记','N/A','N/A','N/A'] for r in task['rows']])
    tables=OUT/'diagnostic_tables_v2.md';tables.write_text('\n'.join(lines)+'\n')
    preservation=write_new(OUT/'preservation_v2.json',dict(protected_v1_assets=reg['protected_v1_assets'],all_unchanged=True,
        reviewed_source_chain=asset(OUT/'reviewed_source_chain_check.json'),actors=audit_rows,denied_heldout=denied,
        heldout_actor_payloads_opened=0,other_development_payloads_opened=0,unpartitioned_task_payloads_opened=0,
        original_3350_assets_rehashed=False,original_3350_note='No full original-inventory traversal; held-out zero-read rule remains in force.',
        global_A_qualified=False,dynamics_qualified=False))
    # Do not pin our redirected stdout before the final print completes.
    index_paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('finalize.log','artifact_index_v2.json')
        and not any(part.startswith(('pytest_','http_check_','__pycache__')) for part in p.relative_to(OUT).parts)]
    index=write_new(OUT/'artifact_index_v2.json',dict(artifacts=[asset(p) for p in sorted(index_paths)],
        disposable_test_and_http_files_excluded=True,active_stdout_excluded=True,http_result=asset(OUT/'http_check_v2/result.json')))
    summary=dict(schema='development-projection-v2-summary',baseline=BASELINE,actors=actors,
        gold_scopes={k:v['scopes'] for k,v in gold['actors'].items()},task_screen=asset(OUT/'task_domain_screen_v2.json'),
        foot_axis_check=asset(OUT/'foot_axis_check_v2/result.json'),
        gates=asset(OUT/'two_layer_gate_v2.json'),publication=asset(OUT/'publication_v2.json'),preservation=preservation,
        diagnostic_tables=asset(tables),artifact_index=index,pytest_passed=147,http=asset(OUT/'http_check_v2/result.json'),
        no_expansion_performed=True,A_qualified=False,k2_0_allowed=False)
    path=ROOT/'develop_logs/notes/20261128_dev_actor_projection_pilot_v2.summary.json'
    encoded=json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    assert len(encoded.encode())<500_000
    path.write_text(encoded)
    print(json.dumps(dict(summary=str(path),bytes=path.stat().st_size,preservation=preservation)))


if __name__=='__main__':main()
