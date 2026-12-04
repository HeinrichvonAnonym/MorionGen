"""Gate 2 evidence, complete denominators and explicit qualification limits."""
import html
import json
import os
import re
from pathlib import Path
import numpy as np
from . import ROOT,OUT,R3,read,asset,write_new,verify_asset
from ..protocol_d_v2.access import forbidden,dev_actors
from .stress import arrays


def pooled(stats):
    rows=[r for r in stats if r is not None]
    n=sum(r.get('finite',r.get('n',0)) for r in rows if r.get('rms') is not None)
    return dict(values=n,rms=(sum(r.get('finite',r.get('n',0))*r['rms']**2 for r in rows if r.get('rms') is not None)/n)**.5 if n else None,
        records=len(rows),scorable_records=sum(r.get('rms') is not None for r in rows),
        motion_equal_rms=float(np.sqrt(np.mean([r['rms']**2 for r in rows if r.get('rms') is not None]))) if n else None)


def paired_propagation(records,mass,height):
    """Compare already-computed outputs on common old/new support; no refit."""
    from ..core.s8_core2a_math import residual_metrics
    from ..core.s8_core1_math import describe
    groups={}
    for r in records:groups.setdefault((r['window_id'],r['label']),{})[r['variant']]=r
    results=[]
    for (window,label),g in sorted(groups.items()):
        if set(g)!=set(('old','new')):raise ValueError('missing_paired_propagation_variant')
        z={v:arrays(g[v]['arrays']) for v in g};np.testing.assert_array_equal(z['old']['time'],z['new']['time'])
        common=z['old']['common_kinematic_support']&z['new']['common_kinematic_support'];chains={};cases=[]
        for kernel in ('J','L'):
            good=common.copy()
            for a in z.values():
                for k in ('required_lp10','reference_lp10','gold_lp10',kernel+'_conditional_prediction'):
                    good&=np.isfinite(a[k]).reshape(len(good),-1).all(1)
            chains[kernel]=dict(paired_frames=int(good.sum()),**{v:dict(
                R_K_X_gold=residual_metrics(a['reference_lp10'],a['gold_lp10'],good,mass,height),
                F_K_X_gold=residual_metrics(a['required_lp10'],a['gold_lp10'],good,mass,height),
                F_K_X_pred=residual_metrics(a['required_lp10'],a[kernel+'_conditional_prediction'],good,mass,height)) for v,a in z.items()})
        for case in g['old']['cases']:
            name=case['case']
            for kernel in ('J','L'):
                good=common&z['old'][name+'_'+kernel+'_valid']&z['new'][name+'_'+kernel+'_valid']
                cases.append(dict(case=name,kernel=kernel,paired_frames=int(good.sum()),**{v:dict(
                    force=describe(a[name+'_'+kernel+'_residual_bw'][good]),
                    combined_positive_frames=int(np.sum(a[name+'_'+kernel+'_combined_judge']&good))) for v,a in z.items()}))
        results.append(dict(window_id=window,label=label,original_frames=len(common),common_kinematic_frames=int(common.sum()),
            own_kinematic_frames={v:int(a['common_kinematic_support'].sum()) for v,a in z.items()},chains=chains,cases=cases,
            arrays={v:g[v]['arrays'] for v in g},policy='intersection of original old/new supports; original filtered arrays and thresholds unchanged'))
    return results


def write_open_syscall(line):
    # Match the syscall at the start of the strace record, never Python code
    # inside execve argv (negative tests intentionally contain os.open calls).
    return bool(re.match(r'^\s*(?:\d+\s+)?open(?:at|at2)?\(',line)
        and re.search(r'\bO_(?:WRONLY|RDWR|CREAT|TRUNC)\b',line))


def access_audit(run):
    active=os.environ.get('PDV2_TRACE');bad=[];writes=[];fixtures=[];traces=[];lines=0;early=[];roles=[]
    for path in sorted((run/'logs').glob('syscalls_*.trace')):
        if str(path)==active:continue
        test_trace=False
        with path.open() as f:
            for line in f:
                lines+=1
                if 'execve(' in line and 'protocol_d_v2_phase1.py' in line and '"tests"' in line:test_trace=True
                candidates=[s for s in re.findall(r'"([^"\n]*)"',line) if s.startswith('/')]+re.findall(r'<(/[^<>]*)>',line)
                for s in candidates:
                    expected=test_trace and (s.startswith('/synthetic/') or s.startswith('/tmp/protocol_d_v2_native_denial_') or s.startswith('/tmp/protocol_d_v2_child_denial_'))
                    if expected:
                        fixtures.append(dict(trace=path.name,path=s,line=line.strip()[:1200]));continue
                    if forbidden(s) or re.search(r'(?i)kx2[ab].*(?:heldout|blind|kxtest)',s):bad.append(dict(trace=path.name,path=s,line=line.strip()[:1200]))
                    if write_open_syscall(line):
                        if s not in ('/dev/null','/dev/tty') and not s.startswith(str(OUT)+'/'):
                            writes.append(dict(trace=path.name,path=s,line=line.strip()[:1200]))
        traces.append(asset(path))
    for actor in dev_actors():
        path=run/actor.replace('/','__')/'source_access.jsonl'
        if not path.exists():continue
        for line in path.open():
            row=json.loads(line);roles.append({k:row.get(k) for k in ('actor_id','motion_id','role','phase','kind')})
            if row.get('phase')=='calibration' and row.get('role')!='calibration':early.append(row)
    return dict(schema='protocol-d-v2-phase1-access-audit',traces=traces,syscall_lines=lines,
        forbidden_path_syscalls=bad,writes_outside_task_output=writes,validation_access_before_freeze=early,
        expected_synthetic_negative_test_events=fixtures,source_access_events=roles,passed=not(bad or writes or early),
        scope='completed traced production/test processes and all children; active report trace excluded',
        infrastructure_attempts='Initial nested-strace launches failed before execution. Initial pytest sibling collection was denied before metadata access. Synthetic dangling-link fixture moved to its own guarded-target probe. The historical X3 writer refused the new task output root; a task-local append-only writer preserves the same optical-template operator and candidate order. All attempts retained.',
        parser_policy='Write classification matches the actual syscall name at the start of the strace record. Python code in execve argv is not an open syscall. Initial access_audit.json is preserved; final audit supersedes the initial classification if it contained execve-argument false positives.',
        heldout_executed=False,CARBON_M2_M3_executed=False)


def collect_actor(run,row):
    actor=row['actor_id'];dest=run/actor.replace('/','__')
    required=['model_audit_result','native_result','stress_result']+(['forces_result','qualified_closure_result','propagation_result','xtip_result'] if actor.startswith('han/') else ['proxy_result'])
    missing=[n for n in required if not (dest/(n+'.json')).exists()]
    if missing:raise ValueError('Gate_2_not_complete/'+actor+'/'+','.join(missing))
    docs={n:read(asset(dest/(n+'.json'))) for n in required}
    anatomy=read(docs['model_audit_result']['anatomy']);native=[r for r in map(read,docs['native_result']['records']) if r['role']=='validation']
    nframes=sum(r['original_frames'] for r in native)
    if nframes!=row['validation_frames'] or len(native)!=len(row['validation_motions']):raise ValueError('validation_denominator/'+actor)
    K={v:dict(position_m=pooled([r[v+'_K']['position_m'] for r in native]),rotation_deg=pooled([r[v+'_K']['rotation_deg'] for r in native]),
        unresolved_frames=sum(r[v+'_K']['solver_failed_frames'] for r in native),unobserved_frames=sum(r[v+'_K']['unobserved_frames'] for r in native),
        native_position_max_m=max(r[v+'_K']['native_position_max_m'] for r in native),native_rotation_matrix_max=max(r[v+'_K']['native_rotation_matrix_max'] for r in native)) for v in ('old','new')}
    for v in ('old','new'):
        stats=[r[v+'_K'] for r in native]
        K[v]['engineering_diagnostics']=dict(records=len(stats),position_RMS_threshold_m=.02,rotation_RMS_threshold_deg=5.,
            position_below_threshold=sum(s['position_m']['rms'] is not None and s['position_m']['rms']<=.02 for s in stats),
            rotation_below_threshold=sum(s['rotation_deg']['rms'] is not None and s['rotation_deg']['rms']<=5. for s in stats),
            both_below_threshold=sum(s['position_m']['rms'] is not None and s['rotation_deg']['rms'] is not None
                and s['position_m']['rms']<=.02 and s['rotation_deg']['rms']<=5. for s in stats),
            interpretation='unchanged engineering diagnostic lines; not independent anatomical or dynamic qualification')
    stress=list(map(read,docs['stress_result']['records']));groups=[]
    expected_routes=96 if actor.startswith('han/') else 48
    if len(stress)!=expected_routes:raise ValueError('stress_denominator/'+actor)
    for arm in ('B','C_old','C_new'):
        for method in ('ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'):
            rr=[r for r in stress if r['arm']==arm and r['method']==method]
            groups.append(dict(arm=arm,method=method,routes=len(rr),unresolved=sum(r['unresolved_frames'] for r in rr),
                metrics={ref:dict(position_mm=pooled([r['metrics'][ref]['position_mm'] for r in rr]),rotation_deg=pooled([r['metrics'][ref]['relative_rotation_deg'] for r in rr])) for ref in ('R_A','R_K_old','R_K_new')},
                native_10kN_routes=sum(r['native_clock_dynamics']['alarm_10kN'] is True for r in rr),
                PCHIP_10kN_routes=sum(r['evaluation_clock_dynamics']['alarm_10kN'] is True for r in rr)))
    result=dict(actor_id=actor,structural_gate_passed=anatomy['structural_gate_passed'],anatomical_gate_passed=anatomy['anatomical_gate_passed'],
        height=anatomy['height_acceptance'],anatomy=docs['model_audit_result']['anatomy'],views=docs['model_audit_result']['views'],
        validation_records=len(native),validation_frames=nframes,K=K,stress=groups,stage_receipts={k:asset(dest/(k+'.json')) for k in required},
        mass_status=row['mass_status'],native_agreement=anatomy['native_agreement'])
    if actor.startswith('han/'):
        force=list(map(read,docs['forces_result']['records']));closure=[];x4=[];source_qualification=[]
        qualified={r['motion_id']:r for r in map(read,docs['qualified_closure_result']['records'])}
        for rec in force:
            r=dict(motion_id=rec['motion_id'],source_frames=rec['source_frames'],models={},round3_models={})
            for variant in ('old','new'):
                b=rec['branches'][variant]
                source_audit=read(b['source_audit'])
                source_qualification.append(dict(motion_id=rec['motion_id'],variant=variant,
                    source_audit=b['source_audit'],kinematics_available=b['kinematics_available'],
                    **{k:source_audit.get(k) for k in ('primary_bucket','issues','frames','eligible_optical_frames',
                        'complete_optical_frames','hard_conflict_frames','nonfinite_sensor_samples','total_wrench_observable_frames')}))
                full=read(qualified[rec['motion_id']]['branches'][variant])
                r['models'][variant]=full if full['status']=='COMPUTED' else None
                r['round3_models'][variant]=None if not b['X3_closure'] else read(b['X3_closure'])
                x=read(b['X4_1']);x4.append(dict(motion_id=rec['motion_id'],variant=variant,source_frames=x['source_frames'],scored_frames=x['scored_frames'],
                    nonflat=x['nonflat'],branches=x['branches'],scores=x['scores'],constraints=x['constraints'],prediction_diagnostics=x['prediction_diagnostics'],
                    native_failure_frames=x['native_failure_frames'],native_failures=x['native_failures'],
                    native_balance_identity_error_max=x['native_balance_identity_error_max']))
            r['common_frame_lp10']=None
            if all(r['models'][v] is not None for v in ('old','new')):
                oz,nz=[arrays(r['models'][v]['branches']['lp10']['arrays']) for v in ('old','new')]
                valid=(oz['status']==1)&(nz['status']==1)
                from ..core.s8_core1_math import closure_statistics
                meta=read(asset(dest/'independent_acceptance_metadata.json'))
                r['common_frame_lp10']=dict(frames=int(valid.sum()),**{v:closure_statistics(z['F'],z['M'],valid,meta['mass_kg'],meta['height_m']) for v,z in [('old',oz),('new',nz)]})
            closure.append(r)
        result['Han']=dict(source_records=len(force),source_frames=sum(r['source_frames'] for r in force),
            source_qualification=source_qualification,closure=closure,X4_1=x4,propagation=list(map(read,docs['propagation_result']['records'])),
            X_Tip=[read(c) for rr in map(read,docs['xtip_result']['records']) for c in rr['cases']])
        meta=read(asset(dest/'independent_acceptance_metadata.json'))
        result['Han']['paired_propagation']=paired_propagation(result['Han']['propagation'],meta['mass_kg'],meta['height_m'])
    else:
        proxy=list(map(read,docs['proxy_result']['records']))
        result['proxy']={v:dict(records=len(proxy),source_frames=sum(r['branches'][v]['total_frames'] for r in proxy),
            observed_frames=sum(r['branches'][v]['observed_frames'] for r in proxy),COM_outside_frames=sum(r['branches'][v]['COM_outside_frames'] for r in proxy),
            inferred_support_frames=sum(r['branches'][v]['inferred_support_frames'] for r in proxy),
            unsupported_proxy_frames=sum(r['branches'][v]['unsupported_proxy_frames'] for r in proxy),
            penetration_proxy_frames=sum(r['branches'][v]['penetration_proxy_frames'] for r in proxy),
            dynamics_computed=sum(read(r['branches'][v]['dynamics'])['computed'] for r in proxy),
            dynamics_failures=sum(read(r['branches'][v]['dynamics'])['failures'] for r in proxy),
            dynamics_samples=sum(read(r['branches'][v]['dynamics'])['samples'] for r in proxy),
            derivative_unavailable_samples=sum(read(r['branches'][v]['dynamics'])['derivative_unavailable'] for r in proxy),
            dynamics_scope='unchanged registered sampling of endpoints, uniform frames, acceleration extremes and jump neighbors; geometry/COM uses every native frame',
            actual_contact_truth=False,measured_load_closure='UNVERIFIABLE',actual_tipping='UNVERIFIABLE') for v in ('old','new')}
    return result


def fmt(x,digits=2):return '不可验证' if x is None else f'{x:.{digits}f}'


STYLE='<style>body{font:16px/1.5 system-ui;margin:36px auto;max-width:1400px;padding:0 24px;color:#17232d}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{padding:8px;border:1px solid #ccd5dd;text-align:left}img{max-width:100%}.fail{color:#b42331}code,pre{background:#f2f5f7}details{margin:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#006a96}</style>'


def pilot_parity(run):
    rows=[]
    for actor in ('han/s006','bvh/AirplaneRiveting/S01','andy/2274'):
        folder=actor.replace('/','__')
        prior=read(asset(R3/folder/'evaluation_result.json'))
        current=read(asset(run/folder/'native_result.json'))
        lookup={r['motion_id']:r for r in map(read,current['records'])}
        for old in map(read,prior['records']):
            now=lookup[old['motion_id']]
            for variant in ('old_K','new_K'):
                a,b=arrays(old[variant]['arrays']),arrays(now[variant]['arrays'])
                np.testing.assert_array_equal(a['time'],b['time'])
                dq=float(np.max(abs(a['q']-b['q'])))
                dt=float(np.max(abs(a['target_transforms']-b['target_transforms'])))
                status=bool(np.array_equal(a['solver_status'],b['solver_status']))
                rows.append(dict(actor_id=actor,motion_id=old['motion_id'],variant=variant,
                    round3=old[variant]['arrays'],phase1=now[variant]['arrays'],frames=len(a['time']),
                    q_max_abs_difference=dq,target_transform_max_abs_difference=dt,status_identical=status,
                    within_1e_12=bool(max(dq,dt)<=1e-12 and status)))
    return write_new(run/'pilot_trajectory_reproduction.json',dict(rows=rows,
        passed=all(r['within_1e_12'] for r in rows),scope='post-freeze comparison only; no fitting or parameter updates'))


def report(run):
    reg=read(asset(run/'registration.json'))
    for ref in reg['implementation']:verify_asset(ref)
    verify_asset(reg['protocol'])
    rows=[collect_actor(run,r) for r in reg['actors']]
    parity_ref=pilot_parity(run)
    from .xtip_statistics import analyze
    tip_ref=analyze(run);tip=read(tip_ref)
    audit_ref=write_new(run/'access_audit.json',access_audit(run))
    compact=[{k:v for k,v in r.items() if k!='Han'} for r in rows]
    summary=write_new(run/'gate2_summary.json',dict(schema='protocol-d-v2-r3-Dev-gate2',gate='STOP_GATE_2',
        authorization=reg['authorization'],protocol=reg['protocol'],actors=compact,actors_total=20,
        structural_passed=sum(r['structural_gate_passed'] for r in rows),anatomical_passed=sum(r['anatomical_gate_passed'] for r in rows),
        validation_records=sum(r['validation_records'] for r in rows),validation_frames=sum(r['validation_frames'] for r in rows),
        access_audit=audit_ref,X_Tip_statistics=tip_ref,pilot_trajectory_reproduction=parity_ref,
        tests=asset(run/'test_receipt_final.json'),heldout_authorized=False,heldout_executed=False,qualification_promoted=False))
    parts=['<!doctype html><meta charset="utf-8"><title>Protocol D v2 r3 — Dev Gate 2</title>',STYLE,
        '<h1>Protocol D v2 r3 · 20 Dev · Stop Gate 2</h1>',
        '<p><b>Phase 1 完成并停止。Held-out 未执行、未授权。</b>用户已书面豁免 Round 3 条件 3；旧 Gate 1 判定保持原样。标定算法、标定动作权重、物理尺度公式、读出策略与冻结 K 数值参数未调参。</p>',
        f'<p>结构门禁 {sum(r["structural_gate_passed"] for r in rows)}/20；计入已提供独立身高的解剖门禁 {sum(r["anatomical_gate_passed"] for r in rows)}/20。Han s002 与 s004 的身高超出 ±5%：保留 FAIL，不反调。其余 16 人没有独立身高，不能视为身高通过。</p>',
        '<p>源标记/关节代理中心不是独立解剖骨真值；模板缩放惯性不授予 inertia_verified 或 X_qualified。16 名 KX1 未登记独立体质量，沿用模板质量并标为代理模型，不能解释为真实受试者的绝对载荷。没有测力及接触真值的项目标为不可验证；COM 越界与网格穿透只作为代理诊断。</p>',
        '<p><a href="preflight.json">Round 3 三试点模型字节与读出一致性</a> · <a href="pilot_trajectory_reproduction.json">相同试次的 Round 3 / Phase 1 轨迹数值复现核查</a></p>',
        '<p><a href="gate2_summary.json">总表 JSON</a> · <a href="access_audit_final.json">最终访问审计</a> · <a href="test_receipt_final.json">测试</a> · <a href="reproduction.json">复现命令</a> · <a href="delivery.json">哈希清单</a></p>',
        '<h2>20 人解剖门禁及完整 native K</h2><table><tr><th>Actor</th><th>结构 / 总门禁</th><th>网格高 / 独立身高误差</th><th>Validation 动作 / 帧</th><th>旧→新位置 RMS mm</th><th>旧→新旋转 RMS °</th><th>旧→新未收敛帧</th></tr>']
    for r in rows:
        h=r['height'];old,new=r['K']['old'],r['K']['new'];delta='未提供' if h['true_m'] is None else fmt(h['signed_relative_error']*100)+'% '+h['status']
        parts.append(f'<tr><td><a href="{r["actor_id"].replace("/","__")}/actor_report.html">{r["actor_id"]}</a></td><td>{"PASS" if r["structural_gate_passed"] else "FAIL"} / {"PASS" if r["anatomical_gate_passed"] else "FAIL"}</td><td>{h["measured_m"]:.4f} m / {delta}</td><td>{r["validation_records"]} / {r["validation_frames"]:,}</td><td>{fmt(old["position_m"]["rms"]*1000)} → {fmt(new["position_m"]["rms"]*1000)}</td><td>{fmt(old["rotation_deg"]["rms"])} → {fmt(new["rotation_deg"]["rms"])}</td><td>{old["unresolved_frames"]} → {new["unresolved_frames"]}</td></tr>')
    parts.append('</table><p>表中 native K 为原始 validation 的有效点值池化 RMS；逐动作等权 RMS 和全部失败分母保存在 JSON。原 48 窗口 × 八表征另列 B/旧 C/新 C 共 1,152 条路线，参照各自重新计算的 R_K。</p>')
    parts.append('<h2>Han 4 人 · 完整 X3 源资格账本 · lp10 闭合</h2><p>沿用历史完整 Dev X3 的 static/idling 模板规则及有效 K 掩码，包含全部五个冻结分支。另保留 Round 3 试点函数结果供兼容比较；两套资格分母明确分开，未修改标定或滤波参数。</p><table><tr><th>Actor</th><th>源记录</th><th>共同有效帧</th><th>旧→新共同帧力 RMS BW</th><th>旧→新共同帧力矩 RMS BW·H</th></tr>')
    for r in rows:
        if 'Han' not in r:continue
        paired=[v['common_frame_lp10'] for v in r['Han']['closure'] if v['common_frame_lp10'] is not None]
        values={variant:{key:pooled([p[variant][key] for p in paired]) for key in ('force_norm_bw','torque_norm_bwh')} for variant in ('old','new')}
        show=lambda key:fmt(values['old'][key]['rms'],4)+' → '+fmt(values['new'][key]['rms'],4)
        parts.append(f'<tr><td>{r["actor_id"]}</td><td>{r["Han"]["source_records"]}</td><td>{sum(p["frames"] for p in paired)}</td><td>{show("force_norm_bw")}</td><td>{show("torque_norm_bwh")}</td></tr>')
    parts.append('</table><h2>X-Tip · 原冻结窗口统计</h2><p><a href="X_Tip_regression_statistics.json">完整 all12 / low_dynamic、J/L、配对相位、LOAO、覆盖率、单调性与缺失分母</a>。每窗口内汇总全部六旋转或两位置表征，不作为独立受试者。失败工况保留，缺失表征使该窗口组合不可评分。</p>')
    parts.append(f'<p>计划 1,944 工况；完成收据 {tip["completed_case_receipts"]}，保留 FAIL {len(tip["failed_cases"])}。覆盖率按运动学支撑与 J/L 共同有限值交集统计。</p><table><tr><th>Model</th><th>完成工况</th><th>评分 / 网格帧</th><th>原生失败 / 预测缺失帧</th><th>最大 FK 位置 / 旋转矩阵误差</th><th>22 body 刚体误差 m</th><th>J / L 约束在 1e-9 内为零</th></tr>')
    for variant,c in tip['geometry_constraints_summary'].items():
        parts.append(f'<tr><td>{variant}</td><td>{c["computed_cases"]}/{c["case_receipts"]}</td><td>{c["scored_prediction_frames"]}/{c["evaluation_grid_frames"]}</td><td>{c["native_failure_frames"]} / {c["missing_prediction_frames"]}</td><td>{c["native_fk_max_m"]} / {c["native_fk_rotation_matrix_max"]}</td><td>{c["all22_rigid_max_m"]}</td><td>{c["constraints"]["J"]["all_zero_at_1e_9"]} / {c["constraints"]["L"]["all_zero_at_1e_9"]}</td></tr>')
    parts.append('</table><p>下面列 all12 / J / joint6；LOAO 仅在这 4 名 Dev 之间留一人，不读取任何被封存受试者。完整约束违反量、各分支与低动态子集见 JSON；计算通过不授予 X_qualified。</p><table><tr><th>Model / Cohort / Case</th><th>Windows</th><th>Clean → Defect</th><th>AUROC</th><th>LOAO FP / FN</th></tr>')
    for t in tip['tables']:
        if t['subset']!='all12' or t['kernel']!='J' or t['metric']!='joint6':continue
        parts.append(f'<tr><td>{t["variant"]} / {t["cohort"]} / {t["case"]}</td><td>{t["n"]}</td><td>{fmt(t.get("clean_mean"),4)} → {fmt(t.get("defect_mean"),4)}</td><td>{fmt(t["auc"],3)}</td><td>{fmt(t["loo_fp"],3)} / {fmt(t["loo_fn"],3)}</td></tr>')
    parts.append('</table>')
    for view in ('front','side','back'):parts.append(f'<h2>{view} · 全网格缩略墙</h2><a href="visual_wall/{view}.png"><img src="visual_wall/{view}.png" alt="20 Dev full mesh {view}"></a>')
    for r in rows:
        dest=run/r['actor_id'].replace('/','__');write_new(dest/'actor_summary.json',r)
        actor_html=['<!doctype html><meta charset="utf-8"><title>'+html.escape(r['actor_id'])+'</title>',STYLE,'<p><a href="../gate2_report.html">返回总表</a></p>',
            '<h1>'+html.escape(r['actor_id'])+'</h1>','<p>完整逐动作、窗口、分流、失败分母与质量/尺度收据：</p><p><a href="actor_summary.json">Actor JSON</a> · <a href="target/scale_estimation.json">尺度来源</a> · <a href="audit/anatomy.json">解剖与惯性审计</a></p>']
        for view in r['views']:actor_html.append('<img src="'+str(Path(view['path']).relative_to(dest))+'">')
        actor_html.append('<h2>B/C × 八表征</h2><table><tr><th>Arm / Method</th><th>Routes</th><th>F−R_A mm</th><th>F−对应 R_K mm</th><th>未收敛</th><th>10 kN native / PCHIP</th></tr>')
        for g in r['stress']:
            reference='R_K_new' if g['arm']=='C_new' else 'R_K_old'
            actor_html.append(f'<tr><td>{g["arm"]} / {g["method"]}</td><td>{g["routes"]}</td><td>{fmt(g["metrics"]["R_A"]["position_mm"]["rms"])}</td><td>{fmt(g["metrics"][reference]["position_mm"]["rms"])}</td><td>{g["unresolved"]}</td><td>{g["native_10kN_routes"]} / {g["PCHIP_10kN_routes"]}</td></tr>')
        actor_html.append('</table>')
        if 'Han' in r:
            actor_html.append('<h2>Han 测力台闭合与 X4.1 / X-Tip</h2><p><a href="han_regression.html">完整新旧回归对比</a></p>')
            write_han_report(dest,r)
            parts.append(f'<p><a href="{dest.name}/han_regression.html">{r["actor_id"]}：完整测力台闭合、X4.1、X-Tip 新旧对比</a></p>')
        else:actor_html.append('<h2>证据分级代理审计</h2><p>没有合法 Dev 元数据中的独立体质量，保留模板质量；动力学值仅作模型可运行及归一化代理诊断，不代表该受试者的真实绝对载荷。COM/足底使用全帧，动力学沿用冻结抽样规则；没有测力或接触真值的项目不可验证。</p><pre>'+html.escape(json.dumps(r['proxy'],ensure_ascii=False,indent=2))+'</pre>')
        with (dest/'actor_report.html').open('x') as h:h.write('\n'.join(actor_html))
    parts.append('<h2>审计与边界</h2><p>所有生产进程及子进程使用单线程 BLAS，最多 2 个数值 worker；Landlock 写入限制在本任务输出根目录。测试初次收集被 Python 守卫拦截、嵌套 strace 启动失败及合成负向用例均保留在日志，未以此放宽实际数据权限。</p>')
    with (run/'gate2_report.html').open('x') as h:h.write('\n'.join(parts))
    print('STOP_GATE_2_REPORT',summary,flush=True)


def write_han_report(dest,r):
    hdata=r['Han'];parts=['<!doctype html><meta charset="utf-8"><title>Han regression</title>',STYLE,
        '<p><a href="actor_report.html">返回 Actor</a></p><h1>'+r['actor_id']+' · 新旧 M_X 完整回归</h1>',
        f'<p>{hdata["source_records"]} 条原测力源，{hdata["source_frames"]:,} 光学帧。无 K 的源记录、无完整支撑、非平地道具及求解失败保留。旧 M_X 使用原冻结惯性，新 M_X 只做一次质量归一化。</p>',
        '<h2>X3 · 完整源资格账本 · lp10 闭合</h2><p>各自有效帧与共同有效帧分别报告；无有效支撑为不可验证，不能记成零残余。源资格与本次重新审计的历史完整 Dev 规则一致；全部五分支和分支共同支撑统计见 JSON。</p><table><tr><th>Motion</th><th>旧/新有效帧</th><th>旧/新域越界帧</th><th>旧/新原生失败帧</th><th>旧/新力 RMS BW</th><th>旧/新力矩 RMS BW·H</th><th>共同帧</th><th>共同帧旧/新力矩</th></tr>']
    for r0 in hdata['closure']:
        b=[None if r0['models'][v] is None else r0['models'][v]['branches']['lp10'] for v in ('old','new')]
        pair=r0['common_frame_lp10'];valid=' / '.join('—' if v is None else str(v['valid_frames']) for v in b)
        metric=lambda k:' / '.join('不可验证' if v is None else fmt(v['metrics'][k]['rms'],4) for v in b)
        counts=lambda key:' / '.join('—' if v is None else str(v[key]) for v in b)
        parts.append(f'<tr><td>{r0["motion_id"]}</td><td>{valid}</td><td>{counts("domain_overshoot_frames")}</td><td>{counts("native_failure_frames")}</td><td>{metric("force_norm_bw")}</td><td>{metric("torque_norm_bwh")}</td><td>{pair["frames"] if pair else "—"}</td><td>{"—" if pair is None else fmt(pair["old"]["torque_norm_bwh"]["rms"],4)+" / "+fmt(pair["new"]["torque_norm_bwh"]["rms"],4)}</td></tr>')
    parts.append('</table><details><summary>Round 3 试点函数兼容结果：静态模板限定，单独保留分母</summary><p>试点函数只选择 static 模板；原完整 Dev 审计还允许已登记的 idling 模板回退。两套结果同时保留，不按结果好坏择优。</p><table><tr><th>Motion</th><th>旧/新有效帧</th><th>旧/新 lp10 力矩 RMS BW·H</th></tr>')
    for rr in hdata['closure']:
        bs=[None if rr['round3_models'][v] is None else rr['round3_models'][v]['branches']['lp10'] for v in ('old','new')]
        count=' / '.join('—' if b is None else str(b['valid_frames']) for b in bs)
        rms=' / '.join('不可验证' if b is None else fmt(b['metrics']['torque_norm_bwh']['rms'],4) for b in bs)
        parts.append(f'<tr><td>{rr["motion_id"]}</td><td>{count}</td><td>{rms}</td></tr>')
    parts.append('</table></details><h2>X4.1 · native demand 后匹配滤波与 J/L</h2><p>J=1e-4、L=0、μ=0.8、f_floor=0.005 BW、τ₀=0.02 s；零输出后滤波。完整五项阈值、事件不足与不可验证分母见 Actor JSON。</p><table><tr><th>Motion / Model</th><th>有效/总帧</th><th>原生失败帧</th><th>lp10 力 / 力矩 RMS</th><th>J 逐足力 RMSE BW</th><th>L 逐足力 RMSE BW</th><th>J / L 全指标通过</th></tr>')
    for x in hdata['X4_1']:
        parts.append(f'<tr><td>{x["motion_id"]} / {x["variant"]}</td><td>{x["scored_frames"]}/{x["source_frames"]}</td><td>{x["native_failure_frames"]}</td><td>{fmt(x["branches"]["lp10"]["force"]["rms"],4)} / {fmt(x["branches"]["lp10"]["moment"]["rms"],4)}</td><td>{fmt(x["scores"]["J"]["values"]["foot_force_vector_rmse_bw"],4)}</td><td>{fmt(x["scores"]["L"]["values"]["foot_force_vector_rmse_bw"],4)}</td><td>{x["scores"]["J"]["record_pass"]} / {x["scores"]["L"]["record_pass"]}</td></tr>')
    parts.append('</table><h2>测力台源资格审计</h2><table><tr><th>Motion / Model</th><th>Bucket</th><th>K 可用</th><th>可评估 / 总帧</th><th>问题与完整收据</th></tr>')
    for q in hdata['source_qualification']:
        link=str(Path(q['source_audit']['path']).relative_to(dest))
        parts.append(f'<tr><td>{q["motion_id"]} / {q["variant"]}</td><td>{q["primary_bucket"]}</td><td>{q["kinematics_available"]}</td><td>{q["eligible_optical_frames"]} / {q["frames"]}</td><td><a href="{link}">{html.escape(str(q["issues"]))}</a></td></tr>')
    parts.append('</table><h2>X4.1 · R_K/F_K 传播与 ±2/3/5 cm</h2><table><tr><th>Model / Window / Representation</th><th>共同/原帧</th><th>J: RK+gold / FK+gold / FK+pred 力 RMS BW</th><th>L: FK+pred</th><th>7 个几何缺陷</th></tr>')
    for p in hdata['propagation']:
        c=p['chains'];j=' / '.join(fmt(c['J'][k]['force']['rms'],4) for k in ('R_K_X_gold','F_K_X_gold','F_K_X_pred'))
        parts.append(f'<tr><td>{p["variant"]} / {p["window_id"]} / {p["label"]}</td><td>{p["common_kinematic_frames"]}/{p["original_reference_frames"]}</td><td>{j}</td><td>{fmt(c["L"]["F_K_X_pred"]["force"]["rms"],4)}</td><td><details><summary>展开</summary><pre>{html.escape(json.dumps(p["cases"],ensure_ascii=False,indent=2))}</pre></details></td></tr>')
    parts.append('</table><h2>X4.1 · 新旧共同支撑配对</h2><p>上一表按各模型内部八表征共同支撑统计。本表进一步取新旧交集，原过滤输出和阈值保持不变；缺失分母完整保留，七个缺陷的配对结果见 JSON。</p><table><tr><th>Window / Representation</th><th>旧 / 新各自支撑</th><th>J 配对帧</th><th>J F_K+X_pred 力 RMS：旧 → 新 BW</th></tr>')
    for p in hdata['paired_propagation']:
        c=p['chains']['J'];counts=p['own_kinematic_frames']
        parts.append(f'<tr><td>{p["window_id"]} / {p["label"]}</td><td>{counts["old"]} / {counts["new"]}</td><td>{c["paired_frames"]}</td><td>{fmt(c["old"]["F_K_X_pred"]["force"]["rms"],4)} → {fmt(c["new"]["F_K_X_pred"]["force"]["rms"],4)}</td></tr>')
    parts.append('</table><h2>X-Tip · 固定刚体倾转 / 时间压缩</h2><p>原 3 窗口 × 9 表征 × 9 工况 × 新旧两模型。全运动学支撑，不使用测力资格掩码。注入超出 XML 域或未达目标保留 FAIL；不裁剪角度、不回退幅度。</p><table><tr><th>Model / Window / Representation / Case</th><th>状态 / 有效帧</th><th>J 力 / COM 力矩 / joint6 RMS</th><th>L joint6 RMS</th></tr>')
    for c in hdata['X_Tip']:
        m=c.get('metrics');j='—' if not m else ' / '.join(fmt(m['J'][k]['rms'],4) for k in ('force','moment_com','joint6'))
        l='—' if not m else fmt(m['L']['joint6']['rms'],4)
        parts.append(f'<tr><td>{c["variant"]} / {c["window_id"]} / {c["label"]} / {c["case"]}</td><td>{c["status"]} / {c["eligible_frames"]} {html.escape(c.get("error",""))}</td><td>{j}</td><td>{l}</td></tr>')
    parts.append('</table><p>结构、数值和代理诊断均不自动提升 anatomical_bone_truth、inertia_verified 或 X_qualified。</p>')
    with (dest/'han_regression.html').open('x') as h:h.write('\n'.join(parts))
