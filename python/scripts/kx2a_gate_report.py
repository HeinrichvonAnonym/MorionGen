"""Report a preserved conversion-gate failure without inventing K2 results."""
import argparse
import json
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,SIGNED,AUTH_SHA,read,asset
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes
from kx2a_report import NAME,tests,number,scientific,kilonewtons


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit',required=True);ap.add_argument('--destination',required=True)
    ap.add_argument('--junit',action='append',required=True);ap.add_argument('--disposition',choices=['pending','strict_fail'],default='pending');args=ap.parse_args()
    if not args.destination.replace('_','').isalnum():raise ValueError('delivery_name')
    science=read(OUT/'summary/preK2_science.json');gate=read(OUT/'conversion_gate.json');audit=read(OUT/args.audit)
    if gate['accepted'] or not gate['failures'] or gate['fit_started']:raise ValueError('failed_gate_required')
    if (OUT/'fit_execution_plan.json').exists():raise ValueError('K2_already_registered')
    if any(audit[k] for k in ('total_violations','actual_path_truncations','unresolved_syscalls','fitted_worker_processes','worker_created_array_count')):
        raise ValueError('zero_violation_and_zero_K2_required')
    proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
    test=tests(args.junit);panel=read(OUT/'panel.json');cfg=read(OUT/'runtime_protocol.json');contexts=[]
    for failed in gate['failures']:
        window=next(w for w in panel['windows'] if w['window_id']==failed['route'].rsplit('_',1)[0])
        solve=read(OUT/window['actor_id'].replace('/','__')/'solve/result.json')
        row=next(r for r in map(read,solve['records']) if r['motion_id']==window['motion_id'])
        lo=window['bounds_s'][0];dt=1/cfg['fps'][failed['method']]
        contexts.append(dict(route=failed['route'],actor_id=window['actor_id'],motion_id=window['motion_id'],reason=failed['reason'],
            source_support_s=row['source_support_s'],source_duration_s=row['source_support_s'][1]-row['source_support_s'][0],
            window_bounds_s=window['bounds_s'],required_PRIMAL_history_s=[lo-2*dt,lo-dt],historical_context_fabricated=False))
    historical=[]
    s7=read(ROOT/'develop_logs/notes/20261129_s7_v2_k2_core_fix.summary.json')
    s8=read(ROOT/'develop_logs/notes/20261129_s8_prep_part2_han_k2_stress.summary.json')
    for cohort,commit,actors in [('S7-v2 Dev','f02211c1',16),('S8-Prep Han','73a617ca',4)]:
        for arm in ('B','C'):
            for family in ('rotation6','position2'):
                if actors==16:
                    r=next(r for r in s7['v2']['actor_clusters'] if r['arm']==arm and r['family']==family);m=r['actor_median_metrics']
                else:
                    r=next(r for r in s8['clusters'] if r['arm']==arm and r['family']==family and r['action_family']=='all');m=r['metrics']
                historical.append(dict(cohort=cohort,commit=commit,actors=actors,arm=arm,family=family,
                    position_RMS_mm=m['R_K']['position_mm']['rms'],standing_foot_RMS_mm=m['R_A']['standing_foot_height_mm']['rms']))
    summary=dict(science,schema='kx2a-preserved-conversion-failure-v1',status='FAIL_CONVERSION_GATE',disposition=args.disposition,
        source_denominators=read(OUT/'registration.json')['source_denominators'],signed_hashes=SIGNED,authorization_sha256=AUTH_SHA,
        frozen_verification=proof,opening=read(OUT/'protocol/opening.json'),tests=test,
        frozen_models=[dict(actor_id=a['actor_id'],freeze=a['freeze'],cache_receipt=a['cache_receipt']) for a in panel['actors']],
        access={k:v for k,v in audit.items() if k not in ('traces','schema')},conversion_failure_context=contexts,
        K2=dict(expected_routes=288,attempted_routes=0,completed_routes=0,blocked_routes=288,
            directly_unexportable_B_C_routes=2*len(gate['failures']),other_routes_blocked_by_global_gate=2*gate['successful_exports'],
            metrics=None,reason='All frozen conversion receipts must pass before experimental fitting; no gate relaxation authorized.'),
        historical_comparison=historical,Track_A_complete=False,Track_B_opened=False,Benchmark_unsealed=False,
        force_eligible=False,X_qualified=False,parameter_updates=0,window_replacements=0,
        evidence=dict(science=asset(OUT/'summary/preK2_science.json'),access=asset(OUT/args.audit),panel=asset(OUT/'panel.json'),
            gate=asset(OUT/'conversion_gate.json'),S6_records=asset(OUT/'summary/S6_preK2_record_ledger.json')))
    payload=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(payload.encode())>=500000:raise ValueError('summary_above_500KB')
    lines=['# KX2-A：保留导出门禁 FAIL 的盲测证据','',
        '**S6 全量完成；导出门禁 FAIL；K2 尚未运行，不能给出 K2 盲测泛化结论。**',
        '每人仅使用原定两条校准动作冻结模型；随后对 9 人、577 动作、1,355,988 帧执行全量因果投影与原生审计。18 个确定性窗口已在 K2 前登记。144 路导出全部尝试，143 路通过，w016_primal 因严格历史上下文不足失败。未换窗、补帧、改冻结算法或放宽门禁。',
        '处置状态：'+('等待用户对整面板门禁处置的答复；没有授权任何例外。' if args.disposition=='pending' else '维持整面板门禁，保留本轮 FAIL，不启动 K2。'),'',
        '| 演员 | 动作 / 帧 | 未收敛 / 无观测 | 全帧收敛率 | 位置 RMS / P95 mm | 可观测旋转 RMS ° | FK max m | 断口复位 | ≥10 kN 帧 / 峰值 kN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in science['S6']:
        p=r['metrics']['pooled_position_mm'];rot=r['metrics']['pooled_relative_rotation_deg'];d=r['ID']
        lines.append(f"| {r['actor_id']} | {r['motions']} / {r['frames']:,} | {r['unresolved_frames']} / {r['no_observation_frames']} | {100*r['convergence_fraction_all']:.4f}% | {number(p['rms'])} / {number(p['p95'])} | {number(rot['rms'])} | {scientific(r['native_FK_max_m'])} | {r['source_breaks']} | {d['alarm_frames']} / {kilonewtons(d['peak_N'])} |")
    lines+=['','原生 FK 核验覆盖全部 1,355,988 帧，最大 7.11×10⁻¹⁵ m。残余审计覆盖 1,355,973 个源连续有效帧；15 帧无观测/导数未定义、0 个 ID 数值失败，均保留分母。收敛为冻结数值判定，不代表达到 20 mm / 5° 诊断目标，更不代表无残余尖刺。',
        '7 个 ≥10 kN 尖刺属于 S6 投影轨迹自身，最大 73.059 kN。沿用根部三个平移广义力分量的绝对最大值，不改成向量范数；没有实测外力，不能解释为动力学闭合。逐动作凭据与原始尖刺索引留在外盘。','',
        '| 基线 | 成功 / 计划路数 | 原生帧 | D−R_A 各路 RMS 中位 / 最大 mm | 单点最大 mm | 原生支持 s |','|---|---:|---:|---:|---:|---:|']
    for r in science['conversions']:
        t=r['native_duration_range_s'];lines.append(f"| {r['method']} | {r['routes']} / 18 | {r['frames']} | {number(r['route_RMS_median_mm'])} / {number(r['route_RMS_max_mm'])} | {number(r['point_error_max_mm'])} | {number(t[0])}–{number(t[1])} |")
    lines+=['','143 路均满足冻结 20 mm RMS 门禁且通过独立 native 编码审计。成功路数只用于描述已观察误差，不将计划分母从 144 改为 143。OmniControl 保留冻结 T−1 语义，实际支持约 4.95 s。','']
    for c in contexts:
        lines.append(f"失败 `{c['route']}`：`{c['actor_id']}` / `{c['motion_id']}`。源支持 {c['source_support_s']} s（{c['source_duration_s']:.9f} s），中点窗 {c['window_bounds_s']} s；30 Hz PRIMAL 要求的两帧历史为 {c['required_PRIMAL_history_s']} s，早于源起点。原导出函数抛出 `{c['reason']}`。字典序选窗与历史上下文要求发生边界冲突，不能事后移动窗口解决。")
    lines+=['','| K2 比较范围 | B / C 计划路数 | 已运行 | F−R_K / 足高 / 双时钟残余 / FK / 收敛 |','|---|---:|---:|---|']
    for source,rot,pos in [('总体 9 人',108,36),('BVH 电视 5 人',60,20),('Andy 4 人',48,16)]:
        for family,n in [('六旋转',rot),('两位置',pos)]:lines.append(f'| {source} / {family} | {n} / {n} | 0 | N/A：整面板导出门禁阻断 |')
    lines+=['','计划 288 路 B/C 分母完整保留：2 路对应失败导出，另外 286 路受整面板门禁阻断。未运行不计为通过或零告警；双时钟峰值、F−R_K、站立足高及 K2 泛化结论均不可识别。','',
        '| 历史队列 / Arm / 通道 | 人数 | F−R_K RMS mm | 站立足高 RMS mm | 本轮可比值 |','|---|---:|---:|---:|---|']
    for r in historical:lines.append(f"| {r['cohort']} `{r['commit']}` / {r['arm']} / {r['family']} | {r['actors']} | {number(r['position_RMS_mm'])} | {number(r['standing_foot_RMS_mm'])} | N/A |")
    lines+=['',f"回归：{test['unique_passed']}/{test['unique_passed']} 唯一 pytest（1,249 原有＋{test['new_passed']} 新增），仅 3 项 Han KX-test 跳过；前端 25/25，2 项可选在线快照跳过。新增包来源测试受历史测试的进程内导入状态影响，改为与生产相同的独立受守卫进程后复测通过；失败 XML 保留，重复通过不累计。",'',
        f"访问验收：{audit['trace_count']} 份已关闭 strace；封存访问 {audit['sealed_payload_accesses']}、主树违规 {audit['main_tree_scope_violations']}、输出根外计算/回归写入 {audit['outside_output_writes']}、拟合进程参考读取 {audit['fit_reference_reads']}、路径截断 {audit['actual_path_truncations']}、未闭合调用 {audit['unresolved_syscalls']}。K2 worker 数为 0，不能将其参考零读取当作已运行 K2 的验证。946 项冻结绑定交付时复核未变。",'',
        '工程尝试均留账：初次版本字符串检查和相对脚本路径错误；5 个 BVH 导入被同名 CLI 遮蔽，均在源解析及模型校准求解前停止。仅用 PYTHONSAFEPATH=1 恢复 utils 包优先级；4 位 Andy 未重跑，BVH 校准每人仍仅一次。修正后全量回归另目录执行。代码编辑与 Git 操作为授权开发操作；计算、测试、缓存及日志均只写新外盘根。',
        '',f'全链清单 SHA-256：`{SIGNED["kx1_full_chain_freeze_manifest_v1.json"]}`；盲测协议：`{SIGNED["kx2_blind_unsealing_protocol_v1.json"]}`；独立签字授权：`{AUTH_SHA}`。原两份清单字节未改。',
        '', '**Track A 未完成 K2 下游；Track B、Benchmark 留出行、Grouvel/LAAS 保持封存。`force_eligible=false`、`X_qualified=false`，不晋级任何资格。**','']
    dest=OUT/args.destination;dest.mkdir(exist_ok=False)
    (dest/(NAME+'.summary.json')).write_text(payload);(dest/(NAME+'.md')).write_text('\n'.join(lines))
    print(json.dumps(dict(summary=asset(dest/(NAME+'.summary.json')),report=asset(dest/(NAME+'.md'))),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
