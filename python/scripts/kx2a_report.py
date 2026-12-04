"""Prepare compact Chinese deliverables from completed immutable receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,DISK,SIGNED,AUTH_SHA,read,asset,verify,write
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes

NAME='20261130_kx2a_k_heldout_blind'


def identities(path):
    result={}
    for c in ET.parse(path).iter('testcase'):
        parts=c.get('classname','').split('.');i=next(i for i,p in enumerate(parts) if p.startswith('test_'))
        result['.'.join(parts[i:])+'::'+c.get('name')]='failed' if c.find('failure') is not None or c.find('error') is not None else 'skipped' if c.find('skipped') is not None else 'passed'
    return result


def tests(sources):
    prior=read(ROOT/'develop_logs/notes/20261130_kx1_full_chain_freeze_and_dashboard.summary.json')
    old=set()
    for ref in prior['tests']['receipts']:
        verify(ref);old.update(k for k,v in identities(ref['path']).items() if v=='passed')
    if len(old)!=1249:raise ValueError('historical_1249_identity_denominator')
    final={};attempts=[]
    for source in sources:
        p=OUT/source
        if not p.is_relative_to(OUT) or '..' in Path(source).parts:raise ValueError('junit_scope')
        rows=identities(p);final.update(rows);attempts.append(dict(receipt=asset(p),counts=dict(Counter(rows.values()))))
    passed={k for k,v in final.items() if v=='passed'};skipped=[k for k,v in final.items() if v=='skipped']
    if old-passed or any(v=='failed' for v in final.values()):raise ValueError('missing_or_failed_tests')
    if len(skipped)!=3 or not all('test_all_original_han_calibrations' in s and any(x in s for x in ('s003','s005','s007')) for s in skipped):raise ValueError('unexpected_skip')
    frontend=read(OUT/'tests/frontend_result.json')
    if frontend['counts']['pass']!=25 or frontend['counts']['fail']!=0:raise ValueError('frontend_not_25')
    verify(frontend['receipt'])
    for ref in frontend['inputs']:verify(ref)
    return dict(unique_passed=len(passed),historical_passed=len(old),new_passed=len(passed-old),skipped=skipped,attempts=attempts,
        frontend_passed=25,frontend_receipt=asset(OUT/'tests/frontend_result.json'),optional_live_snapshot_skipped=2,scientific_assertions_changed=False,
        engineering_adapter_note='Only the non-frozen architecture namespace allowlist adds /kx2a_; original scientific test assertions and all 946 signed bindings remain unchanged.')


def number(value,digits=3):return 'N/A' if value is None else f'{value:.{digits}f}'


def kilonewtons(value):return number(None if value is None else value/1000)


def scientific(value):return 'N/A' if value is None else f'{value:.3g}'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audit',required=True);ap.add_argument('--destination',required=True);ap.add_argument('--junit',action='append',required=True);args=ap.parse_args()
    if not args.destination.replace('_','').isalnum():raise ValueError('delivery_name')
    science=read(OUT/'summary/science.json');audit=read(OUT/args.audit)
    if audit['total_violations'] or audit['actual_path_truncations'] or audit['unresolved_syscalls']:raise ValueError('audit_not_zero')
    if audit['fitted_worker_processes']!=18 or audit['worker_created_array_count']!=science['K2']['executable_routes']:raise ValueError('full_fit_process_trace_denominator')
    proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
    if proof['verified_assets']!=946:raise ValueError('946_required')
    test=tests(args.junit)
    old_s7=read(ROOT/'develop_logs/notes/20261129_s7_v2_k2_core_fix.summary.json')
    old_s8=read(ROOT/'develop_logs/notes/20261129_s8_prep_part2_han_k2_stress.summary.json')
    comparison=[]
    for label,commit,actor_count in [('S7-v2 Dev','f02211c1',16),('S8-Prep Han','73a617ca',4),('KX2-A Held-Out','814ecf54',9)]:
        for arm in ('B','C'):
            for fam in ('rotation6','position2'):
                if label.startswith('S7'):
                    row=next(r for r in old_s7['v2']['actor_clusters'] if r['arm']==arm and r['family']==fam);m=row['actor_median_metrics']
                    d=next(r for r in old_s7['dynamics'] if r['version']=='v2' and r['cohort']=='full16' and r['arm']==arm and r['family']==fam)
                    clocks={c:dict(alarms=d[c+'_clock_dynamics']['alarm_routes'],peak_N=d[c+'_clock_dynamics']['peak_N']) for c in ('native','evaluation')}
                elif label.startswith('S8'):
                    row=next(r for r in old_s8['clusters'] if r['arm']==arm and r['family']==fam and r['action_family']=='all');m=row['metrics']
                    clocks={c:dict(alarms=row['clocks'][c]['alarms'],peak_N=row['clocks'][c]['root_peak_N']) for c in ('native','evaluation')}
                else:
                    row=next(r for r in science['K2']['clusters'] if r['source']=='all9' and r['arm']==arm and r['family']==fam);m=row['actor_median_metrics']
                    clocks={c:dict(alarms=row[c+'_ID']['alarm_routes'],peak_N=row[c+'_ID']['peak_N']) for c in ('native','evaluation')}
                comparison.append(dict(cohort=label,accepted_commit=commit,actors=actor_count,arm=arm,family=fam,routes=row['routes'],clocks=clocks,
                    F_minus_RK_position_RMS_mm=m['R_K']['position_mm']['rms'],standing_foot_height_RMS_mm=m['R_A']['standing_foot_height_mm']['rms']))
    compact_access={k:v for k,v in audit.items() if k not in ('traces','schema')}
    notable=[r for r in read(science['K2']['route_ledger'])['records'] if r['unresolved'] or r['native_ID']['alarm_route'] or r['evaluation_ID']['alarm_route']]
    summary=dict(science,accepted_base_commit='814ecf5497ec7c617810efce91480382a23e5854',signed_hashes=SIGNED,authorization_sha256=AUTH_SHA,
        environment=read(OUT/'environment.json'),
        frozen_models=[dict(actor_id=a['actor_id'],freeze=a['freeze'],cache_receipt=a['cache_receipt']) for a in read(OUT/'panel.json')['actors']],
        opening=read(OUT/'protocol/opening.json'),postrun_frozen_verification=proof,tests=test,access=compact_access,generalization_comparison=comparison,
        Track_A_complete=True,Track_A_status='COMPLETED_WITH_PRESERVED_EXPORT_FAILURES' if science['K2']['failed_export_routes'] else 'COMPLETED',
        all_planned_routes_accounted=True,notable_tail_routes=notable,Track_B_opened=False,Benchmark_unsealed=False,
        receipt_refs=dict(science=asset(OUT/'summary/science.json'),access=asset(OUT/args.audit),panel=asset(OUT/'panel.json'),
            source_registration=asset(OUT/'registration.json'),conversion_gate=asset(OUT/'conversion_gate.json'),runtime_protocol=asset(OUT/'runtime_protocol.json'),
            execution_plan=asset(OUT/'fit_execution_plan.json'),route_denominators=asset(OUT/'K2_denominator_ledger.json'),
            authorized_execution=asset(OUT/'downstream_execution_route_exception.json')))
    if (summary['K2']['completed_routes']!=summary['K2']['executable_routes'] or summary['K2']['completed_routes']+len(summary['K2']['failed_export_routes'])!=288
            or any(r['frames']!=r['expected_frames'] or r['motions']!=r['expected_motions'] for r in summary['S6'])):
        raise ValueError('complete_blind_denominator_required')
    dest=OUT/args.destination;payload=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(payload.encode())>=500000:raise ValueError('summary_above_500KB')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/(NAME+'.summary.json')).open('x') as f:f.write(payload)
    ref=asset(dest/(NAME+'.summary.json'))
    overall={r['arm']:r for r in science['K2']['clusters'] if r['source']=='all9' and r['family']=='rotation6'}
    position={r['arm']:r for r in science['K2']['clusters'] if r['source']=='all9' and r['family']=='position2'}
    complete=[r for r in science['K2']['clusters'] if r['source']=='all9' and r['family']=='all8']
    source_alarms=sum(r['ID']['alarm_frames'] for r in science['S6'])
    lines=['# KX2-A：9 位 K Held-Out 单次盲测','',
        '仅执行已签字授权的 Track A。两份 KX1/KX2 清单原字节未改，946 项冻结绑定在开盒前、K2 前与交付时校验；Han s003/s005/s007、Benchmark 留出任务行、Grouvel/LAAS 继续封存。这里的盲测指未用于相应 K/KX 开发选型；沿用协议对历史 Phase A 准入信息接触的披露，不声称此前从未接触过任何元数据。',
        '',f"完整认证分母：**9 人、{science['sources']['motions']:,} 动作、{science['sources']['frames']:,} 帧**；固定 18 个窗、144 路退化导出尝试。B/C 计划 **288 路**，实际完成 **{science['K2']['completed_routes']} 路**，另有 **{len(science['K2']['failed_export_routes'])} 路导出失败**原样保留。S6 校准仅用每人原定两动作，校准后模型不更新。无结果驱动换窗、删分母、重调参数或裁剪告警。",'',
        '原始整面板导出门禁为 FAIL：电视装配 S02 的 w016_primal 源动作仅 5.0333283 s，中点窗为 [0.01666415, 5.01666415] s；30 Hz PRIMAL 所需历史 [-0.05000252, -0.01666918] s 超出源支持。其余 143 路均通过保真与独立 native 编码门禁。用户随后明确授权仅运行这 143 路的 B/C，w016_primal 的 B/C 两路仍计入 288 总分母；原 FAIL 凭据和签字清单未改，没有移动窗口或补造上下文。',
        f"工程例外凭据：`config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json`，SHA-256 `{science['K2']['route_exception_authorization']['sha256']}`。电视装配 S02 每 Arm 的六旋转实际 11/12 路、全通道 15/16 路；以下统计均注明已运行分母，未运行两路不计为零误差或零告警。",'',
        f"九人六旋转通道的 F−R_K 位置 RMS（演员中位）为：B **{number(overall['B']['actor_median_metrics']['R_K']['position_mm']['rms'])} mm**，C **{number(overall['C']['actor_median_metrics']['R_K']['position_mm']['rms'])} mm**。C 在原生 / PCHIP 时钟分别有 **{overall['C']['native_ID']['alarm_routes']} / {overall['C']['evaluation_ID']['alarm_routes']}** 路 ≥10 kN 抽样告警。完整 S6 投影自身另有 **{source_alarms}** 帧告警，单独列账，不归零、不混入 C−R_K 误差。",'',
        f"**纯位置通道仍存在失败尾部。** C 的位置 RMS 演员中位为 {number(position['C']['actor_median_metrics']['R_K']['position_mm']['rms'])} mm，但 andy/5535 的 w002_motionlcm、w002_omnicontrol 两路出现 ≥10 kN 告警：原生峰值 **{kilonewtons(position['C']['native_ID']['peak_N'])} kN**，PCHIP 峰值 **{kilonewtons(position['C']['evaluation_ID']['peak_N'])} kN**。C 的 {position['C']['unresolved']} 个未收敛帧全部在该演员的纯位置通道；B 另有 25 个未收敛帧，均属 andy/9266。不能以演员中位误差低或进程退出成功，宣称全部盲测稳定通过。",'',
        '| 演员 | 动作 / 帧 | 未收敛 / 无观测 | 全帧收敛率 | 位置 RMS / P95 mm | 可观测旋转 RMS ° | 原生 FK max m / 核验帧 / 失败动作 | 断口复位 | ≥10 kN 帧 / 峰值 kN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in science['S6']:
        p=r['metrics']['pooled_position_mm'];rot=r['metrics']['pooled_relative_rotation_deg'];d=r['ID']
        lines.append(f"| {r['actor_id']} | {r['motions']} / {r['frames']:,} | {r['unresolved_frames']} / {r['no_observation_frames']} | {100*r['convergence_fraction_all']:.4f}% | {number(p['rms'])} / {number(p['p95'])} | {number(rot['rms'])} | {scientific(r['native_FK_max_m'])} / {r['native_FK_frames']} / {r['native_FK_failed_motions']} | {r['source_breaks']} | {d['alarm_frames']} / {kilonewtons(d['peak_N'])} |")
    lines+=['','收敛率主列保留全部原帧分母；收敛是冻结的投影梯度判定，不等同于达到 20 mm / 5° 诊断目标。目标未达帧数、观测有效分母、各断口原因、FK 实际核验帧数、ID 未定义/数值失败帧数均在摘要逐人列出。旋转仅统计独立可观测部分。',
        '', '| 基线 | 导出数 / 原生帧 / 时长 s | D−R_A 各路 RMS 中位 / 最大 mm | 单点最大 mm | codec max m |','|---|---:|---:|---:|---:|']
    for r in science['conversions']:
        lines.append(f"| {r['method']} | {r['routes']} / {r['frames']} / {number(r['native_duration_range_s'][0])}–{number(r['native_duration_range_s'][1])} | {number(r['route_RMS_median_mm'])} / {number(r['route_RMS_max_mm'])} | {number(r['point_error_max_mm'])} | {r['codec_position_max_m']:.3g} |")
    lines+=['','144 路尝试（143 成功、1 失败）的逐路凭据与独立 native FK 检查见外盘 `conversion_gate.json`，成功路执行前均通过冻结的 20 mm RMS 门禁。PRIMAL 为 17/18 路，其余基线均 18/18；失败不从计划分母消失。选窗只看认证 validation 动作的源时钟：字典序首两条满足 5 s 的不同动作取中点，未读取 Benchmark 窗索引。OmniControl 保留冻结 HumanML 编码的 T−1 语义，5 s 选窗对应 4.95 s 原生输出支持；按实际共同时间支持评分，不补帧。','',
        '| 源 / 通道 / Arm | 人 / 完成路 / 计划路 | F−R_K RMS mm | 根 / 踝 / 下肢 RMS mm | 站立足高 RMS / P95 mm | 收敛率 / 未收敛 / 原生帧 | 输入 >140° 帧 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in science['K2']['clusters']:
        k=r['actor_median_metrics']['R_K'];a=r['actor_median_metrics']['R_A'];h=a['standing_foot_height_mm']
        lines.append(f"| {r['source']} / {r['family']} / {r['arm']} | {r['actors']} / {r['routes']} / {r['expected_routes']} | {number(k['position_mm']['rms'])} | {number(k['root_mm']['rms'])} / {number(k['ankle_mm']['rms'])} / {number(k['lowerlimb_mm']['rms'])} | {number(h['rms'])} / {number(h['p95'])} | {100*r['converged']/r['native_frames']:.4f}% / {r['unresolved']} / {r['native_frames']} | {r['input_domain_warnings']} |")
    lines+=['','以上沿用 S7 的演员等权中位口径：先算每演员统计量，再取演员中位。位置及足高主表使用共同 PCHIP 评价时钟；足高为固定光学/运动学鞋底标记代理的 F−R_A，高度是内部 Y-up＝实验室 Z-up，不是真实足底压力或接触。andy/541 两窗没有满足冻结站立条件的有效样本，足高保留 N/A；足高统计的实际演员分母为总体 8/9、Andy 3/4、BVH 5/5，不补零，也不放宽站立规则。','',
        '| 演员 / 通道 | B F−R_K RMS mm | C F−R_K RMS mm | B / C 站立足高 RMS mm |','|---|---:|---:|---:|']
    for a in science['S6']:
        for fam in ('all8','rotation6','position2'):
            rr={r['arm']:r['metrics'] for r in science['K2']['actors'] if r['actor_id']==a['actor_id'] and r['family']==fam}
            lines.append(f"| {a['actor_id']} / {fam} | {number(rr['B']['R_K']['position_mm']['rms'])} | {number(rr['C']['R_K']['position_mm']['rms'])} | {number(rr['B']['R_A']['standing_foot_height_mm']['rms'])} / {number(rr['C']['R_A']['standing_foot_height_mm']['rms'])} |")
    lines+=['','| 源 / 通道 / Arm | 原生告警路 / 抽样告警帧 / 峰值 kN | PCHIP 告警路 / 抽样告警帧 / 峰值 kN | 原生 / PCHIP ID 样本 | 双时钟 FK max m |','|---|---:|---:|---:|---:|']
    for r in science['K2']['clusters']:
        d=r['native_ID'];e=r['evaluation_ID']
        lines.append(f"| {r['source']} / {r['family']} / {r['arm']} | {d['alarm_routes']} / {d['alarm_sample_frames']} / {kilonewtons(d['peak_N'])} | {e['alarm_routes']} / {e['alarm_sample_frames']} / {kilonewtons(e['peak_N'])} | {d['ID_samples']} / {e['ID_samples']} | {max(r['native_native_FK_max_m'],r['evaluation_native_FK_max_m']):.3g} |")
    lines+=['','| 尖刺路 / 演员 / Arm | 原生告警帧 / ID 样本 / 峰值 kN | PCHIP 告警帧 / ID 样本 / 峰值 kN | 原生角坐标最大跳变 ° |','|---|---:|---:|---:|']
    for r in notable:
        if not (r['native_ID']['alarm_route'] or r['evaluation_ID']['alarm_route']):continue
        d,e=r['native_ID'],r['evaluation_ID']
        lines.append(f"| {r['route']} / {r['actor_id']} / {r['arm']} | {d['alarm_sample_frames']} / {d['ID_samples']} / {kilonewtons(d['peak_N'])} | {e['alarm_sample_frames']} / {e['ID_samples']} / {kilonewtons(e['peak_N'])} | {number(d['max_jump_deg'])} |")
    lines+=['',f"K2 原生 FK 对照覆盖 {sum(r['native_frames'] for r in complete):,} 个原生帧及 {sum(r['evaluation_frames'] for r in complete):,} 个 PCHIP 评价帧；两个时钟的最大往返位置差均低于 1e-12 m。FK 全帧核验与下述 ID 抽样分母分别统计。",'',
        '上述原生角坐标跳变约 359.624° 是冻结坐标序列的数值记录，不等同于身体真实转过该角度；本轮没有修改角度分支、求导、PCHIP 或滤波来消除尖刺。输入 >140° 和目标 q >140° 均为 0，不能据此豁免这些时间连续性告警。',
        '', 'S6 残余审计扩展到全部源连续有效帧；S7 为冻结的每路 21 个均匀样本＋10 个最大尺度化加速度样本，两时钟分别计算。≥10 kN 与峰值沿用三个根部平移广义力分量的绝对最大值，不改成向量范数。未抽样的 S7 帧不声称无尖刺。该 K-only ID 探针保留重力但没有实测外力，不能解释为带金标外力的动力学闭合。告警峰值、未定义导数及失败均不裁剪；逐尾帧索引见 `summary/K2_tail_frames.json`。','',
        '| 队列 / Arm / 通道 | 人 / 路 | F−R_K 位置 RMS mm | 站立足高 RMS mm | 原生 / PCHIP 告警路 |','|---|---:|---:|---:|---:|']
    for r in comparison:lines.append(f"| {r['cohort']} `{r['accepted_commit']}` / {r['arm']} / {r['family']} | {r['actors']} / {r['routes']} | {number(r['F_minus_RK_position_RMS_mm'])} | {number(r['standing_foot_height_RMS_mm'])} | {r['clocks']['native']['alarms']} / {r['clocks']['evaluation']['alarms']} |")
    lines+=['','比较是固定协议下不同源/演员/动作的泛化对照，不是配对因果差分；S8 的 3.93 mm 指站立足高，不能混称 F−R_K 位置误差。完整有效观测分母与逐演员分拆保留在摘要。','',
        f"回归 **{test['unique_passed']}/{test['unique_passed']} 唯一 pytest**（原有 1,249＋新增 {test['new_passed']}）；仅 3 项 Han KX-test 继续跳过，不计通过。前端 **25/25**，2 项可选在线快照未运行。完整尝试 XML 按测试身份合并，重复通过不累计；测试输出、缓存、追踪及重产出全部在指定外盘。新增的 BVH 包来源检查曾受历史测试修改同一解释器 sys.path/sys.modules 影响；改为与生产相同环境的受守卫独立子进程检查后单独复测，原失败 XML 保留。",'',
        f"访问验收：**{audit['trace_count']} 份**已闭合 `strace -f -s 4096 -yy`，含失败的工程启动尝试；封存访问 {audit['sealed_payload_accesses']}、主树违规 {audit['main_tree_scope_violations']}、计算/回归输出根外写入 {audit['outside_output_writes']}、拟合进程非 D 数组读取 {audit['fit_reference_reads']}、路径截断 {audit['actual_path_truncations']}、未闭合调用 {audit['unresolved_syscalls']}。原始读取允许范围仅已授权 9 位演员及既有获准回归夹具。源码编辑与 Git 提交为本轮授权开发操作，未写主树 WIP。",'',
        '原 S6/S7 科学代码和超参字节保持不变；新入口仅替换演员授权/目标凭据与输出目录。冻结函数使用同一个 Python code object；B/C 模型与七哈希身份在运行时逐项核查。架构测试仅追加非冻结的 kx2a 命名空间许可，不改变科学断言。初次启动的 OpenSim 版本字符串格式检查及一次相对脚本路径错误保留原日志。5 个 BVH 初次入口在解码器导入时被同名 CLI 遮蔽，均在首条源解析及任何模型校准求解之前停止；仅设置 PYTHONSAFEPATH=1 恢复 utils 包的优先级，保留全部失败日志。4 位 Andy 数值计算未重跑，BVH 校准仍每人执行一次；修正后全量回归另目录重跑，重复通过不累计。没有盲测反馈调参。','',
        f"授权 SHA-256：`{AUTH_SHA}`。全链清单：`{SIGNED['kx1_full_chain_freeze_manifest_v1.json']}`；盲测协议：`{SIGNED['kx2_blind_unsealing_protocol_v1.json']}`。",'',
        '**最终状态：Track A 已执行；Track B 尚未开盒，Benchmark/Grouvel/LAAS 继续封存。`force_eligible=false`、`X_qualified=false`，不升级其他资格。**','']
    (dest/(NAME+'.md')).write_text('\n'.join(lines))
    print(json.dumps(dict(summary=ref,report=asset(dest/(NAME+'.md')),tests=test['unique_passed']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
