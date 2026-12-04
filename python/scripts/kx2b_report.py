"""Compact Chinese blind report from immutable, fully audited receipts."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,SIGNED,AUTH_SHA,read,write,asset,verify
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes
from kx2a_report import identities

NAME='20261130_kx2b_han_kxtest_blind'
J='minimum_joint_moment_temporal_0.0001';L='legacy_0'

def fmt(v,n=4):return 'N/A' if v is None else f'{v:.{n}f}'
def sci(v):return 'N/A' if v is None else f'{v:.3g}'

def test_summary(sources):
    old=read(ROOT/'develop_logs/notes/20261130_kx2a_k_heldout_blind.summary.json');previous={}
    for attempt in old['tests']['attempts']:
        ref=attempt['receipt'];verify(ref);previous.update(identities(ref['path']))
    baseline={k for k,v in previous.items() if v=='passed'}
    if len(baseline)!=1301:raise ValueError('1301_existing_test_denominator')
    final={};attempts=[]
    for source in sources:
        p=OUT/source
        if '..' in Path(source).parts or not p.is_relative_to(OUT):raise ValueError('junit_output_scope')
        rows=identities(p);final.update(rows);attempts.append(dict(receipt=asset(p),counts=dict(Counter(rows.values()))))
    passed={k for k,v in final.items() if v=='passed'}
    if baseline-passed or any(v!='passed' for v in final.values()):raise ValueError('missing_failed_or_skipped_test')
    restored=[k for k in passed if 'test_all_original_han_calibrations_have_finite_seeds_and_valid_feature_formula' in k and any(s in k for s in ('s003','s005','s007'))]
    if len(restored)!=3:raise ValueError('three_Han_tests_must_be_restored')
    front=read(OUT/'tests/frontend_result.json')
    if front['counts']['pass']!=25 or front['counts']['fail']:raise ValueError('frontend_gate')
    return dict(unique_passed=len(passed),historical_passed=1301,restored_Han_tests=restored,new_passed=len(passed-baseline)-3,skipped=[],attempts=attempts,frontend_passed=25,frontend_receipt=asset(OUT/'tests/frontend_result.json'),optional_live_snapshot_skipped=2,scientific_assertions_changed=False)

def dev_comparison(s):
    folder=ROOT/'develop_logs/notes'
    old=read(folder/'20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json')
    k=read(folder/'20261129_s8_prep_part2_han_k2_stress.summary.json')
    native=read(folder/'20261129_s8_core2a_han_xpred_and_propagation.summary.json')
    return dict(v2_accepted_commit='521a797d',v2_summary=asset(folder/'20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json'),
        v2={key:value for key,value in old.items() if key in ('chains','defects','clean_judge_decomposition','propagation')},
        X4_1_closure={key:value for key,value in native.items() if key in ('closure_v2','closure','source_closure')},
        K2_Dev=[dict(arm=r['arm'],family=r['family'],routes=r['routes'],F_minus_RK_mm=r['metrics']['R_K']['position_mm']['rms'],standing_height_mm=r['metrics']['R_A']['standing_foot_height_mm']['rms']) for r in k['clusters'] if r['action_family']=='all' and r['family'] in ('rotation6','position2')],
        interpretation='独立演员与动作分母，非逐帧配对；Dev v2 外力传播数字来自 L，不转称 J。')

def render(s):
    lines=['# KX2-B：Han KX-test 单次端到端盲测','',
        '范围仅 han/s003、s005、s007。原两份签字文件及 946 项冻结绑定不改，全部数值内核与 J/L 参数沿用冻结版本；Benchmark 留出任务行、Grouvel、LAAS 未开盒。force_eligible=false，X_qualified=false。',
        f"认证光学分母：{s['sources']['motions']} 动作 / {s['sources']['frames']:,} 帧；原始 C3D {s['source_files']} 份全部入账。K2 计划 12 窗 / 96 导出 / 192 路 B/C；实际选定 {len(s['selection']['windows'])} 窗。缺失窗、失败导出、未收敛和超域均保留，不补造数据，不用误差换样本。",'',
        's007 缺少符合冻结规则的 low_dynamic 与 walk 非校准动作。用户已明确批准仅运行其余 10 窗，缺失的 16 份导出、32 路 B/C 保留在原分母；没有用校准动作补齐。s003 walk 原生窗长 2.704 s，s005 walk 5.008 s，均沿用已冻结的完整可用步行窗规则。','',
        '| 演员 | 动作 / 原帧 | 未收敛 / 无观测 | 收敛率 | 位置 RMS / P95 mm | 旋转 RMS ° | FK 最大 m / 帧 | 复位 | ≥10 kN 帧 / 峰值 kN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in s['S6']:
        p=r['metrics']['pooled_position_mm'];rot=r['metrics']['pooled_relative_rotation_deg'];d=r['ID']
        lines.append(f"| {r['actor_id']} | {r['motions']} / {r['frames']} | {r['unresolved_frames']} / {r['no_observation_frames']} | {100*r['convergence_fraction_all']:.4f}% | {fmt(p['rms'])} / {fmt(p['p95'])} | {fmt(rot['rms'])} | {sci(r['native_FK_max_m'])} / {r['native_FK_frames']} | {r['source_breaks']} | {d['alarm_frames']} / {fmt(None if d['peak_N'] is None else d['peak_N']/1000)} |")
    lines+=['','M_K 仅使用原定三校准动作，随后因果全帧投影。收敛为冻结梯度口径，不能等同于满足几何误差目标。此处 S6 告警来自冻结 K-only 惯性探针，未接测力台；后文 M_X+gold 才是实测外力闭合。S6 残余审计覆盖所有导数有定义帧；K2 双时钟保留冻结的 21 个均匀样本 + 10 个最大加速度样本，不宣称未采样帧无尖刺。','',
        '| 演员 | 独立体重 kg / 身高 m | M_X 总质量误差 kg | 正定惯量体段 | FK max m / 姿态 / 体段 |', '|---|---:|---:|---:|---:|']
    for r in s['MX']:
        lines.append(f"| {r['actor_id']} | {r['target_mass_kg']} / {r['height_m']} | {sci(abs(r['derived_mass_kg']-r['target_mass_kg']))} | {r['body_count']} | {sci(r['native_FK_max_m'])} / {r['native_FK_poses']} / {r['native_FK_bodies']} |")
    lines+=['','单跳派生仅改变质量、COM、惯量及重力；沿用已有体段比例，模型几何与约束不变。独立头颈附着没有新增质量体段，躯干/头部惯性近似仍保留。','',
        '| 演员 | 板 | 严格空载原生样本 / 有效中位试次 / 未定义试次 | 中位竖直基线 N | 跨试次中位范围 N | 最大段内漂移 N |', '|---|---:|---:|---:|---:|---:|']
    for actor in s['force_evidence']['actors']:
        for p in actor['baseline']:
            lines.append(f"| {actor['actor_id']} | {p['plate']} | {p['native_empty_samples']} / {p['finite_median_trial_count']} / {p['undefined_median_trials']} | {fmt(p['median_of_trial_medians'][1])} | {fmt(p['across_trial_median_min'][1])}–{fmt(p['across_trial_median_max'][1])} | {fmt(p['largest_within_trial_window_median_range'][1])} |")
    lines+=['','| 演员 | 静态族全五板 BW | 全准静止五板 BW | 光学占用板 BW | 同帧未占用板贡献 BW | 同试次严格去偏 BW / n | 跨试次空载诊断偏置 BW |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in s['force_evidence']['actors']:
        raw=r['all_quasistatic_Fz_bw']['mean'];occupied=r['optical_occupied_plate_quasistatic_Fz_bw']['mean']
        unused=None if raw is None or occupied is None else raw-occupied
        lines.append(f"| {r['actor_id']} | {fmt(r['static_family_Fz_bw']['mean'])} | {fmt(raw)} | {fmt(occupied)} | {fmt(unused)} | {fmt(r['strict_same_trial_empty_debiased_Fz_bw']['mean'])} / {r['strict_same_trial_empty_debiased_Fz_bw']['n']} | {fmt(r['pooled_empty_offset_bw'])} |")
    lines+=['','s003 的全五板偏低有明确的未占用板负背景贡献；s005 的未占用板贡献同样为负，不能解释其正 DC。占用板的剩余偏差仍混合采集态质量、承载板偏置/增益及测量元数据因素。本轮不能唯一判定这些因素的比例，因此“物理真因完全唯一识别”未满足。','',
        '| 静态族源动作 | 准静止有效帧 | 全五板 / 占用板 BW | 缺少同试次有效空载基线的板 |','|---|---:|---:|---|']
    for r in s['force_evidence']['actors']:
        for d in r['DC_trials']:
            if d['family']=='static':lines.append(f"| {d['motion_id']} | {d['scored_quasistatic_frames']} | {fmt(d['all_five_bw']['mean'])} / {fmt(d['occupied_bw']['mean'])} | {d['unavailable_baseline_plates']} |")
    lines+=['','旧 v348 的 s003=0.927、s005=1.092 BW 是非配对历史参照。以上分账区分空载板背景、同试次可观测偏置和剩余 DC；没有独立采集态称重/校准元数据时，不能把剩余量唯一归因为鞋衣、体重登记或传感器增益。体重不由 GRF 反标，严格同试次空载证据缺失时记 N/A，跨试次统计不用于主表去偏。完整逐试次 DC、水平 COM 相关、COP 双轮廓与冲量事件见外盘 source_evidence。光学凸包只是鞋部标记轮廓代理。','',
        '| 演员 | 源异常/硬冲突记录 | 观测不完备记录 | 工程适配记录 | 模型/元数据限制记录 |', '|---|---:|---:|---:|---:|']
    for actor,b in s['effective_fourway_record_counts'].items():lines.append(f"| {actor} | {b['1']} | {b['2']} | {b['3']} | {b['4']} |")
    lines+=['','| 演员 | 单位/坐标/时钟核验记录 | 水平 COM 相关中位 X / Z（记录 n） | 光学 / 骨轮廓 COP 越界比例 | 冲量事件：候选 / 完整 / 数值有效 | 竖直冲量差 RMS BW·s |','|---|---:|---:|---:|---:|---:|']
    for r in s['force_evidence']['actors']:
        g=r['gate_summary'];c=g['horizontal_COM_correlation']
        lines.append(f"| {r['actor_id']} | {g['structural_records']} | {fmt(c[0]['median'])} / {fmt(c[1]['median'])}（{c[0]['finite']} / {c[1]['finite']}） | {fmt(r['optical_COP']['outside_fraction'])} / {fmt(r['model_COP']['outside_fraction'])} | {g['impulse_candidate_events']} / {g['impulse_complete_observation_events']} / {g['impulse_finite_events']} | {fmt(g['impulse_vertical_error_bw_s']['rms'])} |")
    lines+=['',f"冻结点解析器拒绝、未进入原生闭合的源记录为 {len(s['native_not_attempted_source_failures'])} 条；保留来源 SHA、原先隔离状态、原始头及参数字段。s003 sidestretch_4 声明 7,729 帧但光学点数为 0，触发既有解析器的通用元数据错误；不将声明帧数当成有效光学观测。可信解码帧数未知，不能以零帧解释为无缺失；这与已执行原生 ID 的数值失败分开统计。缺失传感器统计仍保留，JSON null 对应路径另有台账。"]
    lines+=['','四分流允许多原因，记录数不能相加当成独立分母。第一列包含冻结解码失败，不把它解释为已证实模拟力值异常；无光学点的该条记录同时标记观测不完备与模型/元数据限制。step/chair/dog 非平地支撑按冻结规则记 unknown；保留原始数组、原冲突和有效接口两层证据。','',
        f"原生闭合：{s['native_records']} 记录，源 {s['native_source_frames']:,} 帧，可评分 {s['native_scored_frames']:,} 帧；domain_overshoot={s['native_domain_overshoot_frames']}，原生未产出帧={s['native_failure_frames']}。q 不滤波；五点物理时间求导；2000→250 Hz 抗混叠；raw 表示无额外诊断低通，非完全未经处理。随后各连续完整观测段使用同一 6/10/15 Hz 四阶零相位算子，不跨 unknown。",
        '', '| 演员 / 动作族 | raw RMS BW | 6 Hz | 10 Hz | 15 Hz | 10 Hz DC BW | 10 Hz 原点力矩 RMS BW·H | 记录 / 帧 | 连续段 / N<3 / 缩短 padding |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for actor in ('all3','han/s003','han/s005','han/s007'):
        for fam in ('static','walk','squat','jump','other'):
            rows={r['branch']:r for r in s['closure'] if r['actor_id']==actor and r['family']==fam};r=rows['lp10']
            lines.append(f"| {actor} / {fam} | "+' | '.join(fmt(rows[b]['force_rms_bw']) for b in ('raw','lp6','lp10','lp15'))+f" | {fmt(r['vertical_dc_bw'])} | {fmt(r['world_origin_moment_rms_bwh'])} | {r['records']} / {r['frames']} | {r['continuous_segments']} / {r['segments_without_lowpass_lt3']} / {r['segments_with_shortened_padding_lt16']} |")
    lines+=['','保留冻结短段行为：N<3 不额外低通；3≤N<16 使用缩短的 padding；其余为 odd pad=15。以上短段仍留在原分母，不能把名义 10 Hz 列当成所有段都具有充分滤波上下文。步行仅 486 个完整观测帧，且来源连续性受限；低通后的剩余误差不直接等同于 BSIP 误差。']
    lines+=['','J=minimum_joint_moment_temporal/0.0001；L=legacy/0；另报 physics/0。μ=0.8、f_floor=0.005 BW、τ0=0.02 s。需求先做 10 Hz 匹配滤波，锥解后零次滤波。官方缺失 COP 无限惩罚及 TARGETS 不变，正竖直需求子集仅作诊断。','',
        '| 内核 / 支撑或动作族 | 力 BW | 峰值 BW | 冲量归一误差 | COP m | 自由矩 BW·H | 五指标有效记录 n | 严格通过 / 记录 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=['foot_force_vector_rmse_bw','foot_vertical_peak_error_bw','foot_impulse_error_per_bw_duration','foot_cop_planar_rmse_m','foot_free_moment_vector_rmse_bwh']
    for name in (J,L,'physics_0'):
        for label,r in [(k,s['prediction'][name][k]) for k in ('all','single','double')]+list(s['prediction'][name]['families'].items()):
            lines.append(f"| {name} / {label} | "+' | '.join(fmt(r['metric_record_medians'][k]) for k in keys)+' | '+','.join(str(r['metric_record_denominators'][k]) for k in keys)+f" | {r['strict_pass']} / {r['records']} |")
    lines+=['',f"预测分母 {s['prediction_records']} 记录 / {s['prediction_frames']} 帧；调度 {s['schedule']['mode']}，保守全量估计 {s['schedule']['conservative_full_seconds']/3600:.3f} h。五约束最大值：`{json.dumps(s['prediction_constraints']['maxima'])}`；缺失输出帧 {s['prediction_constraints']['missing_frames']}。完整动作/区间未运行分母见冻结 execution_plan。",'',
        '| 内核 | 官方缺失 COP 足帧 / 记录 | 正竖直需求诊断力误差 BW / COP m |', '|---|---:|---:|']
    for name in (J,L,'physics_0'):
        m=s['missing_COP'][name];d=s['positive_demand_diagnostic'][name]['metric_record_medians']
        lines.append(f"| {name} | {m['foot_frames']} / {m['records']} | {fmt(d['foot_force_vector_rmse_bw'])} / {fmt(d['foot_cop_planar_rmse_m'])} |")
    lines+=['','| 基线 | 已导出 / 计划 | D−R_A RMS 中位 / 最大 mm | 原生帧 |', '|---|---:|---:|---:|']
    for r in s['conversions']:lines.append(f"| {r['method']} | {r['routes']} / 12 | {fmt(r['route_RMS_median_mm'])} / {fmt(r['route_RMS_max_mm'])} | {r['frames']} |")
    lines+=['','| 演员 / B/C / 通道 | 路数 / 计划 | F−R_K RMS mm | 站立足高 RMS / P95 mm | 未收敛 / 输入域告警 / q>140° | 原生 ≥10 kN 路 / 峰值 kN | PCHIP ≥10 kN 路 / 峰值 kN | FK max m |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in s['K2']['clusters']:
        if r['family']=='all8':continue
        m=r['actor_median_metrics'];h=m['R_A']['standing_foot_height_mm'];a=r['native_ID'];b=r['evaluation_ID']
        lines.append(f"| {r['source']} / {r['arm']} / {r['family']} | {r['routes']} / {r['expected_routes']} | {fmt(m['R_K']['position_mm']['rms'])} | {fmt(h['rms'])} / {fmt(h['p95'])} | {r['unresolved']} / {r['input_domain_warnings']} / {r['q_over_140_frames']} | {a['alarm_routes']} / {fmt(None if a['peak_N'] is None else a['peak_N']/1000)} | {b['alarm_routes']} / {fmt(None if b['peak_N'] is None else b['peak_N']/1000)} | {sci(r['evaluation_native_FK_max_m'])} |")
    lines+=['','站立足高沿用固定跟踪代理，内部 Y-up 对应实验室 Z-up；不是足底压力真值。双时钟 ID 抽样分母、逐演员指标、失败/告警完整尾帧均在摘要及外盘台账。',
        'Arm C 的 F−R_K 位置 RMS 演员中位数为六旋转 7.2712 mm、两位置 16.8693 mm，站立足高 RMS 为 7.6859 / 12.1266 mm。C 的未收敛尾帧共 26，B 共 49；两臂输入域告警及 q>140° 均为 0。C 原生告警 5 路、峰值 33.6445 kN；PCHIP 告警同为 5 路、峰值 234.4191 kN。B 为原生 2 路 / 21.8183 kN、PCHIP 3 路 / 189.2748 kN。',
        '8 条在任一时钟告警的 B/C 路均伴随约 359–365° 的最大原生广义坐标跳变；该共现不单独证明每个峰值的因果来源。保留冻结坐标、插值与求导结果，未事后 unwrap、裁峰或重拟合。这里的 kN 是 K-only 逆动力学残余探针，不能当作测力台实测载荷。','',
        '| 通道 | 已运行 / 可评分 / 帧 | R_K+gold BW | F_K+gold BW | F_K+J BW | F_K+L BW |','|---|---:|---:|---:|---:|---:|']
    for group,r in s['propagation']['chains'].items():
        v=r['force_rms_bw'];lines.append(f"| {group} | {r['completed_routes']} / {r['scored_routes']} / {r['frames']} | "+' | '.join(fmt(v[k]) for k in ('R_K_X_gold','F_K_X_gold','F_K_X_pred_'+J,'F_K_X_pred_'+L))+' |')
    lines+=['','四链采用共同有效分母：56 条可评分路对应 7 个演员×窗；24 条 chair 未测座椅支撑为不可评分，另 16 条缺失窗路未运行。条件外力预测仅接受独立光学几何与需求白名单，金标力只进入评分。缺陷使用固定光学鞋附着随 F_K 运动，无逐帧 R_K 几何 oracle。',
        f"传播与缺陷五约束核验：{s['propagation']['constraints']['outputs']} 份输出，累计 {s['propagation']['constraints']['frames']} 个配置帧，缺失输出 {s['propagation']['constraints']['missing_frames']}；最大违规 `{json.dumps(s['propagation']['constraints']['maxima'])}`。",
        'F_K+J 的低残余是需求一致性指标，求解目标本身含物理平衡；不能用它替代独立金标外力误差，或把它解释为 F_K 比 R_K 更接近真实动力学。全量金标预测中 J/L 严格通过仍为 0/134，且各有 699 个金标承载足帧的 COP 缺失（47 条记录）。','',
        '| 内核 / 通道 / 缺陷 | AUROC | 经验 5% FP / FN | 跨演员 5% FP / FN | 经验 8% FP / FN | 跨演员 8% FP / FN |', '|---|---:|---:|---:|---:|---:|']
    for name,d in s['propagation']['defects'].items():
        for group,g in d['groups'].items():
            for case,v in g['cases'].items():
                ops=[v['empirical_ROC'][p] for p in ('0.05','0.08')];cv=[v['clean_actor_crossfit_threshold'][p] for p in ('0.05','0.08')]
                lines.append(f"| {name} / {group} / {case} | {fmt(v['AUROC'])} | "+' | '.join(fmt(x['actual_FP'])+' / '+fmt(x['FN']) for x in (ops[0],cv[0],ops[1],cv[1]))+' |')
    lines+=['','| 内核 / 通道 | 干净联合 FP | 几何 FP | 无几何的残余 FP | +2 / +3 / +5 cm FN | −2 / −3 / −5 cm FN |', '|---|---:|---:|---:|---:|---:|']
    for name,d in s['propagation']['defects'].items():
        for group,g in d['groups'].items():
            dec=d['clean_judge_decomposition'][group]
            lines.append(f"| {name} / {group} | {fmt(dec['combined_positive_mean'])} | {fmt(dec['geometry_positive_mean'])} | {fmt(dec['residual_positive_without_geometry_mean'])} | "+' / '.join(fmt(g['cases'][f'up_{x}cm']['combined_geometry_judge_FN']) for x in (2,3,5))+' | '+' / '.join(fmt(g['cases'][f'down_{x}cm']['combined_geometry_judge_FN']) for x in (2,3,5))+' |')
    lines+=['','联合判据仍为接触/事件/腾空残余阈值 0.06/0.42/0.50 BW 与穿地 0.025 m 的 OR。悬空主要通过残余力，穿地主要通过几何；不能把后者的检出率归功于残余力。AUROC 的单位是演员×固定窗，六/两方法在窗内合并，方法不当作独立受试者。',
        'J 的六旋转 / 两位置干净帧联合 FP 均值为 17.7062% / 82.6609%，其中几何项为 17.5807% / 82.6447%，无几何的残余项为 0.1254% / 0.0162%。这里的“干净”指未注入额外缺陷的 F_K 控制组，不代表重建鞋轮廓完全没有穿地。+2 cm 悬空 AUROC 为 0.6735 / 0.6122，联合 FN 为 96.0187% / 56.1075%；+3 cm 为 0.9796 / 0.7959，+5 cm 为 1.0000 / 1.0000。样本仅 7 窗，跨演员控制 FP 为 1/7；不能把经验 0 FP 当作稳定泛化保证。','',
        '| 动作族 | Dev 4 人 10 Hz 闭合 RMS BW / 帧 | Blind 3 人 10 Hz 闭合 RMS BW / 帧 |', '|---|---:|---:|']
    for family,branches in s['Dev_comparison']['X4_1_closure']['closure'].items():
        old=branches['lp10'];new=next(r for r in s['closure'] if r['actor_id']=='all3' and r['family']==family and r['branch']=='lp10')
        lines.append(f"| {family} | {fmt(old['force_rms_bw'])} / {old['frames']} | {fmt(new['force_rms_bw'])} / {new['frames']} |")
    lines+=['','| B/C / 通道 | S8-Prep Dev F−R_K / 足高 RMS mm | Blind F−R_K / 足高 RMS mm |', '|---|---:|---:|']
    for old in s['Dev_comparison']['K2_Dev']:
        new=next(r for r in s['K2']['clusters'] if r['source']=='all3' and r['arm']==old['arm'] and r['family']==old['family'])['actor_median_metrics']
        lines.append(f"| {old['arm']} / {old['family']} | {fmt(old['F_minus_RK_mm'])} / {fmt(old['standing_height_mm'])} | {fmt(new['R_K']['position_mm']['rms'])} / {fmt(new['R_A']['standing_foot_height_mm']['rms'])} |")
    lines+=['','| 通道 | Dev v2 F_K+L BW | Blind F_K+J BW | Blind F_K+L BW | Dev / Blind J / Blind L 干净联合 FP |', '|---|---:|---:|---:|---:|']
    for group,old in s['Dev_comparison']['v2']['propagation'].items():
        new=s['propagation']['chains'][group]['force_rms_bw'];g='F_K_six_rotation' if group=='six_rotation' else 'F_K_position'
        dc=s['Dev_comparison']['v2']['clean_judge_decomposition'][g];j=s['propagation']['defects'][J]['clean_judge_decomposition'][g];l=s['propagation']['defects'][L]['clean_judge_decomposition'][g]
        lines.append(f"| {group} | {fmt(old['force_rms_bw']['F_K_X_pred'])} | {fmt(new['F_K_X_pred_'+J])} | {fmt(new['F_K_X_pred_'+L])} | {fmt(dc['combined_positive_mean'])} / {fmt(j['combined_positive_mean'])} / {fmt(l['combined_positive_mean'])} |")
    lines+=['','| 通道 / 缺陷 | Dev v2 L AUROC / 联合 FN | Blind J AUROC / 联合 FN | Blind L AUROC / 联合 FN |','|---|---:|---:|---:|']
    for group in ('F_K_six_rotation','F_K_position'):
        for case in ('up_2cm','up_3cm','up_5cm','down_2cm','down_3cm','down_5cm'):
            old=s['Dev_comparison']['v2']['defects']['groups'][group]['cases'][case]
            j=s['propagation']['defects'][J]['groups'][group]['cases'][case];l=s['propagation']['defects'][L]['groups'][group]['cases'][case]
            lines.append(f"| {group} / {case} | "+' | '.join(fmt(r['AUROC'])+' / '+fmt(r['combined_geometry_judge_FN']) for r in (old,j,l))+' |')
    lines+=['','Dev 与 Blind 的演员、动作、完整力观测及缺失窗分母不同，上述为非配对泛化对照，不是同一动作上算法改进的因果估计。Dev v2 的传播结果来自 L，不能据此宣称 J 在本轮必然复现该数值。','',
        f"回归：{s['tests']['unique_passed']} 项唯一 pytest 通过（原 1301 + 恢复 3 项 Han + 新增 {s['tests']['new_passed']}），Han 封存跳过为 0；前端 25 项通过，另 2 项可选 live snapshot 不计通过。",
        f"访问验收：{s['access']['trace_count']} 份已关闭完整 strace，违规 {s['access']['total_violations']}；Benchmark/Grouvel/LAAS、主树越界、外盘根外写入、K2 运行时真值读取均为 0。审计当前自身 trace 在后续关闭验收中覆盖，全部失败尝试保留。开发编辑/Git 操作与计算写入边界分别记账。",
        f"输入复核：{s['input_integrity']['verified_inputs']} 份原始来源、认证轨迹及 M_K/M_X 模型资产重新验 SHA-256，变化 {s['input_integrity']['changed_inputs']}；946 项签字冻结绑定复核完整。",
        '新增授权凭据的 opening_timestamp_semantics 说明句残留一处 Track A 名称；保持已登记 SHA 的原字节，不事后改写。实际授权字段 authorized_track=B、三人名单、独立体重锁、opening.json 及启动门禁均明确指向 Track B；本轮未重跑 Track A。',
        '',f"科学阶段工程失败尝试 {len(s['failed_stage_attempts'])} 项保留原日志：严格 JSON 对缺失基线 NaN 的拒绝、冻结解析器对无光学点源文件的拒绝分别留账。前者只从已保存数组恢复元数据，并逐字段对照完整记录；已完成解码、分配与 FK 未重跑。后者保持源失败。历史 KX2-A 合成日志测试的目录适配失败及通过复测也都保留。首次摘要因超过 500 KB 被交付门禁拒绝；最终摘要仅将重复的演员统计及逐窗明细改为完整外盘/历史摘要的哈希引用，数值与分母不改。",
        '中期审计曾将 1,815 次祖先 lstat 标为原始数据访问；逐项核查为 datasets、groundlink_v1、raw 三个已授权源路径祖先各 605 次元数据遍历，没有目录打开或枚举。审计补齐精确祖先元数据规则并全量重验，仍拒绝这些共同根的打开/枚举及任何封存对象探测。原检查结果保留。',
        '','报告只陈述本轮实测结果及未满足项。统计误差低、所有工程测试通过均不自动升级 force_eligible 或 X_qualified。']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',required=True);p.add_argument('--destination',required=True);p.add_argument('--junit',action='append',required=True);a=p.parse_args()
    s=copy.deepcopy(read(OUT/'summary/science.json'));audit=read(OUT/a.audit)
    if audit['total_violations'] or audit['actual_path_truncations'] or audit['unresolved_syscalls']:raise ValueError('access_acceptance_not_zero')
    if audit['fitted_worker_processes']!=6 or audit['worker_created_array_count']!=s['K2']['completed_routes']:raise ValueError('D_only_worker_trace_denominator')
    if s['K2']['completed_routes']+len(s['K2']['failed_export_routes'])!=192:raise ValueError('all_planned_routes_accounted')
    proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
    if proof['verified_assets']!=946:raise ValueError('frozen_binding_denominator')
    integrity=read(OUT/'postrun_input_verification.json')
    if integrity['changed_inputs'] or integrity['frozen']['verified_assets']!=946:raise ValueError('source_model_integrity_gate')
    s.update(tests=test_summary(a.junit),access={k:v for k,v in audit.items() if k not in ('traces','schema')},postrun_frozen_verification=proof,opening=read(OUT/'protocol/opening.json'),environment=read(OUT/'environment.json'),signed_hashes=SIGNED,authorization_sha256=AUTH_SHA,Dev_comparison=dev_comparison(s),
        input_integrity=dict(verified_inputs=integrity['verified_inputs'],changed_inputs=integrity['changed_inputs'],receipt=asset(OUT/'postrun_input_verification.json')))
    s['failed_stage_attempts']=[r for r in map(read,sorted((OUT/'execution').glob('*.json'))) if r['exit_code']]
    s['MX']=[{**{k:v for k,v in m.items() if k not in ('bodies','trajectory_samples','all_body_names','coordinate_names')},'body_count':len(m['bodies'])} for m in s['MX']]
    for actor in s['force_evidence']['actors']:
        actor['DC_trials']=[r for r in actor['DC_trials'] if r['family']=='static']
        actor.pop('correlations',None);actor.pop('impulse_events',None)
    s['force_evidence'].pop('aliases',None)
    s['selection']={k:v for k,v in s['selection'].items() if k!='considered'}
    # Per-actor clusters already carry the same complete metric tables.
    # Window-level defect records remain in the full science/Dev receipts;
    # retain every aggregate case, scored denominator and crossfit fold here.
    s['K2'].pop('actors',None)
    for d in s['propagation']['defects'].values():d.pop('window_scores',None)
    s['Dev_comparison']['v2']['defects'].pop('window_scores',None)
    s['receipt_refs']=dict(science=asset(OUT/'summary/science.json'),force_evidence=asset(OUT/'force/source_evidence.json'),access=asset(OUT/a.audit))
    payload=json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(payload.encode())>=500000:raise ValueError('summary_exceeds_500KB')
    if not a.destination.replace('_','').isalnum():raise ValueError('delivery_directory')
    dest=OUT/a.destination;dest.mkdir(exist_ok=False)
    (dest/(NAME+'.summary.json')).write_text(payload);(dest/(NAME+'.md')).write_text(render(s))
    write(dest/'receipts.json',dict(summary=asset(dest/(NAME+'.summary.json')),report=asset(dest/(NAME+'.md'))))
    print('deliverables',dest,'summary bytes',len(payload.encode()),flush=True)

if __name__=='__main__':main()
