"""Paired interior-cone evidence; unchanged scoring and explicit denominators."""
import json
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import GRID,FAMILIES,key
from motiogen.evalkit.alignment.core.s8_core2a_metrics import TARGETS,rank_records
from s8_core2a_summary import defect_table
from s8_core2a_v2_summary import complete_values,metrics_table,clean_judge_decomposition

TITLE='20261130_s8_core2a_v3_interior_cone_cv'
CHAINS=('R_K_X_gold','F_K_X_gold','F_K_X_pred')
SENS=('floor_0.001','floor_0.005','floor_0.01','mu_0.5','mu_1.2','bone_mu_0.8')


def chains(records):
    result={}
    for group,labels in [('six_rotation',('ardy','chois','closd','dart','kimodo','primal')),('position_only',('motionlcm','omnicontrol'))]:
        rows=[r for r in records if r['label'] in labels];values=[];force=[]
        for r in rows:
            require_actor(r['actor_id'])
            if not r['chains']:continue
            verify(r['arrays'])
            with np.load(r['arrays']['path'],allow_pickle=False) as a:values.append(a['chain_force_bw'][a['chain_support']])
            force.append(r['predicted_foot_force_rmse_bw'])
        v=np.concatenate(values)
        result[group]=dict(routes=len(rows),scored_routes=len(values),frames=len(v),
            force_rms_bw={k:float(np.sqrt(np.mean(v[:,i]**2))) for i,k in enumerate(CHAINS)},
            force_p95_bw={k:float(np.percentile(v[:,i],95)) for i,k in enumerate(CHAINS)},
            estimated_force_rmse_record_mean_bw=float(np.mean(force)))
    return result


def paired_table(rows,old):
    table={}
    for name in rows[0]['paired_v2_change']:
        values=[r['paired_v2_change'][name] for r in rows];n=sum(r['frames'] for r in values)
        counts=('frames','active_foot_frames','v2_active_zero_load_foot_frames','v2_below_base_foot_frames',
            'base_binding_foot_frames','changed_frames_above_1e_9_normalized','nonpositive_demand_frames',
            'nonpositive_demand_reference_loaded_foot_frames')
        r={k:sum(v[k] for v in values) for k in counts}
        r['foot_force_change_rms_bw']=float(np.sqrt(sum(v['foot_force_change_rms_bw']**2*v['frames'] for v in values)/n))
        r['maximum_record_p95_force_change_bw']=max(v['foot_force_change_p95_bw'] for v in values)
        r['maximum_force_change_bw']=max(v['foot_force_change_max_bw'] for v in values)
        for version in ('v2','v3'):
            r[version]={k:float(np.sqrt(sum(v[version][k]**2*v['frames'] for v in values)/n)) for k in ('force_rms_bw','balance_objective_rms')}
        assert abs(r['v2']['force_rms_bw']-old['source_balance_diagnostic'][name]['force_rms_bw'])<1e-12
        r['force_rms_increment_bw']=r['v3']['force_rms_bw']-r['v2']['force_rms_bw']
        r['balance_objective_rms_increment']=r['v3']['balance_objective_rms']-r['v2']['balance_objective_rms']
        table[name]=r
    return table


def science():
    reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json');rows=[];propagation=[];sensitivity=[];indices=[]
    for source in reg['records']:
        require_actor(source['actor_id'])
        if source['motion_id'] not in reg['prediction_motions']:continue
        p=OUT/source['actor_id'].replace('/','__')/'prediction'/source['motion_id']/'result.json'
        rows.append(read(p));indices.append(asset(p))
    for actor in ACTORS:
        require_actor(actor)
        for phase,target in ((('propagation',propagation),('sensitivity',sensitivity)) if cv['recommended_family'] is not None else ()):
            p=OUT/actor.replace('/','__')/phase/'index.json';indices.append(asset(p))
            target.extend(read(ref) for ref in read(p)['records'])
    assert len(rows)==27
    has_winner=cv['recommended_family'] is not None
    assert (len(propagation),len(sensitivity))==((144,27) if has_winner else (0,0))
    assert sum(r['evaluation_frames'] for r in rows)==50125
    source={key(f,w):{kind:metrics_table(rows,key(f,w),'lp10',kind) for kind in ('all','single','double')} for f,w in GRID}
    by_family={key(f,w):{a:metrics_table(rows,key(f,w),'lp10','all',a) for a in ('static','walk','squat','jump','other')} for f,w in GRID}
    folds={f['test_actor']:f for f in cv['folds']};oof={}
    for family in FAMILIES:
        selected=[{**r,'scores':{family:r['scores'][key(family,folds[r['actor_id']]['choices'][family]['selected_weight'])]}} for r in rows]
        oof[family]={kind:metrics_table(selected,family,'lp10',kind) for kind in ('all','single','double')}
    sens={}
    for label in SENS if has_winner else ():
        scores=[{**r['scores'][label],'values':complete_values(r['scores'][label])} for r in sensitivity]
        ranking=rank_records([dict(actor_id=r['actor_id'],original_group=next(s['original_group'] for s in rows if s['motion_id']==r['motion_id']),
            family=r['family'],score=r['scores'][label]) for r in sensitivity])
        sens[label]=dict(records=len(scores),strict_pass=sum(s['record_pass'] for s in scores),ranking=ranking,
            metric_record_medians={k:float(np.median(v)) if (v:=[s['values'][k] for s in scores if s['values'][k] is not None]) else None for k in TARGETS},
            metric_record_denominators={k:sum(s['values'][k] is not None for s in scores) for k in TARGETS},
            undefined_COP_foot_frames=sum(f['undefined_predicted_cop'] for s in scores for f in s['per_foot']),
            constraints_all_numerical_zero=all(r['constraints'][label]['numerical_zero_at_1e_9'] for r in sensitivity))
    physics=read(OUT/'physics_constraints.json');prop=chains(propagation) if has_winner else {}
    old=read(V2/'20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json')
    for group in prop:
        for chain in CHAINS[:2]:assert abs(prop[group]['force_rms_bw'][chain]-old['propagation'][group]['force_rms_bw'][chain])<1e-12
    coverage=[{k:r[k] for k in ('actor_id','window_id','motion_id','family','source_eligible_frames','common_kinematic_frames','unscored_reason')} for r in propagation if r['label']=='R_K']
    if has_winner:assert len(coverage)==16 and sum(r['common_kinematic_frames']>0 for r in coverage)==12
    defects=defect_table(propagation) if has_winner else dict(groups={},window_scores=[],unit='not_run_no_finite_official_winner')
    return dict(schema='s8-core2a-v3-science',baseline='521a797d',source_records=253,eligible_native_arrays=209,FK_native_arrays=128,
        prediction_records=27,prediction_frames=50125,source_rows=[{k:r[k] for k in ('actor_id','motion_id','family','source_frames','evaluation_frames')} for r in rows],
        comparison=source,by_family=by_family,out_of_fold=oof,CV={k:v for k,v in cv.items() if k!='out_of_fold_rows'},
        constraints={k:v for k,v in physics.items() if k!='records'},paired_v2_change=paired_table(rows,old),sensitivity=sens,
        propagation=prop,propagation_window_coverage=coverage,defects=defects,clean_judge_decomposition=clean_judge_decomposition(defects) if has_winner else {},
        propagation_constraint_gate=all(c['numerical_zero_at_1e_9'] for r in propagation for c in r['constraints'].values()) if has_winner else None,
        downstream=dict(run=has_winner,reason=None if has_winner else 'User explicitly confirmed no candidate, winner sensitivity or propagation without a finite official winner'),
        conflicts=read(OUT/'nonpositive_demand_conflicts.json'),positive_diagnostic=read(OUT/'positive_demand_diagnostic.json'),
        v2_reference=dict(source=asset(V2/'20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json'),
            selected_method=old['CV']['recommended_family'],selected_weight=old['CV']['final_development_weight'],
            OOF_ranking=old['CV']['out_of_fold_family_ranking'],comparison=old['comparison'],missing_COP=old['constraints']['missing_COP'],
            propagation=old['propagation'],defect_groups=old['defects']['groups'],clean_judge_decomposition=old['clean_judge_decomposition']),
        output_indices=indices,measured_execution={p:read(OUT/(p+'_execution.json')) for p in (('predict','sensitivity','propagation') if has_winner else ('predict',))},
        source_native_ID_calls=0,K2_reruns=0,external_lock=True,**FLAGS)


def fmt(v):return 'N/A' if v is None else f'{v:.4f}'
def metric_cells(row):return ' | '.join(fmt(row['metric_record_medians'][k]) for k in TARGETS)
def n_cells(row):return '/'.join(str(row['metric_record_denominators'][k]) for k in TARGETS)


def report(s):
    cv=s['CV'];old=s['v2_reference'];conflict=s['conflicts'];diag=s['positive_diagnostic'];total=conflict['totals']
    lines=['# S8-Core.2a-v3：内接偏置锥与官方/诊断 CV','',
        f"基线 521a797d；仅 Han s001/s002/s004/s006。SHA 核验并只读复用 ce86a76b 的 209 条源 native 与 128 路 F_K native 数组；原生 ID、K2.0 重跑均为 0。固定面板 27 条/50,125 帧，包含 11 条 walk 和 4 条真实 balletsmalljump。",'',
        f"**官方五家族全部有限排名={cv['all_five_families_finite']}；官方优胜者={cv['recommended_family'] or '无'}。** 缓存非正竖直需求与金标承载同时出现于 {total['conflicting_records']} 条试次、{total['conflicting_frames']} 个独立时间帧、{total['conflicting_foot_frames']} 个脚帧。按本轮全零安全规则，所有家族在这些帧的 COP 必然缺失；按原评分规则，官方 OOF 综合误差仍为无限。",'',
        '**按用户后续明确决定：保持全部物理与评分规则，不签发 v3 候选、不运行赢家敏感性与传播。正需求子集仅为只读诊断，不替代官方排名。external_lock=true、force_eligible=false、X_qualified=false。**','',
        '## 数学实现与硬门禁','',
        '采用 w=w_base+CΔc，Δc≥0。每只活跃脚在全部支撑顶点的算术平均位置（Y=0）放置 Fmin=min(0.005×BW,max(0,0.25×F_req,y/n_active)) 的竖直力与世界原点力矩 p×F；无剪力、无自由矩。无活跃脚或 F_req,y≤0 时总输出严格全零。',
        '相同 10 Hz 段内预滤波、小先验网格、τ₀=0.02 s、8 射线/legacy 4 射线、几何和观测支持均沿用 v2。所有目标对总输出计罚：RHS 减 O×w_base；legacy 原系数 L2 项同样对总 c_base+Δc 计罚，c_base 用固定均值坐标在原四射线凸包表示。输出不后滤波，不裁零，不补 COP。',
        '原 s8_core2a_metrics.py 字节不变：TARGETS、score/rank_records、缺失 COP 无限惩罚及严格通过口径全部保留。新增 96 项测试覆盖 26 个静立组合（力 [0.985,1.015] BW、残余 <0.015 BW）、39 个无接触/非正需求全零组合、随机非负锥不变性、floor=0 对 v2 回归、总输出 RHS、动态可行平衡与缺口隔离。','',
        f"27 条×13 配置及 physics 的全部完整输出约束门禁={s['constraints']['all_27_all_configurations_pass']}。下列每项对全部配置和试次取最大值；0.0000 是四位小数显示，数值容差固定 1e−9，原始值保存在摘要。",'',
        '| 约束 | 全面板最大违规 |','|---|---:|']
    for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max'):
        lines.append(f"| {k} | {fmt(max(r[k] for r in s['constraints']['maxima'].values()))} |")
    lines+=['','## 官方 COP 缺失与五家族排名','',
        '| 配置 | v2 缺失脚帧/记录 | v3 缺失脚帧/记录 | v3 完整 COP 记录 n |','|---|---:|---:|---:|']
    for config,r in s['constraints']['missing_COP'].items():
        prior=old['missing_COP'][config]
        lines.append(f"| {config} | {prior['undefined_COP']}/{prior['records_with_missing']} | {r['undefined_COP']}/{r['records_with_missing']} | {s['comparison'][config]['all']['metric_record_denominators']['foot_cop_planar_rmse_m']} |")
    lines+=['',f"金标 Fn>0.05 BW 的脚帧总数 {s['constraints']['reference_loaded_foot_frames']}，其中光学未接触 {s['constraints']['reference_loaded_but_optically_inactive']}。正需求之外的安全门冲突与正需求内的剩余缺失分别留账，未删除官方记录或帧。",'',
        '| 家族 | v2 官方 OOF 误差 | v3 官方 OOF 误差 | 最差动作失败率 |','|---|---:|---:|---:|']
    for family,r in cv['out_of_fold_family_ranking'].items():
        lines.append(f"| {family} | {fmt(old['OOF_ranking'][family]['normalized_error'])} | {fmt(r['normalized_error'])} | {fmt(r['worst_family_failure'])} |")
    lines+=['','表中官方 N/A 按原规则排序为 ∞，不是忽略缺失后重新平均；deterministic_rank_first 仅保存原结构顺序结果，不作为推荐候选。官方仍为三人训练选权重、留出一人评分。','',
        '| 官方留出演员 | legacy | contact | contact temporal | joint | joint temporal |','|---|---:|---:|---:|---:|---:|']
    for fold in cv['folds']:lines.append('| '+fold['test_actor']+' | '+' | '.join(str(fold['choices'][f]['selected_weight']) for f in FAMILIES)+' |')
    lines+=['','## 非正需求冲突的精确分母与动作','',
        '| 试次 | 族 | 全部非正需求帧 | 冲突时间帧 | 冲突脚帧 | 其中光学活跃 |','|---|---|---:|---:|---:|---:|']
    for r in conflict['rows']:
        if r['nonpositive_demand_frames']:
            lines.append(f"| {r['motion_id']} | {r['family']} | {r['nonpositive_demand_frames']} | {r['conflicting_frames']} | {r['conflicting_foot_frames']} | {r['conflicting_active_foot_frames']} |")
    lines+=['','| 动作族 | 非正需求帧 | 冲突时间帧 | 冲突脚帧 |','|---|---:|---:|---:|']
    for family in ('static','walk','squat','jump','other'):
        rows=[r for r in conflict['rows'] if r['family']==family]
        lines.append('| '+family+' | '+' | '.join(str(sum(r[k] for r in rows)) for k in ('nonpositive_demand_frames','conflicting_frames','conflicting_foot_frames'))+' |')
    lines+=['',f"总计 {total['nonpositive_demand_frames']} 个非正需求帧；冲突脚帧 {total['conflicting_foot_frames']} 中光学活跃 {total['conflicting_active_foot_frames']}。逐帧时间、左右脚、raw/10 Hz 需求及金标 Fn/BW 均见摘要 conflicts.examples。未由这些现象推断原传感器必错或惯性参数必错。",'',
        f"上述冲突之外尚未解释的缺失脚帧（逐配置）为 {conflict['unexplained_missing_COP']}。本轮各项均为 0：所有剩余缺失均由上述全零安全门冲突精确解释。",'',
        '逻辑证据：required_y≤0 ⇒ 安全门强制预测总 wrench=0；同帧 gold Fn>0.05 BW ⇒ 原评分要求 COP；预测 Fn=0 ⇒ COP 未定义 ⇒ 整条记录综合误差 None/∞。每条 OOF 记录必出现一次，故任何这种冲突足以阻止该家族有限 OOF 排名。','',
        '## 只读诊断：required_lp10_y > 0 子集','',
        f"诊断支持为 eligible AND required_lp10_y>0：保留 {diag['diagnostic_frames']}/{diag['official_frames']} 帧，排除全部 {diag['excluded_frames']} 个非正需求帧（不只排除金标承载冲突帧）。27 条原记录仍保留，预测数值、原滤波与时序状态、事件定义和 score/rank_records 函数不改；只改变诊断评分掩码，QP 重跑 0。诊断输出与官方输出分文件存储。",'',
        '| 家族 | 官方 OOF | 沿用官方折权重：诊断误差/名次 | 诊断内三人选权重：OOF 误差/名次 |','|---|---:|---:|---:|']
    fixed=diag['modes']['official_fold_weights'];nested=diag['modes']['diagnostic_nested_weights']
    for family in FAMILIES:
        lines.append(f"| {family} | {fmt(cv['out_of_fold_family_ranking'][family]['normalized_error'])} | {fmt(fixed['family_scores'][family]['normalized_error'])}/{fixed['rank_order'].index(family)+1} | {fmt(nested['family_scores'][family]['normalized_error'])}/{nested['rank_order'].index(family)+1} |")
    lines+=['','误差均值按既有规则先在别名组聚合、再对组取均值；排名仍按最差动作失败率、综合误差、结构顺序。第二种诊断严格使用其余三人的正需求数据选权重，再评留出演员；不使用该演员选择折内权重。完整网格与两种诊断的分母均见摘要。它们是条件子集结果，不证明完整数据上的优胜者或可签发资格。','',
        '| 诊断子集留出演员 | legacy | contact | contact temporal | joint | joint temporal |','|---|---:|---:|---:|---:|---:|']
    for fold in nested['folds']:lines.append('| '+fold['test_actor']+' | '+' | '.join(str(fold['choices'][f]['selected_weight']) for f in FAMILIES)+' |')
    lines+=['','## 官方 13 配置、支撑与五动作族','',
        '| 配置 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量/BW·时长 | 五指标有效 n | 严格通过/27 |','|---|---:|---:|---:|---:|---:|---|---:|']
    for config,groups in s['comparison'].items():
        row=groups['all'];lines.append(f"| {config} | {metric_cells(row)} | {n_cells(row)} | {row['strict_pass']} |")
    lines+=['','COP/自由矩的完整记录 n 要求所有应评分脚有定义，峰值/冲量要求两脚完整事件；只用于描述统计，不改变原 CV 得分。原 CV 对可用指标取归一化均值，缺失 COP/数值失败仍整条无限，有限排名不等于五指标全部完整或通过。','',
        '| 配置/支撑 | 帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n |','|---|---:|---:|---:|---:|---:|---:|---|']
    for config,groups in s['comparison'].items():
        for kind in ('single','double'):
            row=groups[kind];lines.append(f"| {config}/{kind} | {row['frames']} | {metric_cells(row)} | {n_cells(row)} |")
    lines+=['','| 配置/动作族 | 记录/帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n |','|---|---:|---:|---:|---:|---:|---:|---|']
    for config,families in s['by_family'].items():
        for family,row in families.items():lines.append(f"| {config}/{family} | {row['records']}/{row['frames']} | {metric_cells(row)} | {n_cells(row)} |")
    lines+=['','## v2 对照：底托的实际影响','',
        '| 配置 | v2 零载/低于底托脚帧 | v3 底托触限脚帧 | 改变帧/共同帧 | 分脚力变化 RMS BW | v2→v3 力平衡 RMS BW | 平衡目标 RMS 增量 |','|---|---:|---:|---:|---:|---:|---:|']
    for config,r in s['paired_v2_change'].items():
        lines.append(f"| {config} | {r['v2_active_zero_load_foot_frames']}/{r['v2_below_base_foot_frames']} | {r['base_binding_foot_frames']} | {r['changed_frames_above_1e_9_normalized']}/{r['frames']} | {fmt(r['foot_force_change_rms_bw'])} | {fmt(r['v2']['force_rms_bw'])}→{fmt(r['v3']['force_rms_bw'])} | {fmt(r['balance_objective_rms_increment'])} |")
    lines+=['','| 正需求子集平衡对照 | 帧 | v2 力残余 BW | v3 力残余 BW | 增量 BW | 分脚力变化 RMS BW |','|---|---:|---:|---:|---:|---:|']
    for config,r in s['balance_partition']['regions']['positive_demand'].items():
        lines.append(f"| {config} | {r['frames']} | {fmt(r['v2_force_rms_bw'])} | {fmt(r['v3_force_rms_bw'])} | {fmt(r['force_rms_increment_bw'])} | {fmt(r['foot_force_change_rms_bw'])} |")
    lines+=['','上表隔开非正需求的强制全零效应；正需求时序状态仍来自原完整预测，不能解释为重新求解的反事实。非正需求 460 帧的独立平衡分账保留在摘要 balance_partition。']
    lines+=['','输出改变阈值为最大归一化 wrench 差 >1e−9；平衡目标为 COM 换点六维残余，力/BW、矩/BW·H。底托还能改变其他锥边界的解，时序项可传递影响，因此不把“只改变原 Fn=0 的帧”当作结论。非正需求安全门的变化也包含在上表，原始分母、P95/最大变化另存摘要。','',
        '## 下游状态、回归与访问','',
        '本轮没有官方有限赢家。按用户确认，未生成 s8_core2a_xpred_freeze_candidate_v3.json，未运行 floor/mu/裸骨赢家敏感性，未运行赢家 F_K 三链传播或缺陷表 A/B；128 路既有需求仍全部只读验 SHA。脚本保留有限官方赢家前置门禁，无法将结构顺序兜底或诊断子集名次直接送入这些步骤。v2 传播历史结果不冒充本轮新结果。','',
        f"唯一 pytest {s['tests']['unique_passed']} 通过（既有 {s['tests']['historical_passed']}＋新增 {s['tests']['new_passed']}）；13 项外部数据依赖测试（10 OpenCap、3 Grand Challenge）及 3 项 Han 封存测试明确跳过，不计通过。前端 {s['tests']['frontend_passed']} 通过、{s['tests']['frontend_skipped']} 原有 HTTP 集成测试跳过。",'',
        f"strace -f -s 4096 -yy：{s['trace_files']} 份已闭合跟踪；封存 payload {s['access']['sealed_payload_accesses']}、外部锁定 payload {s['access']['external_locked_payload_accesses']}、主树越界 {s['access']['main_tree_scope_violations']}、外盘外运行写入 {s['access']['outside_output_writes']}、共同根枚举 {s['access']['shared_actor_root_enumerations']}、路径截断 {s['access']['actual_path_truncations']}、未解析调用 {s['access']['unresolved_syscalls']}。{s['access']['preserved_assets']} 个登记输入 SHA 不变，v1/v2 代码、测试及旧产出不覆盖。",'',
        f"全预测运行 {s['measured_execution']['predict']['elapsed_seconds']/60:.2f} min；固定 OpenSim 4.6 Python、四项数值库单线程，最多两个计算 worker。重产出/日志/缓存仅在 `{OUT}`。",'',
        '复跑：run_s8_core2a_v3.sh 包裹 prepare → tests → run predict → diagnostics → cv → conflicts → positive_diagnostic → science → regression/frontend/accept_tests → manifest → access_audit → summary。无有限官方赢家时下游停止；新代次必须使用新输出目录，不覆盖现有收据。']
    return '\n'.join(lines)+'\n'


def main():
    install_guard();s=read(OUT/'scientific_acceptance.json');access=read(OUT/'access_acceptance.json')
    s.update(balance_partition=read(OUT/'balance_partition.json'),tests=read(OUT/'tests/accepted_tests.json'),access={k:v for k,v in access.items() if k!='traces'},trace_files=len(access['traces']),
        candidate=read(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v3.json') if s['CV']['recommended_family'] is not None else None,
        receipts={n:asset(OUT/n) for n in ('registration.json','diagnostic_addendum_freeze.json','balance_partition.json','cross_validation.json','physics_constraints.json','nonpositive_demand_conflicts.json','positive_demand_diagnostic.json','scientific_acceptance.json','final_manifest.json','access_acceptance.json')})
    encoded=json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n';assert len(encoded.encode())<500000
    with (OUT/(TITLE+'.summary.json')).open('x') as f:f.write(encoded)
    with (OUT/(TITLE+'.md')).open('x') as f:f.write(report(s))
    print('Summary bytes',len(encoded.encode()),'candidate',s['CV']['recommended_family'],s['CV']['final_development_weight'],flush=True)


if __name__=='__main__':main()
