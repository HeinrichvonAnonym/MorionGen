"""Paired v1/v2 evidence, fixed denominators, missingness and honest qualification."""
import json
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v2_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v2_predict import GRID,FAMILIES,key
from motiogen.evalkit.alignment.core.s8_core2a_metrics import TARGETS
from s8_core2a_summary import metrics_table as historical_metrics_table,defect_table

TITLE='20261129_s8_core2a_v2_han_xpred_and_propagation'
CHAIN_NAMES=('R_K_X_gold','F_K_X_gold','F_K_X_pred')


def complete_values(score):
    """Do not label a surviving single-foot metric as a complete record."""
    values=dict(score['values'])
    if any(f['undefined_predicted_cop'] for f in score['per_foot']):
        values['foot_cop_planar_rmse_m']=None;values['foot_free_moment_vector_rmse_bwh']=None
    if not score['event_coverage_complete']:
        values['foot_vertical_peak_error_bw']=None;values['foot_impulse_error_per_bw_duration']=None
    return values


def metrics_table(rows,name,band,kind,family=None):
    # Descriptive full-record metrics only. Raw per-foot receipts and the CV
    # ranking (already failure/infinity for undefined COP) remain unchanged.
    paired=[]
    for row in rows:
        r={**row,'scores':{name:{band:{kind:{**row['scores'][name][band][kind],
            'values':complete_values(row['scores'][name][band][kind])}}}}}
        paired.append(r)
    return historical_metrics_table(paired,name,band,kind,family)


def chains(records):
    result={}
    for group,labels in [('six_rotation',('ardy','chois','closd','dart','kimodo','primal')),('position_only',('motionlcm','omnicontrol'))]:
        rows=[r for r in records if r['label'] in labels];values=[];force=[]
        for r in rows:
            if not r['chains']:continue
            verify(r['arrays'])
            with np.load(r['arrays']['path'],allow_pickle=False) as a:values.append(a['chain_force_bw'][a['chain_support']])
            force.append(r['predicted_foot_force_rmse_bw'])
        v=np.concatenate(values) if values else np.zeros((0,3))
        result[group]=dict(routes=len(rows),scored_routes=len(values),frames=len(v),
            force_rms_bw={k:float(np.sqrt(np.mean(v[:,i]**2))) if len(v) else None for i,k in enumerate(CHAIN_NAMES)},
            force_p95_bw={k:float(np.percentile(v[:,i],95)) if len(v) else None for i,k in enumerate(CHAIN_NAMES)},
            estimated_force_rmse_record_mean_bw=float(np.mean(force)) if force else None)
    return result


def science():
    reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json')
    rows=[read(OUT/r['actor_id'].replace('/','__')/'prediction'/r['motion_id']/'result.json') for r in reg['records'] if r['motion_id'] in reg['prediction_motions']]
    propagation=[read(r) for a in ACTORS for r in read(OUT/a.replace('/','__')/'propagation/index.json')['records']]
    sensitivity=[read(r) for a in ACTORS for r in read(OUT/a.replace('/','__')/'sensitivity/index.json')['records']]
    assert len(rows)==27 and len(propagation)==144 and len(sensitivity)==27
    assert sum(r['evaluation_frames'] for r in rows)==50125
    source={key(f,w):{kind:metrics_table(rows,key(f,w),'lp10',kind) for kind in ('all','single','double')} for f,w in GRID}
    by_family={key(f,w):{a:metrics_table(rows,key(f,w),'lp10','all',a) for a in ('static','walk','squat','jump','other')} for f,w in GRID}
    folds={f['test_actor']:f for f in cv['folds']};oof={}
    for family in FAMILIES:
        selected=[{**r,'scores':{family:r['scores'][key(family,folds[r['actor_id']]['choices'][family]['selected_weight'])]}} for r in rows]
        oof[family]={kind:metrics_table(selected,family,'lp10',kind) for kind in ('all','single','double')}
    physical={}
    for branch in ('physics_raw','physics_matched'):
        n=sum(r[branch]['frames'] for r in rows)
        physical[branch]=dict(frames=n,force_rms_bw=float(np.sqrt(sum(r[branch]['force']['rms']**2*r[branch]['frames'] for r in rows if r[branch]['frames'])/n)))
    sens={}
    for label in ('mu_0.5','mu_1.2','bone_mu_0.8'):
        scores=[{**r['scores'][label],'values':complete_values(r['scores'][label])} for r in sensitivity]
        sens[label]=dict(records=len(scores),strict_pass=sum(s['record_pass'] for s in scores),
            metric_record_medians={k:float(np.median(v)) if (v:=[s['values'][k] for s in scores if s['values'][k] is not None]) else None for k in TARGETS},
            metric_record_denominators={k:sum(s['values'][k] is not None for s in scores) for k in TARGETS},
            constraints_all_numerical_zero=all(r['constraints'][label]['numerical_zero_at_1e_9'] for r in sensitivity))
    physics=read(OUT/'physics_constraints.json');prop=chains(propagation)
    old=read(V1/'20261129_s8_core2a_han_xpred_and_propagation.summary.json')
    for group in prop:
        for chain in CHAIN_NAMES[:2]:assert abs(prop[group]['force_rms_bw'][chain]-old['propagation'][group]['lp10']['force_rms_bw'][chain])<1e-12
    coverage=[{k:r[k] for k in ('actor_id','window_id','motion_id','family','source_eligible_frames','common_kinematic_frames','unscored_reason')} for r in propagation if r['label']=='R_K']
    assert len(coverage)==16 and sum(r['common_kinematic_frames']>0 for r in coverage)==12
    return dict(schema='s8-core2a-v2-science',source_records=253,eligible_native_arrays=209,FK_native_arrays=128,
        prediction_records=27,prediction_frames=50125,source_rows=[{k:r[k] for k in ('actor_id','motion_id','family','source_frames','evaluation_frames')} for r in rows],
        comparison=source,by_family=by_family,out_of_fold=oof,CV={k:v for k,v in cv.items() if k!='out_of_fold_rows'},
        pure_physics=physical,constraints={k:v for k,v in physics.items() if k!='records'},sensitivity=sens,
        propagation=prop,propagation_window_coverage=coverage,defects=defect_table(propagation),
        propagation_constraint_gate=all(c['numerical_zero_at_1e_9'] for r in propagation for c in r['constraints'].values()),
        v1_reference=dict(source=asset(V1/'20261129_s8_core2a_han_xpred_and_propagation.summary.json'),
            selected_method=old['cv']['recommended_family'],selected_weight=old['cv']['final_development_weight'],
            selected_scores=old['comparison'][key(old['cv']['recommended_family'],old['cv']['final_development_weight'])]['lp10'],
            selected_constraints=old['physics_constraint_maxima'][key(old['cv']['recommended_family'],old['cv']['final_development_weight'])+'_lp10'],
            propagation={g:v['lp10'] for g,v in old['propagation'].items()},defect_groups=old['defects']['groups']),
        measured_execution={p:read(OUT/(p+'_execution.json')) for p in ('predict','sensitivity','propagation')},
        source_native_ID_calls=0,K2_reruns=0,external_lock=True,**FLAGS)


def fmt(v):return 'N/A' if v is None else f'{v:.4f}'


def clean_judge_decomposition(defects):
    """Disjoint bookkeeping of the existing OR judge, no new threshold."""
    result={}
    for group in defects['groups']:
        rows=[r for r in defects['window_scores'] if r['group']==group and r['case']=='control'
              and r['combined_frame_positive_rate'] is not None]
        geometry=float(np.mean([r['geometry_frame_positive_rate'] for r in rows]))
        combined=float(np.mean([r['combined_frame_positive_rate'] for r in rows]))
        result[group]=dict(windows=len(rows),geometry_positive_mean=geometry,
            residual_positive_without_geometry_mean=combined-geometry,combined_positive_mean=combined)
    return result


def source_balance_diagnostic():
    """Measure the small-prior tradeoff on identical observed source frames."""
    reg=read(OUT/'registration.json');totals={key(f,w):[0,0.,0.] for f,w in [('physics',0.),*GRID]}
    for row in reg['records']:
        if row['motion_id'] not in reg['prediction_motions']:continue
        require_actor(row['actor_id']);verify(row['native_arrays'])
        result=read(OUT/row['actor_id'].replace('/','__')/'prediction'/row['motion_id']/'result.json')
        verify(result['arrays']);mass,height=ANTHRO[row['actor_id']];bw=mass*9.80665
        with np.load(row['native_arrays']['path'],allow_pickle=False) as z,np.load(result['arrays']['path'],allow_pickle=False) as pred:
            valid=z['eligible'].copy()
            for name in totals:valid &= np.isfinite(pred[name+'_lp10']).all((1,2))
            required=z['required_lp10'][valid];com=z['COM'][valid]
            for name,total in totals.items():
                diff=required-pred[name+'_lp10'][valid].sum(1)
                force=diff[:,:3]/bw;moment=(diff[:,3:]-np.cross(com,diff[:,:3]))/(bw*height)
                total[0]+=int(valid.sum());total[1]+=float(np.sum(force**2));total[2]+=float(np.sum(force**2)+np.sum(moment**2))
    result={name:dict(frames=n,force_rms_bw=float(np.sqrt(f/n)),balance_objective_rms=float(np.sqrt(o/n))) for name,(n,f,o) in totals.items()}
    for row in result.values():
        row['force_rms_increment_vs_physics_bw']=row['force_rms_bw']-result['physics_0']['force_rms_bw']
        row['balance_objective_rms_increment_vs_physics']=row['balance_objective_rms']-result['physics_0']['balance_objective_rms']
    return result


def report(s):
    method=s['CV']['recommended_family'];weight=s['CV']['final_development_weight'];name=key(method,weight)
    v=s['comparison'][name]['all'];old=s['v1_reference'];prior=old['selected_scores']['all'];gate=s['constraints']
    lines=['# S8-Core.2a-v2：需求预滤波、小先验与冻结需求传播','',
        f"基线 ce86a76b。仅 Han s001/s002/s004/s006；复用并验 SHA 的 209 条源 native 与 128 路 F_K native 数组，原生 ID 重跑 0、K2.0 重跑 0。253 条来源、245 条 R_K/936,416 帧的总账不变；预测固定 27 条/50,125 帧，包含 11 条 walk 和 4 条 balletsmalljump。四个不可观测 chair 窗仍保留，不换样本。",'',
        '**所有结论均为 Han 开发证据，候选待签发。external_lock=true、force_eligible=false、X_qualified=false。**', '',
        f"排序结果：{method} / weight={weight}；有限综合误差可辨识={s['CV']['finite_error_ranking_identifiable']}，严格记录通过 {v['strict_pass']}/27。**五个家族均无有限综合排名，legacy 只是既定结构顺序兜底，并非经有限误差认证的优胜者；COP 缺失问题尚未解决。**",'',
        f"三链中的 F_K+X_pred：六旋转基线 {fmt(old['propagation']['six_rotation']['force_rms_bw']['F_K_X_pred'])}→{fmt(s['propagation']['six_rotation']['force_rms_bw']['F_K_X_pred'])} BW，位置基线 {fmt(old['propagation']['position_only']['force_rms_bw']['F_K_X_pred'])}→{fmt(s['propagation']['position_only']['force_rms_bw']['F_K_X_pred'])} BW。它们用独立源光学接触作条件；这不等于使用自身鞋部几何的业务判据已经合格。六旋转口干净帧 FP 仍为 {100*s['defects']['groups']['F_K_six_rotation']['cases']['up_2cm']['combined_geometry_judge_clean_FP']:.2f}%，位置口仍为 {100*s['defects']['groups']['F_K_position']['cases']['up_2cm']['combined_geometry_judge_clean_FP']:.2f}%。六旋转口 +2 cm 经验 FN@5% 为 {100*s['defects']['groups']['F_K_six_rotation']['cases']['up_2cm']['empirical_ROC']['0.05']['FN']:.2f}%，未证明可靠的 2 cm 分辨力。",'',
        '## 三项修复与硬门禁','',
        '1. 源预测直接使用缓存 required_lp10，joint_moments 在同一 eligible 段用同一四阶 Butterworth/sosfiltfilt 算子预滤波。固定 250 Hz、10 Hz、odd pad=min(15,N−1)，N<3 保留原值并登记；不跨 unknown。输出不再滤波，直接与 gold_lp10 配对。非线性锥输出由 10 Hz 需求驱动，但不宣称其傅里叶频谱严格限于 10 Hz。',
        '2. 网格为 1e−4/1e−3/1e−2；平衡项系数保持 1，采用用户指定的小先验方案，未宣称严格字典序等式约束。τ₀=0.02 s，时序系数为 sqrt(weight)×τ₀/dt；250 Hz 下最大平方系数为 0.25。因果项在缺口和接触切换重置。',
        '3. 26 个静立组合（13 配置×单/双支撑）全部通过 1 BW 总竖直力 [0.985,1.015]、残余 <0.015 BW 及约束数值零的硬单测。物理导数惩罚的步长归一化精确成立；另对 125/250 Hz 的同一 1 Hz 输入检查波形差 <0.001 BW，因果离散优化不被夸称任意步长严格相同。', '',
        f"27 条、13 个候选及零先验 physics 的完整输出约束门禁={gate['all_27_all_configurations_pass']}。未裁零或后投影；0.0000 是四位小数显示，原始浮点最大值保留，数值容差固定 1e−9。",'',
        '| 选中候选约束 | v1 后滤波 | v2 无后滤波 |','|---|---:|---:|']
    for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max'):
        lines.append(f"| {k} | {fmt(old['selected_constraints'][k])} | {fmt(gate['maxima'][name][k])} |")
    lines+=['','| 选中候选五指标（记录中位数） | v1 值 / 有效 n | v2 值 / 有效 n |','|---|---:|---:|']
    for k in TARGETS:lines.append(f"| {k} | {fmt(prior['metric_record_medians'][k])} / {prior['metric_record_denominators'][k]} | {fmt(v['metric_record_medians'][k])} / {v['metric_record_denominators'][k]} |")
    lines+=['',f"零行为先验物理诊断：raw 需求残余 {fmt(s['pure_physics']['physics_raw']['force_rms_bw'])} BW；需求预滤波后 {fmt(s['pure_physics']['physics_matched']['force_rms_bw'])} BW。raw 仅作独立敏感性参照，不参与候选排名。",'',
        '## 四折 CV、完整指标与缺失账本','',
        '保持三人训练选权重、留出一人评分；家族按最差动作族失败率、归一化误差、结构顺序排序。缺失 COP/求解失败仍为失败和无限排名误差，绝不删除这些记录，也不把缺事件的峰值/冲量填零。若所有家族综合误差均未定义，只能得到结构顺序兜底，不能认证有限误差优胜者。最终权重在四个开发演员重选，不冒充独立外部确认。', '',
        '以下 COP/自由矩的有效记录 n 要求所有应评分脚均有定义，峰值/冲量要求两脚完整事件；不能把仅一脚有值冒充完整记录的最差脚指标。描述性中位数只在该明确有效 n 上计算；其余记录始终保留在 27 条失败分母和 CV 无限惩罚中。原始逐脚值、缺失计数和 CV 排名均原样留存。', '',
        '| 配置 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量/BW·时长 | 五指标有效 n | 严格通过 |','|---|---:|---:|---:|---:|---:|---|---:|']
    for config,groups in s['comparison'].items():
        row=groups['all'];lines.append('| '+config+' | '+' | '.join(fmt(row['metric_record_medians'][k]) for k in TARGETS)+' | '+ '/'.join(str(row['metric_record_denominators'][k]) for k in TARGETS)+f" | {row['strict_pass']}/27 |")
    lines+=['','| 配置的物理平衡诊断 | 共同帧 | 力残余 BW | 相对 physics 增量 BW | 无量纲平衡目标 RMS 增量 |','|---|---:|---:|---:|---:|']
    for config,row in s['source_balance_diagnostic'].items():
        lines.append(f"| {config} | {row['frames']} | {fmt(row['force_rms_bw'])} | {fmt(row['force_rms_increment_vs_physics_bw'])} | {fmt(row['balance_objective_rms_increment_vs_physics'])} |")
    lines+=['','平衡目标为 COM 换点后的六维残余，力除以 BW、力矩除以 BW·H；这是相同观测帧上的软先验代价分账，绝不冒称严格零空间优化。legacy 使用四射线，其余使用八射线，因此 legacy 与 physics 的差也包含锥离散差异。']
    lines+=['','| 配置/支撑 | 帧 | 分脚力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n | 总合力 BW | 总矩 BW·H |','|---|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for config,groups in s['comparison'].items():
        for kind in ('single','double'):
            row=groups[kind];lines.append(f"| {config}/{kind} | {row['frames']} | "+' | '.join(fmt(row['metric_record_medians'][k]) for k in TARGETS)+' | '+' / '.join(str(row['metric_record_denominators'][k]) for k in TARGETS)+f" | {fmt(row['total_force_record_mean_bw'])} | {fmt(row['total_moment_record_mean_bwh'])} |")
    lines+=['','| 配置 | static | walk | squat | jump | other |','|---|---:|---:|---:|---:|---:|']
    for config,families in s['by_family'].items():lines.append('| '+config+' | '+' | '.join(f"{r['strict_pass']}/{r['records']}" for r in families.values())+' |')
    lines+=['','| 兜底候选/动作族 | 记录/帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n |','|---|---:|---:|---:|---:|---:|---:|---|']
    for family,row in s['by_family'][name].items():
        lines.append(f"| {family} | {row['records']}/{row['frames']} | "+' | '.join(fmt(row['metric_record_medians'][k]) for k in TARGETS)+' | '+' / '.join(str(row['metric_record_denominators'][k]) for k in TARGETS)+' |')
    lines+=['','全部 13 配置逐动作族的五指标、有效 n 和失败分母，以及五家族 OOF 的单/双支撑完整表，均保存在摘要 JSON。']
    lines+=['','| 留出演员 | legacy | contact | contact temporal | joint | joint temporal |','|---|---:|---:|---:|---:|---:|']
    for fold in s['CV']['folds']:lines.append('| '+fold['test_actor']+' | '+' | '.join(str(fold['choices'][f]['selected_weight']) for f in FAMILIES)+' |')
    lines+=['','| OOF 家族 | 最差动作失败率 | 归一化误差（缺失即无限） |','|---|---:|---:|']
    for f,r in s['CV']['out_of_fold_family_ranking'].items():lines.append(f"| {f} | {fmt(r['worst_family_failure'])} | {fmt(r['normalized_error'])} |")
    lines+=['','| 配置 | 含缺失 COP 的记录/27 | 缺失脚帧 | 其中光学未接触 | 其中活跃脚零负载 |','|---|---:|---:|---:|---:|']
    for config,r in gate['missing_COP'].items():lines.append(f"| {config} | {r['records_with_missing']} | {r['undefined_COP']} | {r['optical_inactive']} | {r['active_zero_load']} |")
    lines+=['',f"金标 Fn>0.05 BW 的脚帧总数 {gate['reference_loaded_foot_frames']}，其中光学判为未接触的脚帧为 {gate['reference_loaded_but_optically_inactive']}。本轮缺失均来自活跃脚被求解为零负载，不能归因于光学未接触。非负锥并不要求每只活跃脚承载，软目标的最优分配可以稀疏；本轮没有增加最小承载下限、填造 COP 或改变无限惩罚规则来强行选出有限误差优胜者。",'',
        '| 敏感性 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量 | 五指标有效 n | 严格通过/27 | 约束通过 |','|---|---:|---:|---:|---:|---:|---|---:|---|']
    for label,r in s['sensitivity'].items():lines.append('| '+label+' | '+' | '.join(fmt(r['metric_record_medians'][k]) for k in TARGETS)+' | '+' / '.join(str(r['metric_record_denominators'][k]) for k in TARGETS)+f" | {r['strict_pass']} | {r['constraints_all_numerical_zero']} |")
    lines+=['','## 三链传播与窗口分母','',
        '复用 128 路原生需求。先把缓存需求、关节净矩和几何投到不变的 250 Hz 公共支持，再过滤线性需求、进入 QP。没有重采样 q、没有重跑原生动力学。原生 20/30 Hz 的 Nyquist 局限依然存在。三链沿用 v1 的独立源光学条件化接触与轮廓；下方缺陷业务口则使用各自 R_K/F_K 的刚性鞋部附着。前两条金标链逐路与 v1 核对至 1e−12；同一窗口中的六/两基线并非独立样本。', '',
        '| 基线组 | 路线（评分/全部）/帧次 | R_K+gold RMS | F_K+gold RMS | F_K+pred v1 | F_K+pred v2 | v2 P95 | 外力误差 BW |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group,r in s['propagation'].items():lines.append(f"| {group} | {r['scored_routes']}/{r['routes']} / {r['frames']} | "+' | '.join(fmt(r['force_rms_bw'][k]) for k in CHAIN_NAMES[:2])+f" | {fmt(old['propagation'][group]['force_rms_bw']['F_K_X_pred'])} | {fmt(r['force_rms_bw']['F_K_X_pred'])} | {fmt(r['force_p95_bw']['F_K_X_pred'])} | {fmt(r['estimated_force_rmse_record_mean_bw'])} |")
    lines+=['','低残余本身不能证明分脚力/COP 准确；接触分配存在零空间。全体三链 P95 与分脚误差见摘要。','',
        '| 窗口/来源 | 动作族 | 源合格帧 | 公共帧 | 未评分原因 |','|---|---|---:|---:|---|']
    for r in s['propagation_window_coverage']:lines.append(f"| {r['window_id']} / {r['motion_id']} | {r['family']} | {r['source_eligible_frames']} | {r['common_kinematic_frames']} | {r['unscored_reason'] or '—'} |")
    lines+=['','16 窗中 12 窗评分；4 个 chair 窗缺测座椅支撑，不放宽门禁。冻结 high_dynamic 是 ballethighleg，不称真实跳跃；四条真实 balletsmalljump 位于 27 条预测面板。','',
        '## 缺陷表 A：纯残余力','',
        '六个整窗 ±2/3/5 cm 平移保持既有定义和地面；按平移协变换点变换需求矩，不注入假加速度。鞋部刚性附着沿用 v1，在各自 R_K/F_K 上计算；原生最低高度的公共网格插值与 v1 逐点核对至 1e−12，用于接触与穿地判据。顶点几何仅为锥形状插值，没有逐帧 R_K 几何 oracle 或缺陷标签输入。', '',
        '| 口/缺陷 | 窗 | v1 AUROC | v2 AUROC | v1 经验 FN@5% | v2 经验 FP/FN@5% | v2 经验 FP/FN@8% | v2 跨演员 FP/FN@5% | v2 跨演员 FP/FN@8% |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group,r in s['defects']['groups'].items():
        for case,d in r['cases'].items():
            before=old['defect_groups'][group]['cases'][case]
            ops=[d['empirical_ROC'][p] for p in ('0.05','0.08')]+[d['clean_actor_crossfit_threshold'][p] for p in ('0.05','0.08')]
            lines.append(f"| {group}/{case} | {d['scored_windows']}/{d['windows']} | {fmt(before['AUROC'])} | {fmt(d['AUROC'])} | {fmt(before['empirical_ROC']['0.05']['FN'])} | "+' | '.join(fmt(o['actual_FP'])+'/'+fmt(o['FN']) for o in ops)+' |')
    lines+=['','统计单位仍为演员×窗口；六/两方法在同窗内合并。经验操作点与仅用另外三人干净窗确定的阈值分别报告，12 窗的小分母不能保证恰好达到 5%/8%。不从这些开发数据宣称独立外部可靠性。','',
        '## 缺陷表 B：既有联合判据','',
        '沿用 0.06/0.42/0.50 BW 接触/转换/飞行残余阈值、转换邻域 ±0.04 s、穿地深度 0.025 m，未调阈值。表 B 是帧级比例的窗口均值，与表 A 的整窗 RMS 操作点分开解释。','',
        '| 口/缺陷 | 干净帧 FP v1 | 干净帧 FP v2 | 缺陷帧 FN v1 | 缺陷帧 FN v2 |','|---|---:|---:|---:|---:|']
    for group,r in s['defects']['groups'].items():
        for case,d in r['cases'].items():
            before=old['defect_groups'][group]['cases'][case]
            lines.append(f"| {group}/{case} | {fmt(before['combined_geometry_judge_clean_FP'])} | {fmt(d['combined_geometry_judge_clean_FP'])} | {fmt(before['combined_geometry_judge_FN'])} | {fmt(d['combined_geometry_judge_FN'])} |")
    lines+=['','| 干净帧误报分账（同一窗口均值） | 几何已触发 | 几何未触发而残余触发 | 联合 FP |','|---|---:|---:|---:|']
    for group,r in s['clean_judge_decomposition'].items():
        lines.append(f"| {group} | {fmt(r['geometry_positive_mean'])} | {fmt(r['residual_positive_without_geometry_mean'])} | {fmt(r['combined_positive_mean'])} |")
    lines+=['','这两个互斥项之和等于联合 FP；几何项包括同时残余超限的帧，不将其解释为完整因果归因。条件化三链与自身几何业务口的输入条件不同，不能用前者的小残余替代后者的误报结果。', '',
        '悬空与穿地分别解释：恒定穿地平移仍可满足力平衡，穿地识别主要依赖几何判据，不能冒称残余力可以识别穿地。是否改善悬空分辨率和干净误杀，以以上实测表为准；约束与静立门禁通过不等于所有业务门禁通过。','',
        '## 回归、访问与复跑','',
        f"唯一 pytest 通过 {s['tests']['unique_passed']}（v1 原有 {s['tests']['historical_passed']}＋新增 {s['tests']['new_passed']}）；13 项外部数据依赖测试（10 项 OpenCap、3 项 Grand Challenge）与 3 项 Han 封存测试继续跳过，不计通过，具体身份见摘要。前端 {s['tests']['frontend_passed']} 通过、{s['tests']['frontend_skipped']} 原有 HTTP 集成测试跳过。所有补验按身份保留去重。",'',
        f"strace -f -s 4096 -yy：{s['trace_files']} 份已闭合跟踪，封存读取/探测 {s['access']['sealed_payload_accesses']}、外部锁定 payload {s['access']['external_locked_payload_accesses']}、外盘外运行写入 {s['access']['outside_output_writes']}、共同数据根枚举 {s['access']['shared_actor_root_enumerations']}；路径截断 {s['access']['actual_path_truncations']}、未解析调用 {s['access']['unresolved_syscalls']}。{s['access']['preserved_assets']} 个登记输入 SHA 不变。",'',
        '耗时：'+', '.join(f"{p}={v['elapsed_seconds']/60:.2f} min" for p,v in s['measured_execution'].items())+'；pilot 另记 timing_plan.json。预测/回归并行时各一个单线程 worker，总计算 worker 不超过两个。', '',
        f"重产出根：`{OUT}`。源码、轻量配置、测试、本文和摘要进入 Git，所有 NPZ/日志/缓存均在新外盘目录。v1 文件、测试及旧产出不覆盖。",'',
        '复跑顺序：run_s8_core2a_v2.sh 包裹 prepare → tests → 两条固定 pilot → run predict → diagnostics → cv → run sensitivity → freeze → run propagation → science → regression/frontend/accept_tests → manifest → access_audit → summary。候选逐字复制到指定 v2 配置并追加架构登记。测试与缓存必须使用新代次目录；不得覆盖现有收据。']
    return '\n'.join(lines)+'\n'


def main():
    install_guard();s=read(OUT/'scientific_acceptance.json');access=read(OUT/'access_acceptance.json')
    s.update(clean_judge_decomposition=clean_judge_decomposition(s['defects']),source_balance_diagnostic=source_balance_diagnostic(),
        business_conclusion=dict(finite_CV_winner_certified=False,reliable_2_or_3_cm_threshold_demonstrated=False,
            external_confirmation_run=False,qualification_upgrade=False),
        tests=read(OUT/'tests/accepted_tests.json'),access={k:v for k,v in access.items() if k!='traces'},trace_files=len(access['traces']),
        candidate=read(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v2.json'),
        receipts={n:asset(OUT/n) for n in ('registration.json','timing_plan.json','cross_validation.json','physics_constraints.json','scientific_acceptance.json','final_manifest.json','access_acceptance.json')})
    encoded=json.dumps(s,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n';assert len(encoded.encode())<500000
    with (OUT/(TITLE+'.summary.json')).open('x') as f:f.write(encoded)
    with (OUT/(TITLE+'.md')).open('x') as f:f.write(report(s))
    print('Summary bytes',len(encoded.encode()),'candidate',s['CV']['recommended_family'],s['CV']['final_development_weight'],flush=True)


if __name__=='__main__':main()
