"""Compact X3 report; source, qualification, execution and failure denominators."""
import collections
import json
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import ROOT, OUT, ACTORS, ANTHRO, FLAGS, read, write, asset, verify, install_guard
from motiogen.evalkit.alignment.core.s8_core1_math import G, describe

BRANCHES=('unfiltered_antialias','lp6','lp10','lp15','raw_native_sample')
TITLE='20261129_s8_core1_han_force_audit_and_closure'


def aggregate(records, family, branch):
    selected=[r for r in records if r['family']==family]
    forces=[]; torques=[]; band=np.zeros(3);dc=total=0.; overshoot=failed=0
    for r in selected:
        b=r['branches'][branch]; mass,height=ANTHRO[r['actor_id']]
        verify(r['paired_support']);verify(b['arrays'])
        with np.load(r['paired_support']['path'],allow_pickle=False) as z:mask=z['paired_support']
        with np.load(b['arrays']['path'],allow_pickle=False) as z:
            forces.append(z['linear_residual_N'][mask]/(mass*G));torques.append(z['angular_residual_Nm'][mask]/(mass*G*height))
        s=b['paired_metrics']['spectrum'];band+=s['band_sum_squares'];dc+=s['dc_sum_squares'];total+=s['sum_squares']
        overshoot+=b['domain_overshoot_frames'];failed+=b['native_failure_frames']
    f=np.concatenate(forces) if forces else np.empty((0,3));t=np.concatenate(torques) if torques else np.empty((0,3))
    return dict(records=len(selected),paired_frames=len(f),linear_bw=describe(np.linalg.norm(f,axis=1)),
        angular_bwh=describe(np.linalg.norm(t,axis=1)),vertical_dc_bw=float(f[:,1].mean()) if len(f) else None,
        horizontal_rms_bw=np.sqrt(np.mean(f[:,[0,2]]**2,axis=0)).tolist() if len(f) else [None,None],
        band_fractions=(band/total).tolist() if total else [None]*3,
        segment_dc_energy_fraction=dc/total if total else None,
        fluctuation_energy_fraction=1-dc/total if total else None,
        domain_overshoot_frames=overshoot,native_failure_frames=failed)


def tests():
    cases=list(ET.parse(OUT/'joint_regression/pytest_results_accepted.xml').iter('testcase'))
    passed={(r.get('classname'),r.get('name')) for r in cases if not any(r.find(k) is not None for k in ('failure','error','skipped'))}
    new=sum('test_s8_core1' in a for a,b in passed)
    node=read(OUT/'tests/frontend_result.json')
    catalog=OUT/'joint_regression/pytest_results_catalog.xml'
    assert all(r.find('failure') is None and r.find('error') is None for r in ET.parse(catalog).iter('testcase'))
    return dict(pytest_unique_passed=len(passed),prior_unique_passed=len(passed)-new,new_unique_passed=new,
        skipped=sum(r.find('skipped') is not None for r in cases),
        failed=sum(any(r.find(k) is not None for k in ('failure','error')) for r in cases),
        frontend=node,receipt=asset(OUT/'joint_regression/accepted_tests.json'),final_catalog_receipt=asset(catalog))


def fmt(x,n=4):return 'N/A' if x is None else f'{x:.{n}f}'
def vec(x):return ' / '.join(fmt(v,3) for v in x)


def main():
    install_guard(); source=read(OUT/'source_evidence.json'); plan=read(OUT/'closure_execution_plan.json')
    rows=[];missing=[]
    for r in plan['selected']:
        p=OUT/r['actor_id'].replace('/','__')/'closure'/r['motion_id']/'result.json'
        if p.exists():rows.append(read(p))
        else:missing.append(r['motion_id'])
    models=[read(r) for r in read(OUT/'model_registry.json')['actors']]
    interfaces=[read(r) for r in read(OUT/'external_interface_registry.json')['records']]
    counts={str(k):dict(records=sum(k in r['bucket_flags'] for r in interfaces),
        intervals=sum(k in i['issue_buckets'] for r in interfaces for i in r['intervals']),
        optical_frames=sum(i['optical_end_exclusive']-i['optical_start'] for r in interfaces for i in r['intervals'] if k in i['issue_buckets'])) for k in (1,2,3,4)}
    reasons=collections.Counter()
    for r in interfaces:reasons.update(r['reason_frames'])
    comparison={family:{branch:aggregate(rows,family,branch) for branch in BRANCHES}
        for family in ('static','walk','squat','jump','other')}
    access=read(OUT/'access_acceptance.json'); checks=tests();drift=read(OUT/'stationarity_drift.json')
    # Uncertified clocks cannot yield a paired publisher comparison. Preserve
    # standalone maxima and the exploratory quotient under an explicit label.
    publisher=json.loads(json.dumps(source['publisher']))
    for group in publisher:
        for p in group['samples']:
            if 'peak_ratio' in p:
                p['descriptive_unpaired_whole_record_ratio']=p['peak_ratio'];p['peak_ratio']=None
                p['status']='clock_uncertified_not_comparable'
    compact_models=[{k:m[k] for k in ('actor_id','source_mass_kg','target_mass_kg','derived_mass_kg','alpha','native_FK_max_m','native_rotation_matrix_max','native_FK_poses','native_FK_bodies','geometry_identical','model','parent')} for m in models]
    compact_source=[{k:v for k,v in a.items() if k not in ('correlations','impulse_events')}|dict(
        impulse_attempted=len(a['impulse_events']),impulse_scored=sum(e['complete_observation'] for e in a['impulse_events']),
        scored_impulse_events=[e for e in a['impulse_events'] if e['complete_observation']],
        horizontal_sign_correlations=[describe([c['horizontal'][i] for c in a['correlations'] if c['horizontal'][i] is not None]) for i in (0,1)]) for a in source['actors']]
    summary=dict(schema='s8-core1-summary-v1',baseline=read(OUT/'registration.json')['baseline'],
        source_denominator=253,reference_records=245,reference_frames=936416,quarantined_records=7,unscored_static_records=1,
        X_pred=False,F_K_error_propagation=False,cross_dataset_extension=False,
        source_optical_frames=sum(r['optical_frames'] for r in interfaces),source_native_samples=sum(r['native_frames'] for r in interfaces),
        source_eligible_frames=sum(a['eligible_frames'] for a in source['actors']),eligible_after_context_records=plan['eligible_records'],
        eligible_after_context_frames=plan['eligible_common_frames'],selected_records=len(plan['selected']),executed_records=len(rows),
        missing_selected_records=missing,paired_frames=sum(r['paired_frames'] for r in rows),
        records_with_paired_frames=sum(r['paired_frames']>0 for r in rows),
        records_without_common_support=sum(r['paired_frames']==0 for r in rows),
        native_failed_records=sum(any(b['native_failure_frames'] for b in r['branches'].values()) for r in rows),
        domain_overshoot_records=sum(any(b['domain_overshoot_frames'] for b in r['branches'].values()) for r in rows),
        execution_mode=plan['mode'],predicted_full_wall_seconds=plan['predicted_wall_seconds_conservative'],
        measured_trial_wall_seconds_sum=sum(r['elapsed_seconds'] for r in rows),missing_actor_family_cells=plan['missing_actor_family_cells'],
        four_flow=counts,unscored_reason_frames=dict(reasons),actors=compact_source,models=compact_models,comparison=comparison,
        stationarity_drift=[dict(actor_id=a['actor_id'],quiet_intervals=len(a['intervals']),
            endpoint_displacement_p95_across_intervals_m=a['endpoint_displacement_p95_across_intervals_m']) for a in drift['actors']],
        records=[dict(actor_id=r['actor_id'],motion_id=r['motion_id'],family=r['family'],source_frames=r['source_frames'],
            source_eligible_frames=r['source_eligible_frames'],paired_frames=r['paired_frames'],
            linear_rms_bw={b:r['branches'][b]['paired_metrics']['force_norm_bw']['rms'] for b in BRANCHES},
            failures={b:r['branches'][b]['native_failure_frames'] for b in BRANCHES},
            domain_overshoots={b:r['branches'][b]['domain_overshoot_frames'] for b in BRANCHES}) for r in rows],
        alias_pairs=source['aliases'],publisher=publisher,tests=checks,
        access=dict(violations=sum(len(r['violations']) for r in access['traces']),preserved_assets=access['preserved_assets'],
            preserved_hashes_identical=access['preserved_hashes_identical'],trace_files=len(access['traces']),
            sealed_payload_accesses=access['sealed_payload_accesses'],outside_output_writes=access['outside_output_writes'],
            shared_actor_root_enumerations=access['shared_actor_root_enumerations'],actual_path_truncations=access['actual_path_truncations'],
            historical_synthetic_main_probes=access['historical_synthetic_main_probes'],
            full_path_traces=access['full_path_traces'],initial_trace_limitation=access['initial_trace_limitation']),
        receipts={k:asset(OUT/k) for k in ('registration.json','model_registry.json','external_interface_registry.json','source_replay.json',
            'source_evidence.json','closure_pilot_plan.json','closure_execution_plan.json','access_acceptance.json','environment.json','final_manifest.json','stationarity_drift.json','format_acceptance.json')},**FLAGS)
    payload=json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if len(payload.encode())>=500000:raise ValueError('summary_size_limit')
    write(OUT/(TITLE+'.summary.json'),summary)
    report(summary,models,source,plan)
    print('Summary bytes:',len(payload.encode()),'executed:',len(rows),'paired frames:',summary['paired_frames'],flush=True)


def report(s,models,source,plan):
    lines=['# S8-Core.1 / X3：Han 力数据审计、M_X 与原生闭合','',
        '本轮完成来源审计、单跳惯性派生及冻结 R_K 上的原生 OpenSim 4.6 逆动力学诊断。闭合误差不是准入依据；`force_eligible=false`、`X_qualified=false`，其余既有资格不升级。',
        '', '## 范围、时钟与证据','',
        f"来源 **253 份 C3D / {s['source_optical_frames']:,} 光学帧 / {s['source_native_samples']:,} 原生模拟时刻**；其中冻结 R_K **245 条 / 936,416 帧**。7 条隔离及 1 条未评分静态记录仅保留源审计，不恢复 K 资格。",
        f"源完整交集 {s['source_eligible_frames']:,} 帧；扣除固定滤波/求导上下文后 {s['eligible_after_context_records']} 条 / {s['eligible_after_context_frames']:,} 帧。选择 {s['selected_records']} 条，实际运行 {s['executed_records']} 条，五分支共同有效 {s['paired_frames']:,} 帧。",
        '',f"外盘证据根：`{OUT}`。来源账本、四模型逐段变更、原生 2000 Hz 数据、区间原因、每段 MOT/STO/ExternalLoads.xml、各分支残余数组及调用跟踪均在此外盘。轻量摘要为 `{TITLE}.summary.json`。",
        '', 'C3D 保留原始起始帧：t=(first−1)/250 + k/2000；R_K 按原时间精确连接。38 模拟通道、8:1 时钟、5 块 Type-4 板按 OFFSET/SCALE/GEN_SCALE → CAL_MATRIX → N/Nmm 至 N/Nm → 板坐标 → 世界原点力矩顺序解码。无延迟搜索、外参拟合或主表去偏。',
        '', '内部 OpenSim Y-up，实验室 Z-up = [OpenSim X, −OpenSim Z, OpenSim Y]。下表竖直即实验室 Z；内部水平 X/Z 对应实验室 X/−Y。力矩为轴向矢量，使用同一正交旋转。根部六个原生广义残余单独保存，物理力/力矩由原生盆骨空间速度 Jacobian 的逆转置映射，力矩参考点为盆骨原点。',
        '', '接触由八个原始足标记与板几何、正向力 >20 N 决定。unknown 保持 NaN；仅独立光学离地证据成立时写物理零。双脚同板不拆分足力，仅报告总板 wrench 诊断；椅/手/膝潜在支撑、跨板、缺测及硬冲突留原因。光学鞋部凸包只表示标记轮廓代理。',
        '', '## 五项审计门禁','',
        '| 门禁 | 执行与解释 |','|---|---|',
        '| 严格空载基线/漂移 | 五板逐试次六通道中位数、绝对 P95、1 秒窗中位数范围；不自动减偏或按残余选零点 |',
        '| 静立 DC / 质量账 | 光学准静止、完整总外力观测；同时保留全部五板和光学占用板结果，未独立称量采集态质量 |',
        '| 符号/单位/轴向 | 253 条结构解码与原时钟核验；静立方向、水平 COM 加速度相关是诊断，不拟合换轴/增益 |',
        '| COP 几何 | 分别报告原始光学凸包与冻结骨模型轮廓距离；不拿模型 COP 越界反选传感器 |',
        '| 冲量—动量 | 仅完整观测、独立光学准静止端点的连续事件；不完整事件不评分，缺分母不判通过 |',
        '', '## 四分流与缺测分母','',
        '下表为去重的多标签问题账，可重叠，不得将四列相加作为记录数。区间完整覆盖原始光学行；工程适配和模型/元数据限制可与局部缺测并存。',
        '', '| 分流 | 记录 | 区间 | 光学帧 |','|---|---:|---:|---:|']
    for k,name in enumerate(('真脏/光学—力硬冲突','观测不完备','已修复工程适配','模型/元数据限制'),1):
        x=s['four_flow'][str(k)];lines.append(f"| {k}. {name} | {x['records']} | {x['intervals']} | {x['optical_frames']:,} |")
    lines+=['','“真脏/硬冲突”表示存在需隔离核查的证据冲突；不能仅凭此断言传感器损坏。原始记录不删除，局部缺测不扩大为整条静默剔除。','',
        '| 未评分原因（允许重叠） | 光学帧 |','|---|---:|']
    lines += [f'| {k} | {v:,} |' for k,v in s['unscored_reason_frames'].items()]
    lines+=['','## 逐板空载与逐人 DC','',
        '空载表单位 N；中位数为逐试次中位数的中位数，P95 为各试次绝对 P95 的最大值，漂移为试次内 1 秒窗中位数范围的最大值。全部六通道及试次内外范围见摘要/外盘，非单一全局零点估计。','',
        '| 人/板 | 空载原生样本 | F竖直中位数 | 最大绝对P95 | 最大窗漂移 | >20 N冲突样本 |','|---|---:|---:|---:|---:|---:|']
    for a in s['actors']:
        for p in a['baseline']:
            lines.append(f"| {a['actor_id']}/{p['plate']} | {p['native_empty_samples']:,} | {fmt(p['median_of_trial_medians'][1],3)} | {fmt(p['maximum_trial_absolute_p95'][1],3)} | {fmt(p['largest_within_trial_window_median_range'][1],3)} | {p['positive_empty_conflict_samples']} |")
    lines+=['','光学空载候选中仍出现 >20 N、甚至数百 N 的板力；这些是须核查的光力冲突，不能直接解释成硬件零漂。未测身体/物体支撑、几何代理与测量元数据仍可能参与，表中最大窗漂移也不等于已经识别出的传感器漂移。','',
        '| 人 | 静态族帧/五板Fz/BW | 全动作准静止帧 | 五板原始Fz/BW | 光学占用板Fz/BW | 同试次严格空载去偏对照 | 父模型质量超额/BW |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in s['actors']:
        lines.append(f"| {a['actor_id']} | {a['static_family_Fz_bw']['finite']}/{fmt(a['static_family_Fz_bw']['mean'])} | {a['all_quasistatic_Fz_bw']['finite']} | {fmt(a['all_quasistatic_Fz_bw']['mean'])} | {fmt(a['optical_occupied_plate_quasistatic_Fz_bw']['mean'])} | {fmt(a['strict_same_trial_empty_debiased_Fz_bw']['mean'])} | {fmt(a['parent_model_mass_excess_bw'])} |")
    lines+=['','空载去偏仅在同试次五板均存在独立空载证据时计算，N/A 表示不满足。全部五板之和包含空板测量偏置，光学占用板和闭合足分配口径不同，不能混为同一个 DC。剩余 DC 标为“采集态质量/测量元数据未分辨项”；没有独立称量，不能认定全部为鞋和衣物。局部 1 秒准静止不保证整段零漂移；整段端点同名标记位移逐区间登记在 stationarity_drift.json，摘要保留各人分布，不临时增加结果驱动的阈值。','',
        '| 人 | 光学COP外/总 | 光学距离P95 m | 模型COP外/总 | 模型距离P95 m | 冲量完整/候选 |','|---|---:|---:|---:|---:|---:|']
    for a in s['actors']:
        o=a['optical_COP'];m=a['model_COP'];lines.append(f"| {a['actor_id']} | {fmt(o['outside_fraction'])}/{o['distance_m']['finite']} | {fmt(o['distance_m']['p95'])} | {fmt(m['outside_fraction'])}/{m['distance_m']['finite']} | {fmt(m['distance_m']['p95'])} | {a['impulse_scored']}/{a['impulse_attempted']} |")
    lines+=['','COP 表的“外/总”为越界比例/有效点数。距离 P95 包含内部点的零距离，不是仅对越界点统计。完整冲量事件及 Ns 差异保存在摘要；没有完整事件时只报覆盖不足。','',
        '| 人 | 水平相关有效试次 X/Z | 相关中位数 X/Z | 完整冲量事件 | 竖直冲量差均值 BW·s | 竖直冲量差绝对P95 BW·s |',
        '|---|---:|---:|---:|---:|---:|']
    for a in s['actors']:
        c=a['horizontal_sign_correlations'];v=np.array([e['vertical_difference_bw_s'] for e in a['scored_impulse_events']])
        lines.append(f"| {a['actor_id']} | {c[0]['finite']}/{c[1]['finite']} | {fmt(c[0]['median'])}/{fmt(c[1]['median'])} | {len(v)} | {fmt(float(v.mean()) if len(v) else None)} | {fmt(float(np.percentile(np.abs(v),95)) if len(v) else None)} |")
    lines+=['','水平相关中位数为正，但相关强度有限，不宣称每条试次都通过符号检验。冲量差定义为 ∫(F竖直−mg)dt − mΔv竖直；其非零值如实保留，包含 DC 累积和端点/模型误差，不靠调体重、时间或外参消除。','',
        '## M_X 单跳派生','',
        'α=Table2/75.337；m′=αm，COM′=s·COM，I′=αs²I。s 仅取冻结既有几何比例，ulna 使用已登记 radius 比例，其余未登记体段 s=1。无拓扑、轴、耦合、约束域、锁定或附着变化；躯干/头部沿用父模型集总惯性，不给独立头颈附着添加质量体段。','',
        '| 人 | 质量kg | α | 质量绝对差kg | FK姿态×体段 | 最大位置差m |','|---|---:|---:|---:|---:|---:|']
    for m in models:
        lines.append(f"| {m['actor_id']} | {m['target_mass_kg']} | {fmt(m['alpha'],7)} | {abs(m['derived_mass_kg']-m['target_mass_kg']):.3g} | {m['native_FK_poses']}×{m['native_FK_bodies']} | {m['native_FK_max_m']:.3g} |")
    lines+=['','全部惯量正定并满足主惯量三角不等式，几何指纹一致。FK 覆盖中立姿态、每个独立坐标两端及 245 条冻结轨迹的首/中/末帧；结果仅证明此次惯性派生不改 FK，不提升解剖或动力学资格。','',
        '## 原生闭合：固定分母的滤波对照','',
        f"较慢 pilot 成本加初始化与 25% 余量，保守单 worker 全量估计 {fmt(s['predicted_full_wall_seconds']/60,2)} 分钟；2 小时规则选择 `{s['execution_mode']}`。实际所选试次累计 wall 时间 {fmt(s['measured_trial_wall_seconds_sum']/60,2)} 分钟（并行时不是整体经过时间）。最多两个 worker，每个数值库单线程。",
        '', '选择完全依据源观测与字典序；错误或大残余不换样本。缺失演员×动作族：'+json.dumps(s['missing_actor_family_cells'],ensure_ascii=False)+'。',
        '', '主表“无额外诊断低通”已在连续完整段内使用固定 Kaiser β5 多相 FIR 抗混叠降采样 2000→250 Hz，不能称完全未经处理。6/10/15 Hz 为同一 250 Hz 网格上四阶 Butterworth `sosfiltfilt`，q 独立坐标和世界固定原点 F/M 使用相同算子，依赖坐标由冻结耦合恢复。未滤 COP 比值，不裁剪越域值。原生同刻行是每 8 点直接取原始同刻，作为抗混叠敏感性对照。',
        '', '段内反射：抗混叠 reflect、每边弃 10 帧；诊断低通 odd reflection、padlen=15；再每边弃 17 帧，含两帧求导边缘。所有分支使用交集分母；unknown/源断点不跨越。数值导数在连续段内两次 np.gradient。下表 RMS/P95 为共同有效帧按 BW 或 BW·H 归一化后合并统计，不是试次 RMS 平均。保留冻结记录中的 base/full 重叠，别名不作为独立重复实验。','',
        '| 动作族/分支 | 条数/共同帧 | 线性RMS BW | P95 BW | 竖直DC BW | 水平X/Z RMS | 角RMS BW·H | ≤6/6–10/>10Hz能量比例 |','|---|---:|---:|---:|---:|---|---:|---|']
    labels={'unfiltered_antialias':'无额外诊断低通（含抗混叠）','raw_native_sample':'原生同刻采样对照','lp6':'6 Hz','lp10':'10 Hz','lp15':'15 Hz'}
    for family in ('static','walk','squat','jump','other'):
        for b in BRANCHES:
            x=s['comparison'][family][b];lines.append(f"| {family}/{labels[b]} | {x['records']}/{x['paired_frames']:,} | {fmt(x['linear_bw']['rms'])} | {fmt(x['linear_bw']['p95'])} | {fmt(x['vertical_dc_bw'])} | {vec(x['horizontal_rms_bw'])} | {fmt(x['angular_bwh']['rms'])} | {vec(x['band_fractions'])} |")
    lines+=['','| 动作族 | 无额外诊断低通：段均值能量占比 | 去均值波动占比 | 10 Hz：段均值占比 |','|---|---:|---:|---:|']
    for family in ('static','walk','squat','jump','other'):
        a=s['comparison'][family]['unfiltered_antialias'];b=s['comparison'][family]['lp10']
        lines.append(f"| {family} | {fmt(a['segment_dc_energy_fraction'])} | {fmt(a['fluctuation_energy_fraction'])} | {fmt(b['segment_dc_energy_fraction'])} |")
    lines+=['','频谱逐连续段保留 DC 做 Parseval 分账，绝不拼接缺口。段内三维均值能量与去均值波动能量严格相加；不同段的均值能量不是全局单一 DC。频谱分辨率不足 4 Hz 的短段数保存在逐试次收据。滤后高频下降只支持求导敏感性，不证明全部高频都是噪声；剩余低频还混合运动学、接触、质量/BSIP、测量元数据误差，不能直接叫作 BSIP 误差。',
        '', '旧 v347（static .140、walk .183、squat .150、jump .335 BW）仅为非配对历史参照；本轮演员、区间、求导及力接口不同，不据此计算改进率。',
        '', '## 发布方、别名与未满足项','',
        f"保留 {len(s['alias_pairs'])} 个 base/full 候选配对；原始帧交集上的光学/力一致性见摘要，253 行不去重删除。发布方只读四人已解码 .npz，保留相对变体路径，按演员×动作族字典序取首个同名可核验配对。其数组为实验室 Z-up；本轮原生数组为 OpenSim Y-up。无已认证的物理时钟/板ID，峰值仅为整段同名幅值对照，不能声称配对着地峰衰减或板切换延迟；不拟合偏移。发布方无自由矩不补造，B3D 不作真值。",
        '', '下表只并列整段独立最大值；时钟未认证，配对峰值比、板切换及峰衰减均为不可比较（N/A）。',
        '', '| 人/动作族 | 原生整段峰N | 发布整段峰N | 配对比值 | 自由矩 |','|---|---:|---:|---:|---|']
    for group in s['publisher']:
        for p in group['samples']:
            if 'peak_ratio' in p:lines.append(f"| {p['actor_id']}/{p['family']} | {fmt(p['native_peak_total_vertical_N'],2)} | {fmt(p['publisher_peak_total_vertical_N'],2)} | {fmt(p['peak_ratio'])} | {p['free_moment_available']} |")
            else:lines.append(f"| {p['actor_id']}/{p['family']} | N/A | N/A | N/A | 无可核验同名配对 |")
    failures=sum(sum(r['failures'].values()) for r in s['records']);over=sum(sum(r['domain_overshoots'].values()) for r in s['records'])
    lines+=['',f"所选未完成记录 {len(s['missing_selected_records'])}；有共同有效帧 {s['records_with_paired_frames']} 条，无共同支持 {s['records_without_common_support']} 条。原生数值失败涉及 {s['native_failed_records']} 条 / {failures} 分支帧次，越域涉及 {s['domain_overshoot_records']} 条 / {over} 分支帧次。越域值保存在数组，标无效且不裁剪。分母扣除、短段、来源缺测和未覆盖动作族均不得解释为通过。",
        '', '## 回归、访问验收与复跑','',
        f"唯一 pytest 通过 **{s['tests']['pytest_unique_passed']}**（原有 {s['tests']['prior_unique_passed']} + 新增 {s['tests']['new_unique_passed']}），失败 {s['tests']['failed']}；{s['tests']['skipped']} 项封存测试继续不运行、不计通过。前端 **{s['tests']['frontend']['counts']['pass']} 项通过**，{s['tests']['frontend']['counts']['skipped']} 项 HTTP 快照测试继续跳过；无依赖安装、无看板重启、无历史 runner 启动。",
        '',f"访问验收：{s['access']['trace_files']} 份跟踪，{s['access']['full_path_traces']} 份完整路径跟踪，违规 {s['access']['violations']}；{s['access']['preserved_assets']} 个冻结/源输入哈希保持一致。{s['access']['initial_trace_limitation']}",
        '',f"历史拒入夹具另有 {s['access']['historical_synthetic_main_probes']} 次对主树下不存在占位路径 should_never_exist 的 lstat（均 ENOENT，无文件打开/写入），逐次留在访问账本；已改为写路径解析前拒绝，并将夹具移到 /synthetic。真实封存 payload 访问、主树/旧产出文件写入、共同演员数据根枚举均为零。stdout 管道 fd 别名按其 -yy 实际目标核验，不误算为文件写入。",
        '', '初次开发检查出现过原生力 socket/Stage 类型、NumPy 帧号 JSON 序列化、外力导出测试初始化次序及前端默认 reporter 格式错误；均保留失败记录并修复。首次联合回归 6 项失败：3 项是输出别名创建的守卫误判，3 项是既有依赖测试被同进程历史测试导入污染；分别修复守卫、按既有目的在新进程检查依赖，保留全部断言并补跑通过。架构测试仅扩展本代追加路径白名单。源审计重试未改变科学阈值，最终源码对全部 253 条解码和接触字段逐项重放一致。测试拒入使用合成路径/夹具，不访问真实封存内容。前期只读规划曾超出指定范围查看主树旧 X 源码，已向用户披露；实施阶段不导入或读取该管线。',
        '', '使用固定解释器与四项单线程变量，运行包装器自动启用 `strace -f -s 4096 -yy -e trace=%file,getdents64` 并把 stdout、临时文件、缓存、默认日志定位到外盘。核心复跑顺序：',
        '', '```bash',f'cd {ROOT}',
        'bash scripts/run_s8_core1.sh /home/heinrich/MorionGen-k2-handoff/python/scripts/s8_core1_prepare.py',
        '# 以下均以 /home/heinrich/MorionGen-k2-handoff/python/scripts/ 为前缀：',
        '# s8_core1_models.py → s8_core1_audit.py --actor han/s001（四演员，最多两个并发）',
        '# s8_core1_evidence.py → s8_core1_replay.py → s8_core1_stationarity.py → s8_core1_schedule.py pilot',
        '# 按 closure_pilot_plan.json 运行 s8_core1_closure.py --actor ... --motions ...',
        '# s8_core1_schedule.py schedule → s8_core1_closure.py --actor ...（四演员）',
        '# s8_core1_regression.py --scope all → s8_core1_regression.py --scope catalog -k catalog',
        '# s8_core1_frontend.py → s8_core1_accept_tests.py → s8_core1_manifest.py',
        '# s8_core1_access_audit.py → s8_core1_summary.py',
        '```',
        '', '既有外盘证据采取不可覆盖/可验证恢复语义；正式复跑另行登记输出代次，不能靠删除旧结果制造一条无失败历史。',
        '', '规范来源：[C3D Type-4](https://www.c3d.org/HTML/Documents/forceplatformtype.htm)；坐标及换点实现参照 [ezc3d ForcePlatforms](https://raw.githubusercontent.com/pyomeca/ezc3d/master/src/modules/ForcePlatforms.cpp)。发布方处理脚本的只读哈希在 source_evidence.json 中。']
    (OUT/(TITLE+'.md')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
