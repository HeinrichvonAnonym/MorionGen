"""Small committed Chinese report; arrays, complete ledgers and HTML stay external."""
import json
from x_tipping_access import *

NAME='20261201_x_tipping_injection_dev'

def number(v,d=3):return '—' if v is None else f'{v:.{d}f}'
def cell(r):
    if not r:return '— (n=0)'
    return '/'.join([number(r['auc']),*[number(r[k]*100,1) if r[k] is not None else '—' for k in ('fp','fn','loo_fp','loo_fn')]])+' ('+str(r['n'])+')'

def main():
    a=read(OUT/'analysis.json');v=read(OUT/'native_acceptance.json');t=read(OUT/'tests/regression_acceptance_delivery.json');ui=read(OUT/'tests/html_final_check.json');front=read(OUT/'tests/frontend_result.json');audit=read(OUT/'access_acceptance_closed.json');review=read(OUT/'review_receipt.json')
    environment=read(OUT/'environment.json')
    def lookup(co,kernel,case,metric,split='all'):
        return next(r for r in a['tables'] if (r['cohort'],r['kernel'],r['case'],r['metric'],r['split'])==(co,kernel,case,metric,split))
    ankle=[r for r in a['geometry'] if r['case'].startswith('ankle')]
    compression=[lookup(co,'J','compression_2.0','joint6') for co in ('R_K','six_rotation','position_only')]
    lumbar_single=[lookup('R_K','J','lumbar_lateral_35',metric,'single') for metric in ('force','moment_com','joint6')]
    conclusions=dict(A_targets_reached=sum(r['target_reached'] for r in ankle),A_requested=sum(r['routes'] for r in ankle),A_zero_fallbacks=sum(r['zero_fallback_routes'] for r in ankle),A_max_angular_injection_step_deg=max(r['A_angular_injection_step_max_deg'] for r in v['actors']),foot_geometry_auc_values=sorted({r['auc'] for r in a['tables'] if r['metric']=='geometry'}),universal_moment_or_6D_superiority_supported=False,A_full_inevitable_fall_benchmark_achieved=False,compression_2x_J_6D=[{k:r[k] for k in ('cohort','n','auc','fp','fn','loo_fp','loo_fn')} for r in compression])
    summary={**a,'tables':[{k:v for k,v in row.items() if k!='folds'} for row in a['tables']],
        'native_acceptance':v,'tests':t,'frontend':front['counts'],'html':review,'html_script_check':ui,'environment':environment,'conclusions':conclusions,
        'access':{k:value for k,value in audit.items() if k!='traces'},
        'limitations':['A is an articulated legal COM-axis lean, not guaranteed rigid rotation; requested and actual angles differ, all intended samples including zero-angle fallback failures remain in denominators. Main AUROC measures intended injection discrimination, not a certified inevitable-fall benchmark. Finite-iteration closed-chain failure is not a proof of global geometric infeasibility.','COM outside a support hull alone is not proof of inevitable tipping during dynamic motion. Time compression alone is also not proof of physical impossibility. The frozen predictors impose contact constraints, not muscle capacity bounds.','IK objective uses a 20-body analytic COM proxy; final COM, achieved angle and all dynamics use all 22 native bodies.','Local browser disabled in Work settings; offline script controls/canvas numeric calls verified in a synthetic DOM, no real-browser screenshot claimed.','Geometry judge measures spatial-frame displacement, not time-normalized foot velocity.','Small window counts make exact 5% empirical FP impossible; actual FP and held-out-actor FP are reported.'],
        'evidence':{k:asset(OUT/p) for k,p in dict(protocol='protocol.json',implementation='injection_implementation_v2.json',registration='registration.json',environment='environment.json',paired_scores='paired_route_scores.json',full_results='analysis.json',coverage='scoring_coverage.json',native_details='native_acceptance_details.json',unscored='unscored_windows.json',access='access_acceptance_closed.json').items()}}
    raw=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(raw.encode())>=500000:raise ValueError('summary_500KB_limit')
    (OUT/(NAME+'.summary.json')).write_text(raw)
    lines=['# X-Tip：Han KX-dev 物理缺陷增强实验','',
      '基于 `74845b1c`，仅在 `codex/k2-0-handoff` 工作树实施。四位演员 s001/s002/s004/s006；R_K、Arm C 六旋转与两纯位置基线。冻结 J=`minimum_joint_moment_temporal/0.0001`，L=`legacy/0`，μ=0.8；模型 XML、KX 清单及预测代码字节不变。S6 / K2.0 重跑均为 0，`force_eligible=false`、`X_qualified=false`。','',
      f'固定 16 个历史窗中排除 4 个非平地 chair 窗，保留 12 窗 × 9 路 × 14 配置 = 1,512 例（含 control）。完成 {a["completed_cases"]} 例，原生数值失败 {a["native_failure_frames"]} 帧；未评分的汇总行 {a["unscored_pooled_rows"]} 条见外盘账本，不补零、不换窗。原生根部 ID 与逐体段 Newton–Euler 需求抽查的最大分量绝对差为 {a["native_identity_max"]:.3e}（力分量单位 N，力矩分量单位 Nm）。','',
      f'**主要结论：足部几何指标对这些意向扰动的 AUROC 均为 0.500；物理残余的判别力依输入通道和扰动而变，未发现力矩或 6D 普遍优于合力的结论。A 仅 {conclusions["A_targets_reached"]}/{conclusions["A_requested"]} 个请求达到目标，{conclusions["A_zero_fallbacks"]} 个回退到 0°，因此本轮没有构成完整的“必然倾倒”测试集。** A 的相邻帧角坐标注入增量最大达 {conclusions["A_max_angular_injection_step_deg"]:.3f}°，应结合页面优先审查，不能把残余全部解释为纯静态倾覆。','',
      'J 的 2× 时间压缩 6D AUROC（R_K／六旋转／两位置）为 '+ '／'.join(number(r['auc'],4) for r in compression)+'；跨演员实际 FP%／FN% 分别为 '+ '；'.join(number(r['loo_fp']*100,1)+'／'+number(r['loo_fn']*100,1) for r in compression)+'。这些不是精确 5% FP 的实验：每组只有 12 个窗口，95% higher 经验阈值实际取干净最大值。完整 J/L、全部幅度和两类支撑表如下。','',
      'R_K／J 的腰椎侧倾 35° 单支撑对照仅有 '+str(lumbar_single[0]['n'])+' 个有效窗口；力／COM 力矩／6D AUROC 为 '+'／'.join(number(r['auc'],3) for r in lumbar_single)+'，跨演员 FP%／FN% 分别为 '+'；'.join(number(r['loo_fp']*100,1)+'／'+number(r['loo_fn']*100,1) for r in lumbar_single)+'。本轮不能据此主张单支撑侧倾已被稳定检出。','',
      'A 类采用双脚完整位姿约束与踝／髋／骨盆／腰椎合法组合，终点按 COM—足底枢轴向量的实际倾角定义，不能称为每个体段的刚性整体旋转。请求档位与实际达到值分开列出；大倾角未达到即标失败。主表保留包括 0° 回退在内的所有意向注入，因此其 AUROC 不是已认证“必然倾倒”样本集的判别率。有限迭代未找到合格解不等价于证明整个合法坐标域无解。原始弱枢轴约束试运行仅改变了骨盆角度，已保留在 `runs/`，不进入正式 `final_runs/` 统计。修正的是注入几何，不是 J/L 或评分阈值。','',
      'COM 越界仅是静态支撑几何描述；动态窗口是否接触锥内可平衡由力／力矩残余衡量。不得把所有请求的倾倒样本称为“必然倾倒”。闭链优化的解析 COM 代理不含两块髌骨；输出的 COM、实际倾角与 NativeDemand 均包含模型全部 22 个体段。可视骨架由 18 个原生骨段原点与 2 个冻结头颈附着点组成，没有新增头颈质量体段。','',
      '时间压缩也不自动等于物理不可能：冻结预测器约束接触 wrench，并未施加肌肉能力上界。低残余只说明在这些接触约束下容易平衡，不能据此认证完整生物力学可行性；所有表按登记的意向扰动标签计算。','',
      '## 实现与分母','',
      f'固定 Python：`{environment["python"]}`；OpenSim `{environment["opensim"]}`，NumPy {environment["numpy"]}，SciPy {environment["scipy"]}；OMP／OpenBLAS／MKL／NumExpr 四项线程变量均为 1。未装包，OpenSim 默认文件 sink 在 bootstrap 中关闭。','',
      '本轮实际协议由外盘初始 `protocol.json` 与后续、正式批次前锁定的 `injection_implementation_v2.json` 共同定义；两者均保留原字节。提交的准备脚本直接登记最终方法及两份科学执行文件的 SHA，供后续新输出根复跑使用，不回写本轮证据。','',
      '原始 q 保持原生 XML 域、膝 ≤140°、距下锁定；只修改注入轨迹，不修改模型。B 仅修改腰椎单轴，C 的 q 逐帧完全相同、物理 dt 除以 1.5 或 2。每条轨迹采用原生 NativeDemand 与既有分段五点求导。250 Hz 同网格、四阶 10 Hz 零相位预滤波作用于线性需求与关节力矩，输出零次滤波；C 的高于 250 Hz 需求先作分段 Kaiser5 抗混叠。源缺口、导数边缘及滤波反射标记保留。','',
      '足底轮廓沿用冻结的 rigid_shoe_attachments 鞋轮廓代理，不声称真实压力边界；活跃接触沿用鞋轮廓顶点最低高度 ≤0.02 m 的几何规则，单／双支撑由此划分，不等同于测力金标接触标签。COM 越界与支撑帧数均在 250 Hz 评测网格计数；原生 q、时间与六维需求另外完整保留。','',
      '物理残余分别归一化为 ||F||/BW 与 ||M_COM||/(BW·H)；两侧 wrench 都换到同一瞬时 COM，另报世界原点口径。6D=sqrt(F²+M_COM²)，没有穿地项。几何裁判为匹配空间帧的足底最大位移增量，≤1e-9 m 为数值零；不是足速裁判。','',
      '每演员每窗口先将全部六／两个方法的分数按 RMS 汇总，方法不作为伪独立样本。缺一方法则该汇总行不可评分。经验阈值取干净窗口 95% higher 分位，严格 > 阈值判异常；留一演员阈值仅使用另外三人的干净窗。下表单元格为 **AUROC / 经验 FP% / 经验 FN% / 跨演员 FP% / 跨演员 FN% (窗口 n)**；小样本的实际 FP 不保证恰为 5%。','',
      '## 固定窗口的评分覆盖','',
      '原样继承 X4.1 的 source_eligible 与 common_kinematic_support，并要求时间映射两邻点均有效。该历史观测门禁使部分步行窗覆盖稀疏；本轮未因结果扩大掩码。下表为 R_K control 的 250 Hz 覆盖；完整 108 路及逐配置共同有效帧数分别见 scoring_coverage.json 和 paired_route_scores.json。','',
      '|演员／窗口|动作族|网格帧|共同有效帧|单／双支撑帧|腾空帧|','|---|---|---:|---:|---:|---:|']
    for r in a['reference_window_coverage']:lines.append('|'+ '|'.join([r['actor']+'/'+r['window'],r['family'],str(r['control_grid_frames']),str(r['control_common_frames']),str(r['control_single_frames'])+'/'+str(r['control_double_frames']),str(r['control_flight_frames'])])+'|')
    lines+=['','## 四裁判：全部固定窗口的意向注入辨识','','|通道|核|注入|纯几何|3D 力 BW|3D COM 力矩 BW·H|6D 联合|','|---|---|---|---|---|---|---|']
    tables=a['tables'];cases=[r['case'] for r in a['geometry'] if r['case']!='control']
    def find(co,case,split,kernel,metric):return next((r for r in tables if (r['cohort'],r['case'],r['split'],r['kernel'],r['metric'])==(co,case,split,kernel,metric)),None)
    for co in ('R_K','six_rotation','position_only'):
        for kernel in ('J','L'):
            for case in cases:lines.append('|'+ '|'.join([co,kernel,case,*[cell(find(co,case,'all',kernel,k)) for k in ('geometry','force','moment_com','joint6')]])+'|')
    lines+=['','## B 类单／双支撑拆分','','|通道|核|注入|支撑|纯几何|3D 力|COM 力矩|6D|','|---|---|---|---|---|---|---|---|']
    for co in ('R_K','six_rotation','position_only'):
        for kernel in ('J','L'):
            for case in [c for c in cases if c.startswith('lumbar')]:
                for split in ('single','double'):lines.append('|'+ '|'.join([co,kernel,case,split,*[cell(find(co,case,split,kernel,k)) for k in ('geometry','force','moment_com','joint6')]])+'|')
    lines+=['','## 贴地与原生 FK 核验','','FK 数值为 18 个可视骨段原点对原生 OpenSim 的最大坐标差；足跟／趾骨与鞋轮廓另逐帧对照。实际 FK 分母仅计有限原生需求帧，足部比较还要求对应 control 帧有效；这些帧次包含重复配置，不是独立源帧数。A 是逐帧合法组合，角坐标增量的时序变化亦会产生动力学响应，不能把其全部残余都归因于静态 COM 越界。','','|演员|例数|请求原生帧次|实际 FK／足部帧次|足最大漂移 m|悬空增量 m|穿地增量 m|位移滑移增量 m|FK 往返 m|域／锁违规|A 达到目标 / 请求|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in v['actors']:lines.append('|'+ '|'.join([r['actor'],str(r['cases']),str(r['native_frames']),str(r['native_fk_frames'])+'/'+str(r['foot_comparison_frames']),*[f'{r[k]:.3e}' for k in ('foot_drift_max_m','suspension_increment_max_m','penetration_increment_max_m','slip_increment_max_m','fk_max_m')],str(r['domain_violations'])+'/'+str(r['locked_violations']),str(r['A_target_reached'])+'/'+str(r['A_planned'])])+'|')
    lines+=['',f'非有限坐标 {sum(r["nonfinite_coordinates"] for r in v["actors"])}；原生坐标域的未截断最大越界值 {max(r["domain_excess_max"] for r in v["actors"]):.3e}（坐标原单位，m 或 rad；违规计数的浮点容差 1e-10）。锁定坐标按精确值核验。A 的角度指实际全身 COM—枢轴倾角增量，B 指实际施加的单轴腰椎坐标偏移；两者不混称为相同的整身刚性旋转。']
    lines+=['','A 类角坐标注入增量的相邻原生帧最大变化（排除源断口）：'+ '；'.join(r['actor']+' '+number(r['A_angular_injection_step_max_deg'],4)+'°' for r in v['actors'])+'。完整 P95、逐例实际倾角和触界尝试留在外盘。','','|请求配置|达到目标 / 路数|实际逐帧倾角范围 °|A 零角回退路数|单支撑 COM 越界 / 帧|双支撑 COM 越界 / 帧|','|---|---:|---:|---:|---:|---:|']
    for r in a['geometry']:lines.append(f'|{r["case"]}|{r["target_reached"]}/{r["routes"]}|{number(r["tilt_min"])}–{number(r["tilt_max"])}|{r["zero_fallback_routes"]}|{r["outside_single_frames"]}/{r["single"]}|{r["outside_double_frames"]}/{r["double"]}|')
    lines+=['','五项约束按原始审计值列出；0.0000 显示不掩盖数值上界：','', '|核|负法向 N|摩擦锥 N|COP 越界 m|自由矩 Nm|非活跃脚 wrench|缺失预测帧|','|---|---:|---:|---:|---:|---:|---:|']
    for k,r in a['constraints'].items():lines.append('|'+ '|'.join([k,*[f'{r[f]:.3e}' for f in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')],str(r['missing_frames'])])+'|')
    lines+=['','## COM 与世界原点力矩分开报告','','以下是窗口 RMS 的平均值，单位 BW·H；世界原点口径会混入合力误差的力臂效应。','', '|通道|核|注入|COM：干净 → 注入|世界原点：干净 → 注入|','|---|---|---|---:|---:|']
    for co in ('R_K','six_rotation','position_only'):
        for kernel in ('J','L'):
            for case in cases:
                vals=[]
                for metric in ('moment_com','moment_world'):
                    r=find(co,case,'all',kernel,metric);vals.append('—' if r is None else number(r['clean_mean'],5)+' → '+number(r['defect_mean'],5))
                lines.append('|'+ '|'.join([co,kernel,case,*vals])+'|')
    lines+=['','## 回归、访问与交付','',f'合并修复复跑后的唯一 pytest 身份：{t["unique"]}，通过 {t["counts"].get("passed",0)}，明确跳过 {t["counts"].get("skipped",0)}，失败 {t["counts"].get("failed",0)}；新增 {t["new_tests"]} 项。前端 {front["counts"]["pass"]} 通过、{front["counts"]["skipped"]} 原有可选测试跳过。首次失败及修复日志均保留，未覆盖。', '',
      f'访问审计覆盖 {audit["trace_count"]} 份关闭 trace（含失败工程尝试、子进程及回归）：封存／主树内容违规和外盘根外计算写入合计 {audit["total_violations"]}；截断 {audit["truncated"]}，未解析系统调用 {audit["unresolved"]}；{audit["preserved_inputs"]} 个冻结输入 SHA 不变。另明确披露共享 Git 寻址时对主树根目录的元数据查询 {audit["shared_git_ancestor_metadata_probes"]} 次；它们不是主树 WIP 文件读取，不能表述为“主树路径完全零探测”。代码、报告落盘与用户要求的 Git 提交属于开发操作，独立于计算输出守卫。','',
      '用户追加授权后，31 项既有外部夹具／跨数据集元数据回归已恢复；仅 3 项 Han KX-test 原始标定测试继续封存。允许读取的历史聚合元数据不授权跟随封存演员的任何模型、轨迹或测力资产。跳过身份及理由完整列在摘要 tests.skips；既有断言与冻结代码没有改动。','',
      f'离线单文件页面：`{review["html"]["path"]}`，覆盖 {review["windows"]} 条可视轨迹（{review["unique_source_windows"]} 个固定源窗口）、{review["clips"]} 个配置，3D 每配置最多 125 个显示帧，残余曲线保留完整 250 Hz 数据；包括全部 R_K，以及预先指定的 low_dynamic ardy／motionlcm 代表。全部重数组另存外盘。页面无外链，保留双脚支撑面、完整骨架、COM 投影、J 的 COP／GRF、双残余曲线和实际倾角。控件、物理播放时钟、骨架画布边界与全部绘图数值通过合成 DOM／canvas 执行检查；Work 设置禁止本地浏览器，未声称真实浏览器目视验收。','',
      f'完整逐路分数、所有跨演员阈值、未评分分母、原生核验、SHA 注册和 trace 均位于 `{OUT}`。Git 仅包含新增代码、测试、本报告和小于 500 KB 的摘要。','']
    (OUT/(NAME+'.md')).write_text('\n'.join(lines));print('summary bytes',len(raw.encode()),flush=True)

if __name__=='__main__':main()
