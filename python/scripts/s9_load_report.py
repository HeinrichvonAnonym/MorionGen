"""Render the requested concise audit, retaining explicit missing denominators."""
from collections import Counter
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import OUT,read,write

NAMES={'reference_gold':'Chain1 R+GRF','degraded_gold':'Chain2 F_K+GRF','degraded_J':'Chain3 F_K+J','degraded_L':'Chain3 F_K+L'}

def fmt(x,d=4):return 'N/A' if x is None else f'{x:.{d}f}'
def tab(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def mean(row,field,key,kind='successful_common'):return row[kind][field][key]['mean']

def main():
 s=read(OUT/'summary.json');d=s['denominators'];k=s['knee_by_subject_family'];o=s['OrthoLoad'];tests=s['tests'];a=s['access'];timing=s['timing'];parts=[]
 parts += ['# S9-Load / X5：GC 膝接触力与 OrthoLoad 椎体负荷审计','',
 '膝力与 L5/S1 的最终业务措辞均为 **“仅为 evalkit 测得量”**。本轮不签发动力学或解剖资格；`force_eligible=false`、`X_qualified=false`。有效对照只接纳四分支共同成功的 SO 样本；失败输出仅列诊断，不计通过。','',
 '## 事前协议与执行边界','',
 '协议 SHA-256：`'+s['protocol']['sha256']+'`。在首条真实 JRF 前锁定：窗口 RMSE ≤0.50 BW、峰值绝对误差 ≤0.75 BW、峰值相对误差 ≤20%、r ≥0.80、reserve RMS ≤5 Nm / 峰值 ≤25 Nm、SO 失败率 ≤5%，并要求四位独立受试者和可用核心动作覆盖。以上是工程参照界值，全部合取；缺证据不通过，不是临床标准。L5 相对排序预登记 ρ ≥0.80、倍率相对误差 ≤30%、至少两患者及三类共有活动；不验证绝对 N。','',
 'J 固定为 `minimum_joint_moment_temporal/0.0001`，L 为 `legacy/0`；v3 偏置锥 `μ=0.8, f_floor=0.005, τ0=0.02 s`，需求先做 10 Hz 匹配低通，输出不再滤波。Fmax、最优肌纤维长度、肌腱松弛长度、羽状角及 SO 指数 2 均未改变；knee ≤140°，subtalar 锁定。','',
 '原 2 小时上限由用户在运行中明确扩展为“允许固定面板超出 2 小时，直到全部分支完成”。仍最多两个数值 worker、四项数值库单线程；每个受试者×可用核心动作族按字典序取首条，缺少上下文或原始观测的原因在选择前登记，不因负荷误差或 SO 失败换样本。','',
 tab(['Timing pilot','实耗 s','分支完成/尝试','SO 输出样本（四链合计）','SO/JRF 每样本 s'],[[p['trial'],fmt(p['elapsed_seconds'],1),str(p['branches_completed'])+'/'+str(p['branches_attempted']),p['SO_output_samples'],fmt(p['seconds_per_SO_output_sample'],3)] for p in timing['pilots']]),'',
 f"按较慢 pilot 的每样本成本、初始化余项和 25% 余量估算，{d['GC_numerical_eligible_records']} 条来源预选记录在理想双 worker 调度下约需 {timing['idealized_full_two_worker_seconds']/3600:.2f} 小时。该数是原始来源与 SO 短段条件下的调度分母，不代表这些记录均已通过抗混叠后的评分上下文核验。参考 IK 已预先准备，未计入估算；窗口初始化和负载不均还可能增加耗时。用户批准延时发生在慢 pilot 完成前；固定面板按来源规则选定，随后未换样本。",'',
 '## 来源、同步与分母','',
 tab(['来源层','记录/帧','解释'],[
 ['GC Phase A 保留',172,'Comp1/3/4/5/6 layout1；C2 35 条 FAIL 与 54 个隔离成员未恢复正式资格'],['膝力配对候选',136,'逐条保留单位、时钟、外力表达和未测支撑原因'],['源观测完整',str(d['GC_source_observed_records'])+' 条 / '+str(d['GC_source_observed_frames'])+' 帧','不使用负荷残余门禁'],['来源预选（未等同于最终评分合格）',d['GC_numerical_eligible_records'],'原始来源与 SO 短段条件下的预选；纠正后滤波上下文仅在固定面板逐条核验'],['固定面板',str(d['GC_selected'])+' 条 / '+str(len(d['GC_selected_subjects']))+' 人','JW 在 Comp1/4 合并聚类'],['完成与共同成功',str(d['GC_completed'])+' 条 / '+str(d['GC_common_success_samples'])+' SO 样本','样本分母保留失败与边界账，不将成功子集当总体通过率']]),'',
 tab(['届','配对','源合格记录','源合格帧'],[[r['competition'],r['paired'],r['observed'],r['frames']] for r in s['source_by_collection']]),'',
 'Comp1/4 四传感器仅提供轴向载荷与内/外侧分室，不将缺失剪力置零以伪造总力范数。Comp3/5/6 六轴 eTibia 使用 lbf→N（4.4482216152605）和 inch·lbf→Nm（0.1129848290276167）。原生 OpenSim 为 Y-up；实验室 Z-up 映射为 `(x,z,-y)`。eTibia +Z 为胫骨托盘下向压缩；未独立认证植入物安装旋转，`-native tibia Fy` 仅作为轴向压缩代理，总力范数单独报告。','',
 '保持原始绝对时间，不归零时钟、不拟合时延。同步 GRF 的 COP 为 mm；Comp1 Mz 为 Nmm，其余同步 Tz 为 Nm；力矩统一换至世界原点。原始设备 Nmm 力矩经换点与同步 Tz 的同刻核对如下；Comp5 的时钟/发布处理差异未由波形偏移消除。','',
 tab(['届','Tz RMS Nm','最大 Nm','竖直力 RMS N'],[[r['competition'],fmt(r['Tz_error_rms_Nm'],7),fmt(r['Tz_error_max_Nm'],6),fmt(r['vertical_force_rms_N'],6)] for r in s['unit_audit']]),'',
 'Comp3/4/5 使用原生 C3D 板角点。无独立板轮廓的 Comp1/6，仅在一脚具有独立光学腾空证据、另一脚可接触且唯一板承载 >20 N 时允许唯一归属；双脚同板/跨板/座椅/手支撑/缺测保持未知。COP 落入鞋部标记凸包仅留作条件性诊断，不作最近邻分配。足部空载零只由独立腾空证据支持。完整 136 行原因账见摘要 `paired_ledger` 和外盘来源账。','',
 '另对认证配对试次的原生 C3D 参数逐条复核所用 collection 板角点；保留源成员 SHA 与压缩包 SHA，不修改面板或门槛。结果如下（`identical` 表示角点数值完全一致）：','',
 tab(['届','原生板角点核对'],[[r['competition'],str(r['status_counts'])] for r in s['plate_geometry_by_collection']]),'',
 f"角点最大差异 {s['plate_assignment_check']['max_corner_error_m']:.3e} m。使用逐试次角点重新计算相同的严格多边形包含判据，在 {s['plate_assignment_check']['frames']} 个源帧中有 {s['plate_assignment_check']['changed_predicates']} 个足—板包含结果变化，涉及 {s['plate_assignment_check']['changed_frames']} 帧；没有增加几何容差或改变接触门槛。",'',
 '## 固定肌骨适配与三链结果','',
 '五个模型从固定 Rajagopal2023 和 Phase A 七段几何单跳派生，按独立人体质量缩放惯性。Comp1/3/4/5 的质量/身高来自发布方说明；Comp6 的 70 kg / 1.72 m 来自[第六届受试者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6056185/)。缺失上肢使用模型中立约定，未创造新头部质量。肌肉路径继承、关节耦合平移未按骨级解剖重新认证，表面关节中心与躯干惯性均是明确限制。','',
 '初版适配将表面局部坐标系直接当作原生骨段坐标系，已停止并完整保留为工程失败证据；没有用于正式归因。修正版只用冻结近端—远端关节连线的最小旋转转换标记模板，未读取负荷来估参。其剩余参考标记拟合误差仍单列；这些误差不能归入肌肉共收缩一项。','',
 tab(['受试者/届','试次','动作','整条参考 IK marker RMS 均值 m','源帧','共同网格帧','共同成功 SO'],[[r['subject']+'/'+r['competition'],r['trial'],r['family'],fmt(r.get('reference_marker_rms_m',{}).get('mean')),r['source_frames'],r.get('common_grid_frames','N/A'),r.get('common_SO_success_samples','N/A')] for r in s['trials']]),'',
 tab(['试次','原生分支可用/所需','补算/复用','原生分支异常','SO 输出样本（四链合计）','SO 失败样本（四链合计）','指标有效样本'],[[r['trial'],str(r.get('native',{}).get('branches_completed',0))+'/'+str(r.get('native',{}).get('branches_attempted',0)),str(r.get('native',{}).get('branches_newly_run',0))+'/'+str(r.get('native',{}).get('branches_reused',0)),r.get('native',{}).get('branches_failed',0),r.get('native',{}).get('SO_output_samples',0),r.get('native',{}).get('SO_failed_samples',0),r.get('metric_samples',0)] for r in s['trials']]),'',
 f"指标有效样本共 {d['GC_metric_samples']}，来自 {len(d['GC_subjects_with_metric_samples'])} 名受试者；每个窗口至少三个共同成功样本。原生程序完成不代表逐帧 SO 成功。四条已选步行试次均无足够的最终滤波上下文，**未满足四人、两类动作的有效负荷指标覆盖要求**。",'',
 '参考链使用原始有效下肢标记的原生 IK；降级链序列化标准 21 关节位置输入，仅七个可观测下肢段参与冻结 K2.0，未给 K2 参考角度或未来帧。主预测链的轮廓与接触由 F_K 原生足部几何和固定静立标定高度给出，不使用动态参考接触标签。GC 适配使用单独作用域绑定，未加入冻结全局 K 资格注册表。','',
 '连续原始光学观测插值至 250 Hz。GRF 先在 1,000/1,200 Hz 原生时钟上构造世界原点六维 wrench，再用 Kaiser(5) 多相 FIR 抗混叠重采样至 250 Hz，随后做相同四阶 10 Hz 低通；不滤 COP 比值。足—板所有者在每个连续源合格区间内恒定，经断言逐条核验；独立腾空脚维持物理零。反射只使用该区间数据，不跨未知缺口、不拟合时延。','',
 '首轮工程结果曾先按光学时刻取 GRF，再低通；该路径缺少原生抗混叠，已保留但不作为主表。修正仅补跑 R+GRF、F_K+GRF 两链；原运动学、原生需求以及 J/L 的 SO/JRF 文件均校验 SHA 后复用，未重跑 K2.0 或更改外力参数。修正附录在任何纠正后 SO 结果产生前登记；数值过线界值不变。','',
 tab(['试次','抗混叠运输差异：净力 RMS BW','净矩 RMS BW·H','共同滤波上下文网格帧'],[[r['trial'],fmt(r.get('transport_difference',{}).get('net_force_rms_bw'),6),fmt(r.get('transport_difference',{}).get('net_moment_rms_bwh'),6),r.get('filter_context_grid_frames',0)] for r in s['trials']]),'',
 f"原面板控制器墙钟 {s['antialias_correction']['original_wall_seconds']/3600:.2f} h，纠正两条 GRF 链另用 {s['antialias_correction']['correction_wall_seconds']/3600:.2f} h；原 pilot 在控制器启动前已开始，参考 IK 准备不包含在该两项合计中。",'',
 'SO/JRF 保持原生 step=2（125 Hz）、同一模型、相同源支撑；内部诊断低通关闭。实测膝力的轴向分量与可用总力范数插值到同一 250 Hz 网格，在连续源支持内做四阶 10 Hz 零相位低通。正式评分在四链成功交集上，额外统一剔除每连续数值区间两端各 29 个 250 Hz 网格单元（10 个 FIR、15 个低通 padding、相当于两个 SO 样本的 4 个单元），并保留未知/短段账。短步行窗口不足以覆盖完整步态周期；无有效上下文的已选试次仍保留，不替换、不计通过。','',
 tab(['人','动作','源接触单支撑样本','源接触双支撑样本','共同成功样本'],[[r['subject'],r['family'],r['single_support_samples'],r['double_support_samples'],r['common_success_samples']] for r in k if r['chain']=='reference_gold']),'',
 '单/双支撑计数来自原始光学与板级观测标签，分母为原生 SO 输出时间支持；共同成功列另施加失败与滤波上下文门禁。动作名不替代接触证据。','']
 for field,title in [('norm','总接触力范数（仅六轴来源）'),('axial','轴向压缩代理（未认证安装旋转）')]:
  parts += ['### '+title,'',tab(['人','动作','链','有效窗口 n','RMSE BW','峰值误差 BW','峰值误差 %','r','reserve RMS/峰 Nm','SO失败率 %'],[[r['subject'],r['family'],NAMES[r['chain']],r['successful_common'][field]['rmse_bw']['n'],fmt(mean(r,field,'rmse_bw')),fmt(mean(r,field,'peak_error_bw')),fmt(None if mean(r,field,'peak_relative_error') is None else 100*mean(r,field,'peak_relative_error'),2),fmt(mean(r,field,'pearson_r'),3),fmt(r['health']['reserve_rms_nm']['mean'],2)+' / '+fmt(r['health']['reserve_peak_nm']['max'],2),fmt(None if r['health']['SO_sample_weighted_failure_fraction'] is None else 100*r['health']['SO_sample_weighted_failure_fraction'],2)] for r in k]),'']
 parts += ['每项均保留有效 n；表中误差与 r 为共同成功窗口均值，reserve RMS 为窗口均值、峰为窗口最大，失败率按原生输出样本计数加权。逐窗口与逐试次原始统计在 `scores.json`；摘要另外保留包含失败 SO 输出的 `all_finite_output_diagnostic`，该栏不用于资格或归因。','',
 tab(['人','动作','分量','RMSE 增量','配对窗口 n','Δ BW'],[[r['subject'],r['family'],r['field'],r['increment'],r['rmse_bw']['n'],fmt(r['rmse_bw']['mean'])] for r in s['paired_error_increments']]),'',
 '本轮只有 JW、PS 有可评分膝力窗口，两者参考链已出现显著幅值误差。JW 的运动学增量为负、PS 为正；负增量可能来自误差抵消，不能当作降级后准确性提高的证据。外力增量不能解释这两人的全部基线误差，但目前也无法独立拆分共收缩、肌骨适配与参考运动学的贡献。','',
 '三段增量只在相同成功支持上相减；失败、参考适配误差和缺少完整周期限制总体归因。不能把 Chain1 误差全称为“共收缩天花板”，也不能用某成功子集较小的残余替代体内负荷一致性结论。','',
 '以下只计数每个有效窗口是否同时满足预登记的七项数值界值；安装坐标系、四人覆盖及模型适配仍是独立必要条件，因此数值过线窗口不自动签发资格。','',
 tab(['链','分量','有效窗口','数值全部过线','原生输出但无指标窗口'],[[NAMES[chain],field,sum(r['numerical_bounds_only'][field]['scored_windows'] for r in k if r['chain']==chain),sum(r['numerical_bounds_only'][field]['passed_windows'] for r in k if r['chain']==chain),sum(r['numerical_bounds_only'][field]['unscored_native_windows'] for r in k if r['chain']==chain)] for chain in NAMES for field in ('norm','axial')]),'',
 '冻结预测器的五类约束最大违规值（法向力、摩擦锥、COP、自由矩、非活跃脚零载）另见摘要 `predictor_constraint_maxima`；接触约束成立本身不是体内膝力幅值准确的证据。','',
 '## OrthoLoad 同日基线与 L5/S1','',
 tab(['患者','VBR记录','测量日','合格同日基线','可评分活动'],[[p,n,sum(x['patient']==p for x in o['per_day']),sum(len(x['qualified_baselines']) for x in o['per_day'] if x['patient']==p),sum(x['scorable'] for x in o['per_day'] if x['patient']==p)] for p,n in sorted(o['patients'].items())]),'',
 '原始分母 1,221，读取 VBR 869 条/5 人，内固定器 352 条仅保留元数据。72 个患者测量日无合格安静放松站立基线，全部同日活动不可评分。8 条标题候选因明确的深呼吸、收腹、头部活动或背靠长凳而未认证为安静基线；不从其负荷最低部分另选基线。逐日日期、活动和缺失原因完整保留于摘要 `OrthoLoad.per_day`。','',
 tab(['候选','注释','未通过原因'],[[r['trial_id'],'; '.join(r['comments']),r['baseline_rejection']] for r in s['relaxed_title_rejections']]),'',
 'L5/S1 相对倍率与 Spearman ρ：**N/A**。未为缺基线的 OrthoLoad 数据构造视频姿态，未以跨日站立或最小值代替，也未把椎体置换 N 当 L5/S1 绝对真值。没有合格基线，故不额外消耗 Han/OpenCap 数据生成无法配对的 L5 排名。','',
 '## EMG：仅时序描述','',
 '同步 EMG 采用显式源时钟，去趋势、四阶 20–450 Hz 带通（仅 Nyquist 许可）、整流、四阶零相位 6 Hz 包络；不拟合电机械时延，不作力幅值金标。与原生 SO 肌群平均激活比较，每条链使用自身成功 SO 样本，因此不同链的 n 不一定相同，不能将其均值差当配对优劣。','',
 tab(['人','链','肌群','窗口 n','样本 n','r 均值','峰时差 s','窗口相位差'],[[r['subject'],NAMES[r['chain']],r['channel'],r['windows'],r['samples'],fmt(r['r']['mean'],3),fmt(r['peak_difference_s']['mean']),fmt(r['phase_fraction']['mean'])] for r in s['EMG']]) if s['EMG'] else '没有达到成功 SO 与同步包络共同支持的描述样本；EMG 指标为 N/A。','',
 '## 回归、访问与复跑','',
 f"唯一 pytest：{tests['unique_passed']} 通过 = 既有 {tests['historical_passed']} + 恢复 GC {tests['restored_Grand_Challenge']} + 新增 {tests['new_passed']}；仅 3 项 Han KX-test 跳过，不计通过。前端 21 通过（另 2 项原有可选快照测试未运行）。冻结历史科学断言未改；架构清单仅追加本轮模块，历史测试仅重定向输出和缺失路径的同 SHA 副本。",'',
 f"{s['strace_count']} 份 `strace -f -s 4096 -yy` 完整进程/子进程跟踪；封存 payload、Grouvel/LAAS、主树范围违规为 0；全历史跟踪中指定输出根外的写入打开为 {a['outside_output_writes']} 次，不能签发全程零违规。路径截断与未重构 syscall 为 0。{a['preserved_assets']} 份输入/来源凭据、{a['result_assets']} 份正式结果文件复验 SHA 一致。Python 守卫同时检查打开、目录枚举、路径探测及符号链接。",'',
 '日志事件：独立的肌肉参数测试首次实例化源模型时，OpenSim 默认 sink 以 O_WRONLY|O_CREAT|O_APPEND 打开安装目录 `RajagopalModel/opensim.log`。跟踪保留该一次违规；原 trace 仅记录文件 syscall，不能据此证明追加字节数为零。未删除或回写旧日志。已在进程 bootstrap、测试入口关闭默认 sink，复验源模型 SHA 不变。修复后测试另留原始跟踪；这不抹除历史违规。','',
 '历史 GC 六源测试按用户指示恢复，其原断言包含 Comp2 首条保留源样本：仅在独立回归恢复命令中按原 SHA 读取该一个样本并留例外凭据；未运行 C2 正式负荷计算，未恢复 C2 FAIL/隔离资格。OpenCap 只在获准历史校准测试中读取既定数据，生产流程没有读取其运动学。主树工作区未写入；除上述默认日志事件外，重产出、测试缓存及跟踪日志位于指定外盘。','',
 '复跑入口均通过 `scripts/run_s9_load.sh`；依次使用 `s9_load_docs.py`、`s9_load_restore_gc.py`、`s9_load_gc_sources.py`、`s9_load_raw_units.py`、`s9_load_unit_check.py`、`s9_load_gc_observe.py`、`s9_load_orthoload.py`、`s9_load_model.py`，再运行固定 pilot / `s9_load_panel.py`。登记抗混叠附录及实现哈希后，用 `s9_load_antialias_panel.py` 纠正两条 GRF 链，逐条执行 `s9_load_score.py --mode antialias`。原始协议登记锁须先存在，既有外盘文件按不可变结果处理；不要直接启动历史 runner。回归入口 `s9_load_regression.py`，前端 `s9_load_frontend.py`；全部结果关闭后，先执行 `s9_load_manifest.py --results`，再执行 `s9_load_access_audit.py --receipt access_acceptance_final.json`，最后运行 `s9_load_summary.py` 与 `s9_load_report.py`。本次历史日志违规导致最终审计返回非零，该事实保留于报告。','',
 '外盘完整证据：['+str(OUT)+']('+str(OUT)+')。轻量摘要保留完整四人/动作/链分母、136 行候选、72 个患者日、对照指标及来源哈希索引。']
 path=OUT/'report.md';text='\n'.join(parts)+'\n'
 if path.exists() and path.read_text()!=text:raise FileExistsError('immutable report')
 path.write_text(text);print('report bytes',len(text.encode()),flush=True)
if __name__=='__main__':main()
