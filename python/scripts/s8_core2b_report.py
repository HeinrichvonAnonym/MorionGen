"""Render compact Chinese confirmation report from immutable evidence tables."""
import json
from motiogen.evalkit.alignment.s8_core2b_access import *

STEM='20261130_s8_core2b_opencap_confirmation'
LABEL={'legacy_0':'L','minimum_contact_wrench_0.0001':'C','minimum_joint_moment_temporal_0.0001':'J','physics_0':'P'}
METRICS=('foot_force_vector_rmse_bw','foot_cop_planar_rmse_m','foot_free_moment_vector_rmse_bwh','foot_vertical_peak_error_bw','foot_impulse_error_per_bw_duration')


def fmt(x):return 'N/A' if x is None else f'{x:.4f}'
def mean(x):return fmt(x['mean'])
def mn(x):return mean(x)+' ('+str(x['n'])+')'
def mdtable(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'


def metrics(r):
    return [mn(r['five_metrics'][k]) for k in METRICS]+[mean(r[k]) for k in ('total_force_rmse_bw','total_moment_rmse_bwh','balance_force_rms_bw')]


def main():
    s=read(OUT/'scientific_summary.json');d=read(OUT/'diagnostics.json');a=read(OUT/('access_acceptance_final.json' if (OUT/'access_acceptance_final.json').exists() else 'access_acceptance.json'));tests=read(OUT/'tests/accepted_tests.json');src=read(OUT/'source_acceptance.json');reg=read(OUT/'registration.json');loaded=read(OUT/'loaded_ID_validation.json')
    lines=['# S8-Core.2b / X4.2：OpenCap 冻结后跨实验室确认','',
        '六位认证受试者的 **94/94 条保留动态试次全部完成**，共同评分 **62,450/100,248 帧**。三项冻结候选及独立 physics 对照的五类接触约束违规均为 **0.0000**；官方严格记录通过率全部 **0/94**。每种配置仍有 **197 个缺失 COP 足帧**，不豁免无限惩罚。`force_eligible=false`、`X_qualified=false`，Grand Challenge 未解锁。','',
        '建议将 **J（minimum_joint_moment_temporal，weight=0.0001）作为后续研究的优先候选**：分脚力和不对称减载幅度较好，平衡残余接近 C；这不足以签发唯一合格内核。L 的 COP、自由矩和弱腿起坐载荷方向更好，仍应保留对照。此建议不改用户已签发的三配置清单。','',
        '**冻结与来源。** 冻结清单 SHA-256 `1db509aa873b1d6d54b86b868842f30ddf080614db98023873b3550df99b8ab8`，签发早于首次 OpenCap 读取；每个正式 Python 进程重新校验清单及七个依赖代码 SHA。沿用 v3、10 Hz 预滤波、floor=0.005 BW、μ=0.8，无输出后滤波。L 保留既有四射线、力矩尺度和系数正则化常数；“0”表示未搜索行为先验权重。OpenCap 十人与旧 Uhlrich2023 重叠，此处是 Confirmation，非未见受试者盲测。','',
        'L=legacy/0；C=minimum_contact_wrench/0.0001；J=minimum_joint_moment_temporal/0.0001；P=physics/0（独立下界）。三个候选均未用本集调参。','',
        '**分母与源门禁。** 完整170行见同名摘要的 ledger；互斥计数如下。静态记录优先单列，因此除名和 FAIL 行数只计动态记录。','',
        mdtable(['处置','原始记录'],[(k,v) for k,v in s['denominator']['categories'].items()]),
        '原始光学分母 86,582 帧；正式队列原生 IK 40,170 帧；模型域失败/原生数值失败均0。94条均有评分区间。DJ主表含18条DJ与18条DJAsym，变体保存在摘要中。','',
        '源配对Mocap模型、IK、原始TRC及ExternalLoads引用94/94一致；只将Rotational坐标由度转弧度，膝beta耦合值保留原生弧度。未改模型拓扑、质量、惯量或重力，仅关闭内部肌肉/执行器。力在Y-up世界系，保留作用点y=0.006m，按 T+p×F 换到固定世界原点。角残余均指该原点的物理力矩/BW·H，非欧拉广义力矩。另对每条源轨迹首/中/末帧实际接入金标外力执行原生ID，282/282次与缓存总需求减外力一致，最大差9.1e-12，六个盆骨原生广义残余与虚功变换后的物理残余均留账。','',
        mdtable(['受试者','记录质量 kg','模型质量 kg','最小惯量特征值','准静止 F_y/BW','准静止帧'],model_rows(s)),
        '历史8条时钟量化记录完整留账，其中本队列5条：'+', '.join(src['historical_quantization_records_in_formal_cohort'])+'。最大原始序列化差约1微秒；沿用原始时钟、非零起点，未搜索延迟。坐标按原生100Hz求导/ID后插值线性需求到绝对250Hz网格；力先段内Kaiser抗混叠。“无额外诊断低通”仍含抗混叠与网格转换，并非完全未经处理。10Hz对世界原点wrench和需求使用同一四阶零相位算子，joint moment同算子；不滤COP比值，不跨unknown，反射边缘与短段保留标记。','',
        '提供文件是已处理的R/L分脚力；物理板编号/边界、未阈值化空载原始通道及双脚同板归属没有独立证据。已核对原生通道符号、第三路全零和光学/模型标记COP距离，但不能将处理后零值认证为真实板基线或漂移。六个足标记形成未经扩张的三点轮廓代理，非真实鞋底压力边界；相较Han八点代理存在源几何限制，未依据力或误差扩大轮廓。','',
        'STS第三路全零不作为椅面无支撑证据。只保留骨盆接近独立站立高度、双膝<30°、两脚有测力支撑的近直立离座后片段；**32,795个网格帧**因未测椅面支撑留在分母中。此规则无法认证整个起立过程的峰值/冲量。来源三态unknown共9,637足帧，与椅面删失可重叠，不能相加当作去重剔除数。','',
        '既有Phase A原始质量掩码全部验SHA、对齐原始时间后应用，没有读取修复轨迹。94条足标记无被标记坏帧，15条记录合计235个骨盆坏帧；这些帧不能证明离座。初轮未接掩码的产物完整保存在 initial_raw_trc_attempt，最终结果已修正。掩码补录说明曾误写14条，逐行账本与执行始终覆盖全部94条，此处更正为15。','',
        '**源原生 R_source + X_gold 闭合。** 以下是逐原始记录等权均值；P95先在各记录内计算再宏平均。力/BW，物理力矩/BW·H。','',
        mdtable(['条件(n)','无额外低通 F RMS/P95','无额外低通 M RMS/P95','10Hz F RMS/P95','10Hz M RMS/P95'],closure_rows(s)),
        'DJ的10Hz力残余均值0.6867 BW、中位数0.2981 BW，明显高于其余条件，相关试次仍全部保留。原生ID与独立牛顿—欧拉总需求的抽查一致性是接口证据，不意味着实验力闭合良好，也不能把剩余误差全部归因于惯性参数。','',
        '**冻结预测总表。** 单位依次为BW、m、BW·H、BW、BW归一化冲量；括号是有值的记录数n。F为每记录较差一脚的向量RMSE。COP/自由矩数值沿用不可变score返回口径，可能仅另一脚可定义；任何一脚缺失仍使整条官方误差无限。完整双脚定义的统计另在摘要中。峰值/冲量仅完整事件进入严格指标；仅3条有可用事件数值，两脚同时完整事件的记录更少，不能当作94条都验证。','',
        mdtable(['配置','F(n)','COP(n)','自由矩(n)','峰值(n)','冲量(n)','总F','总M','平衡F'],[[LABEL[k]]+metrics(v['all']) for k,v in s['prediction'].items()]),
        '按双脚配对RMSE而非较差一脚，L/C/J分别0.2435/0.2475/0.2357 BW。C/J平衡残余0.1324 BW，低于L的0.1767 BW，但较小残余不能代替分脚测量误差。','',
        '**单/双支撑。** 同一测量三态分区，零支撑帧另留在总分母；不将主观接触预测当作金标支撑分区。','',
        mdtable(['分区/配置','帧','F(n)','COP(n)','自由矩(n)','峰值(n)','冲量(n)','总F','总M','平衡F'],[[sub+'/'+LABEL[k],v[sub]['frames']]+metrics(v[sub]) for sub in ('single','double') for k,v in s['prediction'].items()]),
        '**步行单支撑跨实验室对照。** 仅walking/walkingTS与Han walk；下表同为逐记录较差一脚F的中位数，使用共同冻结指标。两源轮廓、观测区间和记录分布不同，不能宣称配对改善。','',
        mdtable(['配置','Han 帧 / 有效记录','Han F中位数','OpenCap 帧 / 有效记录','OpenCap F中位数'],han_rows(s,d)),
        '**七条件分拆。** STS两栏均仅上述离座后片段；观测片段峰值/冲量的描述性对照完整列于摘要，未冒充完整起立事件。','',
        mdtable(['条件/配置','帧','F(n)','COP(n)','自由矩(n)','峰值(n)','冲量(n)','总F','总M','平衡F'],[[c+'/'+LABEL[k],r['frames']]+metrics(r) for c,configs in s['conditions'].items() for k,r in configs.items()]),
        '**非正需求与COP缺失。** 每配置197个缺失足帧=125个非正需求+72个正需求但光学接触代理非活跃；未解释缺失0。逐动作/时间区间见摘要。正需求诊断不能使后72帧消失，官方门槛及缺失惩罚保持原样。','',
        mdtable(['配置','官方帧','正需求诊断帧','官方缺失COP','正需求缺失COP','官方严格通过'],[[LABEL[k],v['all']['frames'],v['positive_demand']['frames'],v['all']['undefined_COP_foot_frames'],v['positive_demand']['undefined_COP_foot_frames'],str(v['all']['strict_pass'])+'/94'] for k,v in s['prediction'].items()]),
        '**逐人配对方向。** 左脚占比采用同一合格窗口的左竖直力和/双脚竖直力和，各演员先对原始试次等权平均，再计算改型−基线。来源Asym含义为减轻左侧负荷；缺失配对保持缺失。','']
    for pair,x in s['direction'].items():
        rows=[]
        for r in x['details']:
            if r['status']!='paired':rows.append([r['subject'],'未配对','—','—','—']);continue
            m=r['metrics']['left_ratio'];rows.append([r['subject'],fmt(m['gold_delta'])]+[fmt(m['predictions'][k]['delta']) for k in list(LABEL)[:3]])
        lines += [pair+'：左脚载荷占比Δ','',mdtable(['受试者','金标Δ','L Δ','C Δ','J Δ'],rows)]
    lines += ['配对幅度及方向的汇总（峰值仅观测窗口，ML为源世界Z轴剪力）：','',mdtable(['配对/指标/配置','符号一致','Δ MAE','Δ相关r'],direction_rows(s)),
        '不对称深蹲三候选均5/5识别左侧减载；J幅度MAE0.0260，L0.0373，C0.0922。walkingTS左负荷方向均6/6，J的Δ MAE0.0020最佳；但ML剪力方向L为6/6、C/J为5/6。STSweakLegs左负荷方向L5/5、C4/5、J3/5；近直立片段不能支持整次起立的弱腿机制结论。相关性基于5或6人，只作描述，不作临床或普遍性证明。','',
        '**工程验收与边界。** '+str(tests['unique_passed'])+'项唯一pytest通过（1082历史+恢复10 OpenCap+57新增），跳过3 Grand Challenge与3 Han封存，不计通过；前端21通过、2个HTTP场景跳过。7项旧日志解析测试首轮把新输出目录名中的opencap误判成锁定载荷；只对各测试自己的合成trace文件哈希路径做适配，原有解析/拒入断言不变，7项复验通过。未改任何X4.1 v1/v2/v3源码或测试。','',
        f"访问审计：{a['full_path_traces']}份已闭合strace，封存/锁定载荷探测、主树范围违规、外盘目录外写入、共同演员根枚举均0；路径截断及未配对syscall均0。{a['preserved_assets']}份注册输入SHA不变。strace覆盖子进程；ZIP成员守卫与逐成员哈希账本补足系统调用看不到压缩成员名的限制。subject2只恢复既有历史标定测试，未进入正式确认。一次工程rg文本查看只针对已提取且获准的subject3模型，未包裹strace，不计入系统调用证明；最终审计/报告进程自身尚未闭合的trace也不计入。",'',
        '五门禁结论：冻结/输入完整性通过；源模型/原生接口通过；原始板级校准与独立归属证据不完备；观测门禁仅区间有条件成立（椅面删失保留）；预测锥约束通过但官方测量误差验收未通过。没有扩大资格或读取Grand Challenge。','',
        '**复现与证据。** 所有原始副本、数组、日志、测试缓存及初轮产物均在本轮外盘目录。固定OpenSim 4.6 Python、四项单线程；正式计算最多2个worker（全量回归并行期间1个科学worker）。入口依次为 `scripts/run_s8_core2b.sh` 包装 `s8_core2b_prepare.py → s8_core2b_source_context.py → s8_core2b_run.py → s8_core2b_source_acceptance.py → s8_core2b_diagnostics.py → s8_core2b_summary.py`；回归/前端/接受测试/访问审计后生成本报告。结果按SHA只读复用；不同内容拒绝覆盖，重算须使用本轮目录下新的版本路径。','',
        '七例可交互3D复核（时刻/视角/冻结方法切换）：['+'review3d.html'+']('+str(OUT/'review3d.html')+')。可视化不改变评分区间或门槛。','',
        '外盘证据根：`'+str(OUT)+'`。主要索引：`registration.json`、`member_reads.json`、`original_masks_audit.json`、`source_acceptance.json`、`scientific_summary.json`、`diagnostics.json`、`tests/accepted_tests.json`、`access_acceptance.json`。同名摘要保留全部170行、七条件、单/双支撑、官方/正需求以及三组逐人配对。']
    report='\n'.join(lines)+'\n';(OUT/(STEM+'.md')).write_text(report)
    summary={k:v for k,v in s.items() if k not in ('source_audits','model_audits')}
    summary['model_audits']=[{k:v for k,v in r.items() if k!='disabled_internal_actuators'} for r in s['model_audits']]
    summary['source_audits']=[{k:r[k] for k in ('actor_id','motion','condition','source_frames','grid_frames','eligible_frames','support_counts','unmeasured_chair_support_frames','clocks','quiet_frames','quiet_vertical_BW','native_ID_balance_identity_max','native_ID_checks')} for r in s['source_audits']]
    summary.update(loaded_ID_validation={k:v for k,v in loaded.items() if k!='rows'},review3d=read(OUT/'review3d.json'),diagnostics=d,tests=tests,access={k:v for k,v in a.items() if k!='traces'},source_acceptance=asset(OUT/'source_acceptance.json'),
        trace_files=[r['trace'] for r in a['traces']],recommendation=dict(research_priority='minimum_joint_moment_temporal_0.0001',unique_qualified_kernel_identified=False,retain_legacy_control=True,Grand_Challenge_unlocked=False),
        receipts={n:asset(OUT/n) for n in ('registration.json','source_acceptance.json','scientific_summary.json','diagnostics.json','original_masks_audit.json','tests/accepted_tests.json','access_acceptance.json','access_acceptance_final.json','loaded_ID_validation.json','original_quality_correction_v2.json')})
    for r in summary['source_audits']:
        for clock in r['clocks'].values():clock.pop('clock_policy',None)
    summary['trace_coverage_limit']='All formal production and regression ran through the traced launcher. One engineering rg inspection of the already-extracted authorized subject3 model was outside strace; it is not counted as syscall evidence. No sealed source was its target. Final audit/report-formatting process is excluded from its own still-open trace.'
    text=json.dumps(summary,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
    assert len(text.encode())<500000,len(text.encode())
    (OUT/(STEM+'.summary.json')).write_text(text)
    print('report bytes',len(report.encode()),'summary bytes',len(text.encode()),flush=True)


def model_rows(s):
    result=[]
    for m in s['model_audits']:
        rows=[r for r in s['source_audits'] if r['actor_id']==m['source']['actor_id'] and r['quiet_frames']];n=sum(r['quiet_frames'] for r in rows)
        result.append([m['source']['actor_id'],fmt(m['source']['mass_kg']),fmt(m['model_mass']),fmt(m['min_inertia_eigenvalue']),fmt(sum(r['quiet_frames']*r['quiet_vertical_BW'] for r in rows)/n) if n else 'N/A',n])
    return result


def closure_rows(s):
    return [[c+' ('+str(v['lp10']['records'])+')']+[mean(v[b][x+'_rms_'+u])+'/'+mean(v[b][x+'_p95_'+u]) for b in ('unfiltered','lp10') for x,u in (('force','bw'),('moment','bwh'))] for c,v in s['closure'].items() if c!='all']


def han_rows(s,d):
    return [[LABEL[k],str(d['han_walk_single'][k]['frames'])+' / '+str(d['han_walk_single'][k]['metrics'][METRICS[0]]['n']),fmt(d['han_walk_single'][k]['metrics'][METRICS[0]]['median']),str(s['walking_single'][k]['frames'])+' / '+str(s['walking_single'][k]['five_metrics'][METRICS[0]]['n']),fmt(s['walking_single'][k]['five_metrics'][METRICS[0]]['median'])] for k in list(LABEL)[:3]]


def direction_rows(s):
    return [[pair+'/'+m+'/'+LABEL[k],str(v['sign_correct'])+'/'+str(v['sign_n']),fmt(v['delta_mae']),fmt(v['delta_correlation'])] for pair,p in s['direction'].items() for m in ('left_ratio','vertical_peak_bw','ml_shear_bw') for k,v in p['summary'][m].items() if k!='physics_0']


if __name__=='__main__':main()
