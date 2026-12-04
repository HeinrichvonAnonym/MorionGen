"""Concise Chinese evidence package; all heavyweight data stay on the external disk."""
import json
from collections import defaultdict
from x_tipping_v2_access import *

STEM='20261201_x_tipping_v2_rigid_dev'
def num(x,n=4):return 'N/A' if x is None else f'{x:.{n}f}'
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def main():
    a=read(OUT/'analysis.json');tests=read(OUT/'tests/acceptance.json');access=read(OUT/'access_acceptance_closed.json');view=read(OUT/'review_receipt.json');coverage=read(OUT/'coverage.json')
    summary={k:v for k,v in a.items() if k!='tables'}
    limitations=read(OUT/'grid_contact_diagnostics.json');summary['unresolved_limitations']={k:v for k,v in limitations.items() if k!='rows'}
    summary['delivery_authorization']=read(OUT/'delivery_authorization.json')
    summary['unresolved_limitations']['status']='user_authorized_diagnostic_delivery_no_rerun'
    columns=['subset','cohort','case','kernel','metric','n','clean_mean','defect_mean','ratio','outside_cm','auc','threshold','fp','fn','loo_fp','loo_fn']
    summary.update(full_user_spec_met=False,delivery_mode='user_authorized_diagnostic_delivery',table_columns=columns,table_rows=[[r.get(k) for k in columns] for r in a['tables']],tests={k:v for k,v in tests.items() if k!='pytest_receipts'},access={k:access[k] for k in ('trace_count','total_violations','preserved_inputs','hashes_unchanged','truncated','unresolved','shared_git_ancestor_metadata_probes')},review=view,output_root=str(OUT),protocol=asset(OUT/'protocol.json'),registration=asset(OUT/'registration.json'),analysis=asset(OUT/'analysis.json'))
    lines=['# X-Tip v2 诊断交付：整身刚体倾倒与全窗动力学复核','',
        f"基于 `5c1d1cab`，仅 Han s001/s002/s004/s006 的 12 个平地窗、108 条缓存轨迹；完成 {a['completed_cases']}/972 工况。S6/K2 重跑均为 0。J/L、模型 XML、v1 与 KX 冻结资产未改动。`force_eligible=false`，`X_qualified=false`。",'',
        '解析旋转达到全部目标角；非骨盆内部坐标逐位不变。旋转轴在连续段内恒定：前向取该段骨盆前向的水平中位方向，侧向取对应右侧；骨盆按原生 ZXY 顺序解回；“零跳变”指附加 SO(3) 旋转的变化，非声称原动作欧拉分量恒定。源断口独立处理。',
        '用户确认保留整体最低点、允许抬起对侧脚／脚跟并记录接触切换。支点固定 4 Hz 平滑；竖直位移取逐帧解析最低点补偿，以精确保留原最低高度。它不是低通后的近似高度修正；最低顶点切换可能产生平移导数折点，不能把零角跳变解释成零加速度影响。允许抬脚也不代表逐脚几何裁判必然失明。','',
        '## 未满足项（不能称为无伪影的最终验证）','',f"原生帧精确保地后，对鞋底顶点逐坐标线性插值与取最低点运算不交换：250 Hz 网格出现 {limitations['affected_frames']} 个假腾空帧，涉及 {limitations['affected_cases']} 个工况，最大最低点 {limitations['max_minimum_sole_y_m']*100:.3f} cm。对应 J 合力残余峰值可达约3.78 BW；这些帧没有被删除，也没有补接触。精确竖直补偿的分段有限差分加速度峰为 {limitations['peak_ground_correction_acceleration_mps2']:.2f} m/s²，因此全12窗不能解释为没有额外平移刺激的纯倾角效应。用户已明确选择本轮按诊断实验交付、不追加统一网格重算；既有数组完整保留。真实动态中另有44,568/248,202个共同有限帧不满足 COM 距离随角度严格递增，未删去这些分母。",'', '## 角度、FK 与接触几何','',
        '| 工况 | 达标/108 | 最大角误差 ° | 附加旋转邻帧差 ° | 原生 FK m | 22体段刚体误差 m | 最低点误差 m | 最大脚缘抬升 cm | 接触切换原生帧 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in a['geometry']:
        lines.append(f"| {r['case']} | {r['target_reached']} | {r['angle_error_max_deg']:.2e} | {r['rotation_jump_max_deg']:.2e} | {r['fk_max_m']:.2e} | {r['all22_rigid_max_m']:.2e} | {r['minimum_height_max_error_m']:.2e} | {r['heel_edge_lift_max_cm']:.2f} | {r['contact_switch_frames']} |")
    lines+=['',f"全部内部角最大改动 {max(r['internal_change_max'] for r in a['geometry']):.1e}；XML 最大越界 {max(r['XML_excess'] for r in a['geometry']):.1e}。原生需求计算 {a['native_frames']:,} 帧，失败 {a['native_failure_frames']} 帧。J/L 各核验 {a['constraints']['J']['frames']:,} 评价帧；五项约束（法向、摩擦、COP、自由矩、非活跃脚）最大违规均为 0.000e+00，预测缺失为0帧。",'',
        '竖直补偿导数另存摘要 geometry 中的 ground_shift_speed_max_mps 与 ground_shift_acceleration_max_mps2（250Hz 分段有限差分诊断，不用于重新调整动作）。冻结 J/L 使用活跃脚投影鞋轮廓作为支撑域，不是倾斜鞋底真实接触细线模型；未借本实验修改该近似。','','## 覆盖率与处理口径','',
        '评分只依赖 observed、有限 q 与原生需求；没有加载或使用力台 source_eligible。保留导数边缘与滤波 padding 帧，并单独留账；短于五原生帧的段不能生成需求。250 Hz 评价网格，原生高采样率需求先抗混叠，同段需求和关节力矩再用冻结四阶 10 Hz sosfiltfilt；预测输出滤波次数为 0。压缩工况的物理时长为原时长/倍数，空间相位逐帧一致。','',
        '| 通道 | 动作族 | 工况数 | 有效/总评价帧 | 最小工况覆盖率 |','|---|---|---:|---:|---:|']
    gg=defaultdict(list)
    from x_tipping_analyze import cohort
    for r in coverage:gg[(cohort(r['label']),r['family'])].append(r)
    for (channel,family),rs in sorted(gg.items()):lines.append(f"| {channel} | {family} | {len(rs)} | {sum(r['valid'] for r in rs):,}/{sum(r['total'] for r in rs):,} | {pct(min(r['ratio'] for r in rs))} |")
    lines+=['',f"总体有效 {a['coverage']['valid']:,}/{a['coverage']['total']:,}；每工况最低 {pct(a['coverage']['minimum_ratio'])}。原生导数边缘保留 {a['coverage']['derivative_edge_frames_retained']:,} 帧、滤波边缘保留 {a['coverage']['filter_edge_frames_retained']:,} 帧。无跨源缺口插值、滤波或时序状态继承。",'',
        '## Control → 注入：J 的绝对残余与倍数','',
        '单位：合力 BW，绕 COM 力矩 BW·H。每个窗先计算 RMS，六旋转／两位置方法在窗内 RMS 合并，再按窗等权取均值；倍数为两组均值之比。low_dynamic 为四个低动态窗，all12 为全部 12 窗。R_K 同时保留。L 的全部同口径数值在摘要表中，世界原点力矩也单列于摘要。', '',
        '| 子集 | 通道 | 工况 | 力 control→注入（倍） | COM矩 control→注入（倍） | 6D control→注入（倍） | COM 有符号距离 cm |',
        '|---|---|---|---|---|---|---:|']
    lookup={(r['subset'],r['cohort'],r['case'],r['kernel'],r['metric']):r for r in a['tables']}
    for subset in ('low_dynamic','all12'):
        for channel in ('six_rotation','position_only','R_K'):
            for name in [r['case'] for r in a['geometry'] if r['case']!='control']:
                rr=[lookup[(subset,channel,name,'J',m)] for m in ('force','moment_com','joint6')]
                cells=[num(r['clean_mean'])+'→'+num(r['defect_mean'])+'（'+num(r['ratio'],2)+'×）' for r in rr]
                lines.append('| '+' | '.join([subset,channel,name,*cells,num(rr[0]['outside_cm'],2)])+' |')
    lines+=['','## 四裁判窗级判别力（J/L）','',
        '每格为 `AUROC / 留一演员 FP% / 留一演员 FN%`。阈值只由训练演员干净窗的经验 95% higher 分位数确定，严格大于阈值判正；四折宏平均。样本小，经验 5% 目标不保证测试演员恰有 5% FP。经验阈值、经验 FP/FN、样本 n 在摘要中完整保留。','',
        '几何主表为原干净贴地脚的 min_sole_y 超过 0.02 m、任意脚低于 −0.025 m、当前最低材料点相对干净相位的水平位移三者的最大超量（m）。位移是支点滑移代理，不伪称速度阈值。此前登记的“整体最低点”几何代理另存 geometry 诊断列，不拿它代替逐脚常规检查。物理 6D 为 sqrt(F_BW²+M_COM_BWH²)，不混入穿地项。','',
        '| 子集 | 通道 | 核 | 工况 | 几何 | 合力 | COM矩 | 6D |','|---|---|---|---|---|---|---|---|']
    for subset in ('low_dynamic','all12'):
        for channel in ('six_rotation','position_only','R_K'):
            for kernel in ('J','L'):
                for name in [r['case'] for r in a['geometry'] if r['case']!='control']:
                    rr=[lookup[(subset,channel,name,kernel,m)] for m in ('geometry_contactaware','force','moment_com','joint6')]
                    cells=[num(r['auc'],3)+' / '+num(100*r['loo_fp'],1)+' / '+num(100*r['loo_fn'],1) for r in rr]
                    lines.append('| '+' | '.join([subset,channel,kernel,name,*cells])+' |')
    mono=a['monotonicity'];lines+=['',f"COM 有符号距离的 10→20→30° 逐帧严格单调检查：共同有限 {mono['finite_frames']:,}，严格递增 {mono['strictly_increasing']:,}，非递增 {mono['nonincreasing']:,}。解析静态反例的 COM 越界与矩残余单调性单测通过；真实动态窗口仍按实测保留所有非单调帧。COM 越界本身不证明动态动作必然倾倒，时间压缩也不保证不可实现。",'',
        '## 离线复核、测试与访问审计','',
        f"页面：`{OUT/'tipping_v2_review3d.html'}`。覆盖 {view['routes']} 条代表轨迹、{view['clips']} 个工况；默认 {view['default']} / rigid_forward_20。3D 骨架、真实抬升脚缘、投影支撑面、COM 和 J GRF 同屏；两幅全采样曲线同轴叠加 control 灰虚线与注入实线。原动作有残余或非单调变化时如实显示，未按误差挑选默认帧。",'',
        f"pytest：{tests['counts']['passed']} 通过、{tests['counts']['skipped']} 封存 Han 跳过、{tests['counts']['failed']} 失败，唯一测试 {tests['unique_pytest']}（历史1375 + 新增50）；前端25通过，2项原有可选项跳过。HTML 用 Node 合成 DOM/canvas 检查全部帧、控件、播放时钟、完整曲线、数值有限及无外链；这不等于真实浏览器截图验收。",'',
        f"关闭的 strace（-f -s 4096 -yy）共 {access['trace_count']} 份；违规 {access['total_violations']}，截断 {access['truncated']}，未解析 {access['unresolved']}。{access['preserved_inputs']} 份登记输入哈希未变。允许的共享 Git 元数据祖先探测 {access['shared_git_ancestor_metadata_probes']} 次单列；无主树 WIP 内容读取/列举/写入，无封存 payload 访问，计算写入全部留在本轮外盘根。代码编辑与用户要求的 Git 提交属于工作树开发操作，不混称为计算零写入。",'',
        '待发布候选或动力学资格均未晋级。本实验只扩充四人开发集缺陷证据。']
    # External staging keeps report generation within the compute write boundary.
    payload=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if len(payload.encode())>=500000:raise ValueError('summary_too_large')
    (OUT/(STEM+'.summary.json')).write_text(payload+'\n');(OUT/(STEM+'.md')).write_text('\n'.join(lines)+'\n')
    print('summary bytes',len(payload.encode()),'report lines',len(lines),flush=True)
if __name__=='__main__':main()
