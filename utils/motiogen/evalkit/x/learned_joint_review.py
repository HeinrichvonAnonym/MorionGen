"""Compact paired-study report reusing external scientific visualization artifacts."""
import html
import json
from pathlib import Path
import shutil
from collections import defaultdict

import numpy as np

from .common import save_json,sha256,stamp


def build(learning_report,learned_scores,original_scores,fit_audit,source_events,output):
    learning_report,learned_scores,original_scores,fit_audit,source_events,output=map(Path,(learning_report,learned_scores,original_scores,fit_audit,source_events,output))
    if output.exists():raise FileExistsError('Preserve phase reports')
    output.mkdir(parents=True)
    learned=json.loads((learned_scores/'index.json').read_text());original=json.loads((original_scores/'index.json').read_text());fit=json.loads((fit_audit/'audit.json').read_text())
    if learned['status']!='event_rescore_complete'or original['status']!='event_rescore_complete':raise ValueError('Complete grids required')
    for p in learning_report.glob('s???'):
        (output/p.name).symlink_to(p.resolve(),target_is_directory=True)
    (output/'source_events').symlink_to(source_events,target_is_directory=True)
    table=''
    def category(row,names):
        m=[m for m in row.get('metrics',[])if m['name']in names]
        return bool(m) and all(m['status']in ('passed','not_applicable')for m in m)
    allrows=original['results']+learned['results']
    grouped=defaultdict(list)
    for row in allrows:grouped[(row.get('mode','original13'),row['id'])].append(row)
    for (mode,identity),rows in sorted(grouped.items()):
        computed=sum(r['status']=='diagnostic_with_source_events_scored'for r in rows)
        counts=[sum(category(r,names)for r in rows)for names in [
            {'force_full_bw','force_contact_bw'},{'cop_planar_m'},{'free_moment_bwh'},{'vertical_peak_bw'},{'impulse_per_bw_duration'}]]
        simultaneous=sum(r.get('all_applicable_diagnostic_metrics_pass',False)for r in rows)
        table+='<tr><td>'+html.escape(identity)+'</td><td>'+html.escape(mode)+'</td><td>'+str(computed)+'/7</td>'+''.join('<td>'+str(c)+'/7</td>'for c in counts+[simultaneous])+'</tr>'
    fitrows=''
    for ridge in [.01,.1,1.]:
        rows=[r for r in fit['results']if r['ridge']==ridge]
        tr=np.mean([r['training']['per_foot_force_vector_rmse_bw']for r in rows]);te=np.mean([r['held_out']['per_foot_force_vector_rmse_bw']for r in rows]);df=np.mean([r['ridge_feature_effective_degrees_of_freedom']for r in rows])
        fitrows+=f'<tr><td>{ridge:g}</td><td>{tr:.3f}</td><td>{te:.3f}</td><td>{df:.1f}</td></tr>'
    eventrows=''
    for p in sorted(source_events.glob('*/proposals.json')):
        d=json.loads(p.read_text());folder=p.parent.name
        eventrows+='<tr><td>'+html.escape(d['subject'])+'</td><td>'+html.escape(', '.join(f'{e["time_start_s"]:.3f}–{e["time_end_s"]:.3f}s'for e in d['events']))+'</td><td><a href="source_events/'+folder+'/source_events.png">源轨迹</a> / <a href="source_events/'+folder+'/endpoint_poses.png">起点、蹲底、终点姿态</a></td></tr>'
    summary=dict(time=stamp(),role='7-subject squat diagnostic; no formal qualification',original13_rows=len(original['results']),
                 constrained_learned_rows=sum(r.get('mode')!='raw_regression'for r in learned['results']),raw_ablation_rows=sum(r.get('mode')=='raw_regression'for r in learned['results']),
                 numeric_rows_computed=sum(r['status']=='diagnostic_with_source_events_scored'for r in allrows),
                 simultaneous_diagnostic_passes=sum(r.get('all_applicable_diagnostic_metrics_pass',False)for r in allrows),
                 source_originals=7,source_original_denominator=388,complete_squat_repetitions=21,per_foot_events=42,
                 formal_groups_passed=0,full_Han_CV_complete=False,nested_selection_complete=False,method_selected=False,
                 external_prediction=False,user_visual_signoff='pending',
                 evidence_sha256={str(p):sha256(p)for p in [learned_scores/'index.json',original_scores/'index.json',fit_audit/'audit.json']})
    save_json(output/'summary.json',summary)
    base=(learning_report/'index.html').read_text()
    prefix='''<section><h1>配对结论：学习对照已实现，当前准确性未达线</h1><p>本阶段固定同一参考运动、机械模型、给定接触、原生测力和共同带宽，在预先按源身份选定的 7 人各一条深蹲上比较原 13 配置、12 个学习约束配置及 3 个无约束回归消融。196 个结果均完成数值与 ID 接入；21 次完整深蹲产生 42 个逐脚事件。全部适用指标同时达标的结果数为 0。</p><p>这是诊断队列，不是完整 Han 交叉验证或正式分组验收。完整源账本仍为 388 条原记录；没有选定方法，没有外验预测，正式通过组数为 0。其余 26 条预选记录的参考构建已接续启动。</p></section>'''
    section=f'''<h2>同一配置、同一原记录上的配对比较</h2><p>每列均保留 7 条原记录。力、COP、自由力矩要求左右脚同时满足；峰值、冲量要求该记录两脚全部完整事件同时满足；最后一列要求所有适用指标同时满足。均值不代替各组 ≥95% 原记录通过线。</p><table><tr><th>配置</th><th>类型</th><th>已计算</th><th>力</th><th>COP</th><th>自由力矩</th><th>峰值</th><th>冲量</th><th>全部</th></tr>{table}</table>
<h2>学习误差归因</h2><p>保存模型的训练／留出误差出现明显差距。下表是 250 Hz 抗混叠标签表示上的回归诊断，未施加 20 Hz 验收算子，不能作为正式通过指标；每条原记录等总权。它支持继续扩大预登记的训练动作与记录覆盖，不能证明新路线已经有效，也不据此选参或改变阈值。</p><table><tr><th>Ridge</th><th>训练脚力平均 RMSE（BW）</th><th>留出脚力平均 RMSE（BW）</th><th>特征有效自由度</th></tr>{fitrows}</table>
<h2>已冻结的源运动事件</h2><p>按用户确认的“下蹲开始→重新站直”取边界，长静站另列。数值提议经源轨迹与起点／蹲底／终点光学姿态复核，所有边界均保留原提议时间，21 个完整循环全部纳入峰值和冲量。绝对膝角代理及末尾额外动作引起的自动提示完整保留在源回执；完整性以相对本人的局部站立姿态和源运动复核，未用事件外力误差改边界。最终用户视觉签收待完成。</p><table><tr><th>受试者</th><th>完整重复边界</th><th>源证据</th></tr>{eventrows}</table>
<p>原始数值回执：<code>{html.escape(str(original_scores))}</code>；学习数值回执：<code>{html.escape(str(learned_scores))}</code>。下面保留全部学习曲线、3D、实测闭合偏差及输入归因。大图、SVG 与 3D 产物存放在外部数据盘，报告目录以链接引用。</p>'''
    base=base.replace('<h1>X：Han 学习先验对照</h1>',prefix+section+'<h1>学习对照完整证据</h1>')
    base=base.replace('源资格和完整事件尚未认证，连续指标通过不能宣称原记录通过','本队列的 21 次完整重复已按源运动冻结标注；全 Han 源资格与事件覆盖仍未完成，连续指标通过不能宣称原记录通过')
    (output/'index.html').write_text(base)
    return summary
