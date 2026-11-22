"""Receipt-based stage report for reference/geometry/X diagnostic controls."""
import html
import json
import os
from pathlib import Path
from .common import save_json,sha256,stamp


def load(path):return json.loads(Path(path).read_text())


def run(specification,review):
    specification,review=map(Path,(specification,review));spec=load(specification)
    if review.exists():raise FileExistsError('Preserve diagnostic stage reports')
    review.mkdir(parents=True);sections=[];results=[];paths=[specification,Path(spec['ledger']),Path(spec['reference_review'])/'report.json']
    ledger=load(spec['ledger']);reference=load(Path(spec['reference_review'])/'report.json')
    link=lambda p,label:'<a href="'+html.escape(os.path.relpath(p,review))+'">'+html.escape(label)+'</a>'
    for item in spec['cases']:
        action=item['action'];tables=[];variants=[]
        for variant in item['variants']:
            p=Path(variant['pilot']);d=load(p/'pilot.json');paths.append(p/'pilot.json')
            if not d['complete_grid']or len(d['results'])!=13:raise ValueError('Stage report requires every registered configuration, including failures')
            rows=d['results'];passed=sum(r.get('partial_metrics_pass',False)for r in rows);failed_tools=sum(r['status']!='diagnostic_scored'for r in rows)
            variants.append(dict(name=variant['name'],pilot=str(p),requested=13,scored=13-failed_tools,tool_failures=failed_tools,continuous_simultaneous_passes=passed,formal_record_pass=None))
            tables.append('<tr><td>'+html.escape(variant['name'])+f'</td><td>13</td><td>{13-failed_tools}</td><td>{failed_tools}</td><td>{passed}</td><td>'+link(Path(variant['review'])/'index.html','全部配置／同步回放')+'</td></tr>')
        geometry=[];geometry_rows=[]
        for name,path in item['geometry_controls']:
            d=load(path);paths.append(Path(path));geometry.append(dict(name=name,receipt=path,contacts=d['contacts']))
            for row in d['contacts']:
                geometry_rows.append('<tr><td>'+html.escape(name)+'</td><td>'+html.escape(row['contact'])+f'</td><td>{row["loaded_COP_outside_unexpanded_region_samples"]}/{row["loaded_optical_samples"]}</td><td>{100*row["maximum_signed_region_distance_m"]:.3f}</td></tr>')
        bounds=load(item['force_compatibility']);phase=load(item['phase_audit']);root=load(item['root_sensitivity']);tracking=load(item['optical_sole_receipt'])
        paths.extend(map(Path,[item['force_compatibility'],item['phase_audit'],item['root_sensitivity'],item['optical_sole_receipt']]))
        phase_rows=''.join('<tr><td>'+html.escape(r['phase'])+f'</td><td>{r["sample_duration_s"]:.4f}</td><td>'+('—'if r['reference_measured_net_force_mismatch_bw']is None else f'{r["reference_measured_net_force_mismatch_bw"]:.4f}')+'</td></tr>'for r in phase['phases'])
        result=dict(action=action,variants=variants,geometry=geometry,force_compatibility={k:bounds[k]for k in ['reference_measured_net_force_mismatch_bw','minimum_reference_force_residual_bw_if_all_contact_force_limits_pass']},
            phase_summaries=phase['phases'],conditional_root_translation_sensitivity=root['marker_results'],optical_sole_tracking=tracking['optical_tracking'])
        results.append(result)
        image=Path(item['variants'][-1]['review'])/'grid.png'
        geometry_image=Path(item['geometry_review'])/'geometry_controls.png'
        sections.append('<section><h2>'+html.escape(action)+'</h2><table><tr><th>固定几何对照</th><th>登记配置</th><th>完成评分</th><th>工具链失败</th><th>连续指标同时通过</th><th>证据</th></tr>'+''.join(tables)+'</table><p>两个几何版本都保留，不按实测或预测误差为某条记录挑选区域。不同数值实现／区域版本不增加独立记录数。连续指标不包含尚未认证的事件峰值与冲量，不能据此宣告原记录通过。</p><img src="'+html.escape(os.path.relpath(image,review))+'"><p>图中白色 missing 也属于失败，可能是预测在参考承重掩码上没有有效 COP；不表示可以删去这些参考帧。阈值保持原约定。</p><h3>输入区域一致性</h3><table><tr><th>独立几何对照</th><th>脚</th><th>原生承重 COP 在区域外／有效点数</th><th>最大外侧半平面距离 / cm</th></tr>'+''.join(geometry_rows)+'</table><img src="'+html.escape(os.path.relpath(geometry_image,review))+'"><p>固定抽取首、中、末帧。当前网格近似先在局部 Y 方向压成平面，再随足部旋转；这与完整三维网格旋转后投影并不交换。图中几何上界只量化这一近似相对于原网格的可能位移，不是真实足底或 COP 误差界。本轮没有按 COP 修形或扩界。</p><p>这是原生波形／接触区域诊断，不是共同带宽下的 COP 准确性下界，也不直接判定源资格。三种区域均未依据 COP 扩张。静态网格不是真实压力足印；刚体光学追踪仍有簇非刚性误差。</p><h3>同带宽的参考偏差与给定接触阶段</h3><p>完整评分时窗中，参考所需合力与实测合力差 '+f'{bounds["reference_measured_net_force_mismatch_bw"]:.4f} BW；若两脚力误差均 ≤0.10 BW，参考合力残余至少为 {bounds["minimum_reference_force_residual_bw_if_all_contact_force_limits_pass"]:.4f} BW。该三角不等式只是必要条件，不证明外力准确性不可能达标；方案允许非零残余。</p><table><tr><th>给定接触状态／转变标签</th><th>样本覆盖时长 / s</th><th>参考—实测合力差 / BW</th></tr>'+phase_rows+'</table><p>状态来自原先登记的测力二值输入。no_supplied_foot_contact 不等于已独立认证的腾空，转变行是状态改变后的一个源光学采样区间，与其他阶段重叠。共同滤波会跨阶段边界传播波形，不重新裁剪滤波或删除参考掩码。</p></section>')
    total=sum(v['requested']for r in results for v in r['variants']);scored=sum(v['scored']for r in results for v in r['variants']);passed=sum(v['continuous_simultaneous_passes']for r in results for v in r['variants'])
    record=dict(time=stamp(),source_original_records=2,requested_configurations_in_region_controls=total,scored=scored,continuous_simultaneous_passes=passed,
        formal_groups_passed=0,method_selection_performed=False,external_prediction=False,user_visual_signoff='pending',
        source_candidates=ledger['candidate_original_records'],qualified_source_originals=ledger['source_qualified_original_records'],
        tests=spec['tests'],cases=results,root_trajectory_choice='pending_user_alignment; no root trajectory change implemented',
        evidence_sha256={str(p):sha256(p)for p in paths})
    save_json(review/'report.json',record)
    intro=f'''<section><h2>结论与边界</h2><p>本轮继续隔离 R + 实测外力与 R + X_pred，固定模型、运动及给定接触。两条已知分支问题原记录的整段时序 IK 已完成，保留每条三种整段初值和数值续算。Euler 等价表示修正与时序姿态改善的作用已分别验证。</p><p>两条原记录、两种预先存在的近似区域共登记 {total} 个配置版本，{scored} 个取得连续评分，{passed} 个同时达到所有适用连续指标。仍无正式通过组，未开始完整 Han 分受试者 CV 或冻结外验。没有把数值优化成功、低残余或视觉回放当作准确性通过。</p><p>高抬腿原先合力闭合 1.48 BW，保持姿态不变只修正 Euler 表示后为 0.44 BW，时序 IK 加相同处理后为 0.25 BW；开合跳分别约 3.23、1.39、0.85 BW。完整表及运动回放见 {link(Path(spec['reference_review'])/'index.html','整段参考与实测闭合报告')}。这些是原生测力总和诊断，不是每脚正式准确性指标。</p></section>'''
    tail=f'''<section><h2>计算、输入与方法失败分开保留</h2><p>最初模型附着网格对照有三次候选数值可行性失败，回执完整保留。无时间项的六种物理先验改用严格等价的逐帧分解；原始完整目标与已成功整段解的目标差小于约 8×10⁻⁹。另一次参数更新热启动的约束违反为 1.274×10⁻⁸，超过原 10⁻⁸ 检查线；相同目标、相同 200 次预算和容差的冷启动得到可行解，没有放宽标准或按 GT 挑求解器。</p><p>{spec['tests_passed']} 项自动检查通过，已知一项可辨识性诊断仍有求解精度提示；真实实测外力 ID 的高抬腿 1446 帧、开合跳 339 帧，各 39 通道均为有限值。自动检查与有限值不证明解剖参考准确或接触资格成立。</p></section><section><h2>完整分母与下一步</h2><p>415 个源导出归并为 {ledger['candidate_original_records']} 条原记录，178 条有配套 B3D 参考、210 条缺参考；367 条有投影候选区间，另 21 条仍保留待审。源测量资格、参考构建、工具链失败和事件缺失分别记录，不能互相代替或缩小分母。完整账本保存在外部数据盘，路径及校验见 report.json。</p><p>根轨迹的新假设已单独提问，尚未落实：是否允许在光学观测不确定性约束下拟合连续根轨迹。现有光学留一标记的平移敏感性仅是条件诊断，开合跳共同带宽下约 0.04–0.08 BW，不是完整误差界，不能把剩余约 0.64 BW 偏差唯一归因于根姿态。模型、源测量、足部区域与接触覆盖仍需独立归因。</p><p>接下来继续完成源接触／完整事件与参考资格，再推进完整 Han 分受试者开发。OpenCap、Grouvel、LAAS 的 X 预测仍锁定；其通道能力和参考缺口按来源分别保留。当前没有新增身份验证阻塞。所有视觉验收待用户完成，视觉不能覆盖数值失败。</p><p>{link(review/'report.json','数值回执与证据 SHA256')} · {link(Path(spec['tests']),'自动检查日志')}</p></section>'''
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X 独立验证：当前结论与失败归因</title><style>body{background:#f3f5f8;color:#253247;font:15px/1.75 system-ui;margin:0}main{max-width:1180px;margin:30px auto;padding:0 22px}h1{font-size:28px}h2{font-size:22px}h3{font-size:17px}section{background:white;border:1px solid #dce2eb;border-radius:12px;padding:24px;margin:20px 0}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e3e7ed;text-align:left;padding:8px}a{color:#304c8b}.tag{background:#fff0cf;color:#805800;padding:6px 12px;border-radius:16px}</style><main><span class="tag">开发诊断 · 无正式通过组</span><h1>参考改善后，X 仍未达到验收线</h1>'''+intro+''.join(sections)+tail+'<p>快照：'+html.escape(record['time'])+'。plans、冻结 K、旧回执及其他 agent 文件／进程均未修改。</p></main></html>'
    (review/'index.html').write_text(page);return record
