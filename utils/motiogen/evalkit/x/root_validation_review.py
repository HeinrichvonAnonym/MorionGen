"""Matched root-control review: optics, measured closure, ID and unchanged X grid."""
import html
import json
import os
from pathlib import Path
import numpy as np

from .common import save_json,sha256,stamp
from .reference_review import case as reference_case


def load(path):return json.loads(Path(path).read_text())


def run(specification,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    specification,output=map(Path,(specification,output));spec=load(specification)
    if output.exists():raise FileExistsError('Preserve root-control validation report versions')
    output.mkdir(parents=True);sections=[];cases=[];evidence={str(specification):sha256(specification)}
    link=lambda p,label:'<a href="'+html.escape(os.path.relpath(p,output))+'">'+html.escape(label)+'</a>'
    for item in spec['cases']:
        name=item['action'];stages=[];curves=[];rows=[]
        for label,reference,native in item['stages']:
            reference,native=map(Path,(reference,native));meta=load(reference/'reference_kinematics.json');baseline=load(native/'native_total_baseline.json')
            if baseline['reference_sha256']!=sha256(reference/'reference_kinematics.npz'):raise ValueError('Measured closure is not bound to its fixed reference')
            with np.load(native/'closure.npz')as d:curves.append({k:d[k]for k in d.files})
            if not np.array_equal(curves[-1]['times'],curves[0]['times']):raise ValueError('Matched root controls cannot change physical clocks')
            if not np.array_equal(curves[-1]['measured_force'],curves[0]['measured_force']):raise ValueError('Matched root controls cannot change native measurement')
            stage=dict(label=label,reference=str(reference),native=str(native),force_closure_vector_rms_bw=baseline['force_closure_vector_rms_bw'],moment_closure_vector_rms_Nm=baseline['moment_closure_vector_rms_Nm'],
                body_marker_rms_m=meta['source_body_marker_rms_m'],head_marker_rms_m=meta['source_head_marker_rms_m'])
            stages.append(stage);rows.append('<tr><td>'+html.escape(label)+f'</td><td>{stage["force_closure_vector_rms_bw"]:.4f}</td><td>{stage["moment_closure_vector_rms_Nm"]:.2f}</td><td>{stage["body_marker_rms_m"]*1000:.3f}</td><td>{stage["head_marker_rms_m"]*1000:.3f}</td></tr>')
            evidence[str(native/'native_total_baseline.json')]=sha256(native/'native_total_baseline.json')
        fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained');bw=load(Path(item['stages'][-1][1])/'reference_kinematics.json')['bw_N']
        for stage,d,color in zip(stages,curves,['#7a8494','#c57622','#4663d6']):
            axes[0].plot(d['times'],d['required_force'][:,1]/bw,label=stage['label'],lw=.8,color=color)
            axes[1].plot(d['times'],np.linalg.norm(d['residual_force'],axis=1)/bw,color=color,lw=.8)
            axes[2].plot(d['times'],np.linalg.norm(d['residual_moment'],axis=1),color=color,lw=.8)
        axes[0].plot(curves[0]['times'],curves[0]['measured_force'][:,1]/bw,label='Native measured sum',color='#168064',lw=.8)
        axes[0].legend(fontsize=7,ncol=2);axes[0].set_ylabel('Vertical force / BW');axes[1].set_ylabel('Force closure norm / BW');axes[2].set_ylabel('Moment closure norm / Nm');axes[2].set_xlabel('Physical source time / s')
        for a in axes:a.grid(alpha=.2)
        fig.suptitle(name+': unchanged native loads, model, clocks and 30 Hz reference processing; no load-based selection',fontsize=10)
        fig.savefig(output/(name+'_native.png'),dpi=150);fig.savefig(output/(name+'_native.svg'));plt.close(fig)
        cv=load(item['optical_cv']);gold=load(item['gold_baseline']);bound=load(item['common_bound']);refit=load(item['refit_receipt'])
        candidate_rows=[];candidate_results=[]
        for label,pilot,review in item['X_controls']:
            pilot=Path(pilot);d=load(pilot/'pilot.json')
            if not d['complete_grid']or len(d['results'])!=13:raise ValueError('Keep all 13 X configurations, including failures')
            scored=sum(r['status']=='diagnostic_scored'for r in d['results']);passed=sum(r.get('partial_metrics_pass',False)for r in d['results'])
            candidate_results.append(dict(label=label,registered=13,scored=scored,continuous_simultaneous_passes=passed,pilot=str(pilot)))
            candidate_rows.append('<tr><td>'+html.escape(label)+f'</td><td>13</td><td>{scored}</td><td>{13-scored}</td><td>{passed}</td><td>'+link(Path(review)/'index.html','逐配置曲线、ID 与回放')+'</td></tr>')
            evidence[str(pilot/'pilot.json')]=sha256(pilot/'pilot.json')
        new_reference=Path(item['stages'][-1][1]);new_native=Path(item['stages'][-1][2]);old_reference=Path(item['stages'][0][1])
        reference_case(new_reference,new_native,output/name,old_reference/'reference_kinematics.npz',previous_description='同源的逐帧固定光学根＋时序关节对照，并非独立金标')
        initial=next(r for r in cv['candidates']if r['tau_s']==0);improvement=(initial['held_marker_vector_rmse_m']-cv['selected_held_marker_vector_rmse_m'])*1e6
        row=dict(action=name,source_original_id=gold['source_original_id'],optical_tau_s=cv['selected_tau_s'],held_marker_improvement_um=improvement,
            root_marker_coordinate_change_rms_m=cv['final_root_marker_change_coordinate_rms_m'],stages=stages,gold_baseline=gold,common_bound=bound,X_controls=candidate_results,
            optimizer_stopping=dict(success=refit['optimizer_success'],message=refit['optimizer_message'],nfev=refit['nfev'],optimality=refit['optimality']),formal_reference_qualification=False)
        cases.append(row)
        for p in [item['optical_cv'],item['gold_baseline'],item['common_bound'],item['refit_receipt']]:evidence[str(p)]=sha256(p)
        image=Path(item['X_controls'][-1][2])/'grid.png'
        sections.append('<section><h2>'+html.escape(name)+'</h2><p>'+f'光学留出选择 τ={cv["selected_tau_s"]*1000:.3f} ms，相对逐帧根的留出误差改善仅 {improvement:.2f} μm。拟合骨盆点位置变化的坐标 RMS 为 {cv["final_root_marker_change_coordinate_rms_m"]*1000:.3f} mm；这不是根加速度的准确性界。</p><table><tr><th>参考对照</th><th>原生合力闭合 / BW</th><th>原生合力矩闭合 / Nm</th><th>原始 IK 身体 RMS / mm</th><th>头部并入躯干 RMS / mm</th></tr>'+''.join(rows)+'</table><img src="'+name+'_native.png"><p>三组均使用完整原记录的相同原生测力。合力矩围绕各自固定参考的质心报告；并未逐记录调质量、去偏、调时或改截止频率。</p><p>'+f'相同源关联时窗 {gold["window"]["time_start_s"]:.3f}–{gold["window"]["time_end_s"]:.3f} s：实测每脚外力 ID 为 {gold["id_frames"]} 帧、{gold["id_channels"]} 通道，全部有限。共同 20 Hz 算子下参考—实测合力差为 {bound["reference_measured_net_force_mismatch_bw"]:.4f} BW；若两脚力误差均 ≤0.10 BW，允许的参考残余至少需 {bound["minimum_reference_force_residual_bw_if_all_contact_force_limits_pass"]:.4f} BW。这是必要条件，不能据此宣称准确性不可能。</p><table><tr><th>同一原始光学凸包、同一 X 网格</th><th>登记</th><th>评分</th><th>工具链失败</th><th>连续指标同时通过</th><th>证据</th></tr>'+''.join(candidate_rows)+'</table><img src="'+html.escape(os.path.relpath(image,output))+'"><p>未认证的完整事件峰值／冲量不计为通过；白色缺失预测仍是失败，不能缩小参考承重掩码。源资格、接触与真实足底轮廓仍有独立局限。</p>'+link(output/name/'index.html','完整运动、光学点与原生力板回放')+'</section>')
    requested=sum(c['X_controls'][-1]['registered']for c in cases);scored=sum(c['X_controls'][-1]['scored']for c in cases);passed=sum(c['X_controls'][-1]['continuous_simultaneous_passes']for c in cases)
    result=dict(time=stamp(),original_records=2,unique_subjects=1,new_X_requested=requested,new_X_scored=scored,new_X_continuous_simultaneous_passes=passed,root_trajectory_user_choice='accepted and implemented as a control, not promoted using load errors',cases=cases,
        no_method_weight_bandwidth_mass_or_clock_change=True,formal_groups_passed=0,method_selected=False,external_X_predictions=0,user_visual_signoff='pending',tests_passed=spec['tests_passed'],evidence_sha256=evidence)
    save_json(output/'report.json',result)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X：根轨迹对照与固定方法重验</title><style>body{font:15px/1.75 system-ui;background:#f3f5f8;color:#253247;margin:0}main{max-width:1180px;margin:30px auto;padding:0 22px}section{background:white;border:1px solid #dce2eb;border-radius:12px;padding:24px;margin:20px 0}h1{font-size:27px}h2{font-size:21px}img{width:100%}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e3e7ed;text-align:left;padding:8px}a{color:#304c8b}</style><main><h1>光学根轨迹对照与 X 复验结果</h1><section>'''+f'<p>两条原记录新增 {requested} 个固定方法配置版本，完成评分 {scored} 个，连续指标同时通过 {passed} 个。该结论仅针对已登记开发时窗，不是对全部 Han 动作组的正式否定。</p>'+'''<p>按已确认的新假设完成光学不确定性约束的根轨迹：完整原记录、整条动态标记留出验证，全部标记最终返回；保持配套机械／惯性模型。根的时间尺度只由光学选择并在新测力诊断前登记，未使用测力、残余或 X 误差选平滑强度。</p><p>保留“固定光学根＋时序关节”“只改根”“改根＋重拟合其余关节”三级对照。两条原记录都达到已声明的相对目标变化停止条件；这不是投影梯度达到容差或全局最优，更不是解剖金标。开合跳原先 200 次预算耗尽的回执及同目标 105 次数值续算均保留。</p>'''+link(Path(spec['optical_review'])/'index.html','光学留出、全部时间尺度及根姿态变化')+'''</section>'''+''.join(sections)+f'''<section><h2>证据边界与剩余工作</h2><p>{spec['tests_passed']} 项自动检查通过；已知一项可辨识性诊断保留数值精度提示。新根在原模型上的全部帧 FK 已验证，关节重拟合没有改变已选根，原始源观测和物理时间完全保留。数值成功和小光学误差不能证明真实骨骼加速度。</p><p>现有光学留出无法辨认全部标记共有的皮肤／相机位移。此前发现的足底局部平面化与翘足投影问题也没有靠放宽区域掩盖；本次 X 对照统一使用原先未扩张的 8 点光学凸包，以隔离参考变化。仍未完成正式源资格、完整事件、Han 全分母分受试者 CV 或数值加用户视觉验收；无正式通过组，未选择方法、未冻结外验。</p><p>415 个源导出仍为 388 条原记录，178 条有配套 B3D、210 条缺参考；不同根版本、初值或数值重算不增加原记录数，工具链失败不能缩小分母。OpenCap、Grouvel、LAAS 的 X 预测仍锁定。</p><p>下一步应继续源接触与事件资格、参考质量和可辨识性归因；若需要新增方法路线，按既定方案再次对齐。不会通过改验收线、源时窗或降低带宽来制造通过。</p><a href="report.json">完整回执及校验</a> · <a href="../20261122_x_status_v55/index.html">此前固定根、几何与 X 对照</a></section></main></html>'''
    (output/'index.html').write_text(page);return result
