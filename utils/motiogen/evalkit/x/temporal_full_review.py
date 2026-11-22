"""Full-record optical tradeoffs and measured-load attribution, without X scoring."""
import html
import json
from pathlib import Path

import numpy as np

from .common import save_json, sha256, stamp
from .opensim_io import reference_kinematics
from .temporal_review import rotation_steps
from .reference_review import case as reference_case


def run(specification, output, review):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import opensim as osim
    osim.Logger.removeFileSink()
    specification,output,review=map(Path,(specification,output,review))
    if output.exists() or review.exists():raise FileExistsError('Preserve full-record review versions')
    spec=json.loads(specification.read_text());output.mkdir(parents=True);review.mkdir(parents=True)
    batch=json.loads(Path(spec['batch_index']).read_text());ledger=json.loads(Path(spec['original_ledger']).read_text())
    sections=[];results=[]
    for item in spec['cases']:
        action=item['action'];old=Path(item['framewise_ik']);chosen=Path(item['selected_ik']);processed=Path(item['processed'])
        meta=json.loads((old/'reference.json').read_text());selected=json.loads((chosen/'reference.json').read_text())
        if selected['source_sha256']!=meta['source_sha256']:raise ValueError('Compared references must share the original acquisition')
        model=Path(meta['calibration'])/'calibrated_model.osim'
        baseline=reference_kinematics(model,old/'kinematics_raw.mot')
        np.savez_compressed(output/(action+'_framewise_full_body.npz'),times=baseline['times'],rotations=baseline['rotations'],origins=baseline['origins'],body_names=baseline['body_names'])
        variants=[]
        for path,label in [(old,'framewise'),(chosen,'temporal')]:
            with np.load(path/'optical_reference_audit.npz')as d:times=d['times'];observed=d['observed'];errors=d['marker_error_m'];names=d['names'].tolist()
            if not np.array_equal(times,baseline['times']):raise ValueError('Source clocks differ; no visual shift allowed')
            head=np.array([n.startswith('head_')for n in names])
            if label=='framewise':rotations=baseline['rotations']
            else:
                with np.load(path/'temporal_rotation_audit.npz')as d:
                    if not np.array_equal(d['all_body_names'],baseline['body_names']):raise ValueError('Full-body identities differ')
                    rotations=d['all_model_rotations']
            variants.append(dict(label=label,errors=errors,head=head,steps=rotation_steps(rotations),
                body_rms_m=float(np.sqrt(np.nanmean(errors[:,~head]**2))),head_rms_m=float(np.sqrt(np.nanmean(errors[:,head]**2)))))
        fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
        for v,color in zip(variants,['#7a8494','#4663d6']):
            ax[0].plot(times[1:],v['steps'].max(axis=1),label=v['label'],color=color,lw=.8)
            ax[1].plot(times,np.sqrt(np.nanmean(v['errors'][:,~v['head']]**2,axis=1))*1000,color=color,lw=.8)
            ax[2].plot(times,np.sqrt(np.nanmean(v['errors'][:,v['head']]**2,axis=1))*1000,color=color,lw=.8)
        ax[0].set_ylabel('Maximum ALL-body step / rad');ax[0].legend()
        ax[1].set_ylabel('Body optical RMS / mm');ax[2].set_ylabel('Head-in-torso RMS / mm');ax[2].set_xlabel('Physical acquisition time / s')
        for a in ax:a.grid(alpha=.2)
        fig.suptitle(action+': complete original, fixed optical-only objective; no force-based selection',fontsize=10)
        fig.savefig(review/(action+'_optical.png'),dpi=150);fig.savefig(review/(action+'_optical.svg'));plt.close(fig)
        comparisons=[]
        for title,path in item['native_comparisons']:
            path=Path(path);d=json.loads(path.read_text());comparisons.append(dict(label=title,receipt=str(path),sha256=sha256(path),**{k:d[k]for k in ['force_closure_vector_rms_bw','moment_closure_vector_rms_Nm']}))
        if len(comparisons)!=3:raise ValueError('Keep framewise, chart-only and temporal-plus-chart controls')
        fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
        for (title,path),color in zip(item['native_comparisons'],['#a36b45','#8790a1','#4663d6']):
            path=Path(path)
            with np.load(path.parent/'closure.npz')as d:
                if not np.array_equal(d['times'],times):raise ValueError('Attribution control clocks differ')
                ax[0].plot(times,d['required_force'][:,1]/selected_bw(processed),label=title,color=color,lw=.8)
                ax[1].plot(times,np.linalg.norm(d['residual_force'],axis=1)/selected_bw(processed),color=color,lw=.8)
        with np.load(Path(item['native_comparisons'][-1][1]).parent/'closure.npz')as d:
            ax[0].plot(times,d['measured_force'][:,1]/selected_bw(processed),label='Measured native sum',color='#168064',lw=.8)
        ax[0].set_ylabel('Vertical force / BW');ax[1].set_ylabel('Force closure norm / BW');ax[1].set_xlabel('Physical acquisition time / s');ax[0].legend(fontsize=8,ncol=2)
        for a in ax:a.grid(alpha=.2)
        fig.suptitle('Same source loads, mass, clock and 30 Hz processing; no cutoff or residual-based selection',fontsize=10)
        fig.savefig(review/(action+'_closure.png'),dpi=150);fig.savefig(review/(action+'_closure.svg'));plt.close(fig)
        gold=json.loads(Path(item['gold_baseline']).read_text())
        page=reference_case(processed,Path(item['native_comparisons'][-1][1]).parent,review/action,
            Path(item['framewise_processed'])/'reference_kinematics.npz',previous_description='同一原始光学构建的旧逐帧 IK（经原 30 Hz 处理），并非独立金标')
        variants_summary=[dict(label=v['label'],body_rms_m=v['body_rms_m'],head_rms_m=v['head_rms_m'],maximum_all_body_step_rad=float(v['steps'].max()))for v in variants]
        processed_meta=json.loads((processed/'reference_kinematics.json').read_text())
        row=dict(action=action,original_id=processed_meta['source_original_id'],frames=len(times),selected_ik=str(chosen),
            reference_sha256=sha256(chosen/'reference.json'),optical=variants_summary,measured_controls=comparisons,gold_baseline=gold,
            selection='minimum registered complete-original optical objective; no force-based selection',formal_reference_qualification=False)
        results.append(row)
        table=''.join('<tr><td>'+html.escape(d['label'])+'</td>'+f'<td>{d["force_closure_vector_rms_bw"]:.4f}</td><td>{d["moment_closure_vector_rms_Nm"]:.2f}</td></tr>'for d in comparisons)
        summary='；'.join(f'{v["label"]}：身体 {v["body_rms_m"]*1000:.2f} mm，头部 {v["head_rms_m"]*1000:.2f} mm，全部骨段最大步长 {v["maximum_all_body_step_rad"]:.4f} rad'for v in variants_summary)
        id_text=(f'首个满足既有光学／力板关联规则的时窗：{gold["window"]["time_start_s"]:.3f}–{gold["window"]["time_end_s"]:.3f} s；实测每脚外力接入 ID，{gold["id_frames"]} 帧、{gold["id_channels"]} 通道均为有限值。该时窗未认证完整事件或整条记录，不能当作正式验收。'if gold.get('id_finite')else'暂未确定可独立关联的每脚实测时窗，保留原记录及未完成原因。')
        sections.append('<section><h2>'+html.escape(action)+'</h2><p>'+summary+'</p><img src="'+action+'_optical.png"><p>未以平滑程度代替标记拟合；头部并入躯干误差完整保留。</p><table><tr><th>同源对照</th><th>合力闭合 RMS / BW</th><th>合力矩闭合 RMS / Nm</th></tr>'+table+'</table><img src="'+action+'_closure.png"><p>'+id_text+'</p><a href="'+action+'/index.html">打开运动、光学点与原生力板同步回放</a></section>')
    rows=[]
    for d in batch['results']:
        meta=json.loads((Path(d['output'])/'reference.json').read_text())
        rows.append('<tr><td>'+html.escape(d['action']+'/'+d['initialization'])+'</td>'+f'<td>{d["final_costs"]["total_cost_m2"]:.6f}</td><td>{d["nfev"]}</td><td>{d["optimality"]:.3g}</td><td>'+html.escape(meta['optimizer_message'])+'</td></tr>')
    result=dict(time=stamp(),specification_sha256=sha256(specification),complete_original_records=2,registered_variant_runs=6,
        full_batch_index=spec['batch_index'],whole_original_results=results,original_ledger=spec['original_ledger'],
        source_candidates=ledger['candidate_original_records'],source_qualified_records=0,formal_groups_passed=0,
        external_X_predictions=False,user_visual_signoff='pending',all_failed_initializations_retained=True)
    save_json(output/'review.json',result);save_json(review/'report.json',result)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X：整段时序参考与实测外力归因</title><style>body{background:#f3f5f8;color:#253247;font:15px/1.75 system-ui;margin:0}main{max-width:1120px;margin:30px auto;padding:0 22px}h1{font-size:27px}h2{font-size:21px}section{background:white;border:1px solid #dce2eb;border-radius:12px;padding:22px;margin:18px 0}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e3e7ed;text-align:left;padding:8px}a{color:#304c8b}.tag{background:#fff0cf;color:#805800;padding:6px 12px;border-radius:16px}</style><main><span class="tag">方法开发证据 · 无正式通过组</span><h1>先固定参考，再检查实测闭合</h1><section><h2>本轮回答了什么</h2><p>按确认的“光学根＋全部标记时序 IK”处理两条已知分支跳变原记录，保留每条 raw／before／after 三种整段初值。姿态连续性和拟合代价只由光学确定。新增 FK 等价 Euler 表示对照，区分表示错误经过原 30 Hz 滤波产生的伪动态与时序姿态改善。共同评分带宽未在这里重选，原生测力波形未去偏、调时或拟合质量。</p><p>闭合改善只能说明这两条参考／表示链的问题有所缓解；不能证明参考解剖准确，也不能替代每脚外力准确性、完整事件或用户视觉验收。所有初始化及预算耗尽回执保留，相对目标变化停止不等于梯度达到容差或全局最优。</p></section>'''+''.join(sections)+'''<section><h2>完整多初值数值结果</h2><table><tr><th>动作／初值</th><th>完整光学目标</th><th>函数次数</th><th>投影梯度最大值</th><th>停止原因</th></tr>'''+''.join(rows)+'''</table><p>开合跳光学目标最低的初始化另有同目标数值续算；不按实测闭合在这些初始化中挑选。续算路径与所选版本见数值回执。</p></section><section><h2>分母与剩余工作</h2><p>415 个源导出归并为 388 条原记录，178 条有现成 B3D 参考、210 条缺参考；367 条存在至少一个光学投影候选区间，这并不等于支撑或完整测力已获资格。另 21 条不因没有此类候选而被直接排除。全部记录留在资格账本，参考／求解工具链失败不决定源资格。</p><p>下一步是独立核实活动接触、测力关联、完整事件和参考质量，然后按完整分母推进 Han 分受试者开发。当前没有正式验收组、未选择 X 方法、未冻结外验，OpenCap／Grouvel／LAAS 的预测仍锁定。灰色旧运动只是同源逐帧 IK 对照，不是独立金标。</p><a href="report.json">完整回执</a> · <a href="../20261122_x_temporal_v28/index.html">窗口试跑与历史失败</a></section><p>生成时间：'''+html.escape(result['time'])+'''。未修改 plans、冻结 K 或其他 agent 的文件与进程。</p></main></html>'''
    (review/'index.html').write_text(page)
    return result


def selected_bw(processed):
    return json.loads((Path(processed)/'reference_kinematics.json').read_text())['bw_N']
