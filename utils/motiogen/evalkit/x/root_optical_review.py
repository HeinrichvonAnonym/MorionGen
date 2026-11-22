"""Optical root-trajectory CV and physical pose changes, without load data."""
import html
import json
from pathlib import Path
import numpy as np

from .common import save_json,sha256,stamp


def run(inputs,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve optical root review versions')
    output.mkdir(parents=True);sections=[];results=[]
    for path in map(Path,inputs):
        cv=json.loads((path/'optical_cv.json').read_text());name=path.name
        with np.load(path/'root_optical_fit.npz')as d:
            times=d['times'];translation=d['origins']-d['raw_origins'];delta=np.swapaxes(d['raw_rotations'],-1,-2)@d['rotations']
        angle=np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1));zero=next(r for r in cv['candidates']if r['tau_s']==0);chosen=next(r for r in cv['candidates']if r['tau_s']==cv['selected_tau_s'])
        improvement=(zero['held_marker_vector_rmse_m']-chosen['held_marker_vector_rmse_m'])*1e6
        diffs=[b['mean_squared_error_m2']-a['mean_squared_error_m2']for a,b in zip(zero['time_blocks'],chosen['time_blocks'])]
        fig,ax=plt.subplots(4,1,figsize=(11,10),layout='constrained')
        ms=np.array([r['tau_s']for r in cv['candidates']])*1000;error=np.array([r['held_marker_vector_rmse_m']for r in cv['candidates']])*1000
        ax[0].plot(ms,error,color='#7a8494',lw=1)
        for i,r in enumerate(cv['candidates']):ax[0].scatter(ms[i],error[i],color='#4663d6'if r['eligible']else'#bc5d50',marker='o'if r['eligible']else'x')
        ax[0].scatter([cv['selected_tau_s']*1000],[cv['selected_held_marker_vector_rmse_m']*1000],marker='*',s=110,color='#168064',label='Optical CV choice')
        ax[0].set_xscale('symlog',linthresh=8);ax[0].set_xlim(0,float(ms.max())*1.05);ax[0].set_xlabel('Spline time scale tau / ms (not a selected force cutoff)');ax[0].set_ylabel('Held-marker RMS / mm');ax[0].legend(fontsize=8)
        ratios=[max(f['root_marker_change_coordinate_rms_m']/f['training_discrepancy_coordinate_rms_m']for f in r['folds'])for r in cv['candidates']]
        ax[1].plot(ms,ratios,'o-',color='#9a56ac');ax[1].axhline(1,color='#bc5d50',ls='--',label='Registered optical discrepancy budget');ax[1].set_xscale('symlog',linthresh=8);ax[1].set_xlim(0,float(ms.max())*1.05);ax[1].set_xlabel('Spline time scale tau / ms');ax[1].set_ylabel('Maximum training change / budget');ax[1].legend(fontsize=8)
        for j,label in enumerate(['World X','World Y','World Z']):ax[2].plot(times,translation[:,j]*1000,label=label,lw=.8)
        ax[2].set_ylabel('Root origin change / mm');ax[2].legend(fontsize=8,ncol=3);ax[2].set_xlabel('Physical source time / s')
        ax[3].plot(times,np.rad2deg(angle),color='#4663d6',lw=.8);ax[3].set_ylabel('Root SO(3) change / deg');ax[3].set_xlabel('Physical source time / s')
        for a in ax:a.grid(alpha=.2)
        fig.suptitle(name+f': whole-marker optical holdout; improvement vs instantaneous root = {improvement:.2f} micrometres',fontsize=11)
        fig.savefig(output/(name+'.png'),dpi=150);fig.savefig(output/(name+'.svg'));plt.close(fig)
        rows=[]
        for r in cv['candidates']:
            label='已选'if r['tau_s']==cv['selected_tau_s']else'对照'
            rows.append('<tr>'+f'<td>{r["tau_s"]*1000:.3f}</td><td>{r["held_marker_vector_rmse_m"]*1000:.6f}</td><td>{r["eligible"]}</td><td>{label}</td></tr>')
        row=dict(action=name,source=str(path),frames=cv['frames'],pelvis_markers=len(cv['marker_names']),selected_tau_s=cv['selected_tau_s'],
            static_correlation_time_s=cv['static_correlation_time_s'],held_error_reduction_vs_raw_micrometres=improvement,
            descriptive_blocks_improved=int(np.sum(np.array(diffs)<0)),descriptive_blocks_total=len(diffs),
            root_marker_change_coordinate_rms_m=cv['final_root_marker_change_coordinate_rms_m'],
            root_origin_maximum_change_m=float(np.linalg.norm(translation,axis=1).max()),root_SO3_maximum_change_rad=float(angle.max()),
            CV_receipt_sha256=sha256(path/'optical_cv.json'),formal_reference_qualification=False)
        results.append(row)
        sections.append('<section><h2>'+html.escape(name)+'</h2><p>'+f'{cv["frames"]} 个完整原记录帧、{len(cv["marker_names"])} 个骨盆标记。相对逐帧刚体根，完整留出 RMS 仅降低 {improvement:.2f} μm；{row["descriptive_blocks_improved"]}/{len(diffs)} 个时间块的均方误差改善。这些块并非独立试验，不能据此宣称统计显著或解剖准确。</p><table><tr><th>τ / ms</th><th>留出 RMS / mm</th><th>全部训练折满足不确定性预算</th><th>用途</th></tr>'+''.join(rows)+'</table><img src="'+name+'.png"><p>根轨迹导致拟合骨盆标记位置的坐标 RMS 变化为 '+f'{cv["final_root_marker_change_coordinate_rms_m"]*1000:.3f} mm。观察不确定性是光学／模型不一致的工程尺度，不是独立置信区间；没有按实测外力加大平滑。</p></section>')
    result=dict(time=stamp(),role='root_trajectory_optical_CV_and_pose_review_only',source_original_records=len(results),rows=results,
        no_force_or_X_score_read=True,formal_reference_qualification=False,user_visual_signoff='pending')
    save_json(output/'report.json',result)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X 根轨迹：光学留出证据</title><style>body{font:15px/1.75 system-ui;background:#f3f5f8;color:#253247;margin:0}main{max-width:1120px;margin:30px auto;padding:0 22px}section{background:white;border:1px solid #dce2eb;border-radius:12px;padding:24px;margin:20px 0}h1{font-size:27px}h2{font-size:21px}img{width:100%}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e3e7ed;text-align:left;padding:8px}a{color:#304c8b}</style><main><h1>光学不确定性约束的根轨迹对照</h1><section><p>按已接受的新假设增加对照，保留逐帧固定光学根。所有骨盆标记最终参与拟合；每次留出一整条动态标记，仅用其余标记拟合，再预测被留出的点。先对世界坐标中的点轨迹施加共同的自然三次样条算子，再恢复正确刚体姿态；没有平滑 Euler 角。</p><p>时间尺度网格由静态骨盆局部残差的 1/e 相关时间生成，7 个倍数是工程约定。训练折的轨迹改变量必须在静态加动态刚体簇残差预算内；单位预算倍数不是生理标准。整记录选一个 τ，未读外力或 X 误差。时间块只用于保留相关性信息；9 个标记折也不是 9 个独立受试者。</p><p>这只能辨认部分独立标记误差。所有标记共享的皮肤或相机位移仍不可辨识，因此不能靠本光学留出结果证明根的真实加速度，也不能任意增加平滑来闭合动力学。自然样条端点效应与全部原始时间均保留。</p></section>'''+''.join(sections)+'''<section><p>下一层需在原模型、全部标记与原时序关节目标下重拟合其余关节，再分别报告“只改根”和“改根＋关节重拟合”的实测合力、合力矩与 ID。合力改善不能代替合力矩或每脚准确性验收，当前无正式通过组。</p><a href="report.json">光学证据回执</a> · <a href="../20261122_x_status_v55/index.html">此前固定根对照与 X 失败归因</a></section></main></html>'''
    (output/'index.html').write_text(page);return result
