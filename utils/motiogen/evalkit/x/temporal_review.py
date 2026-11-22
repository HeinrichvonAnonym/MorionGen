"""Optical-only, full-body review of temporal reference pilot variants."""
import html
import json
from pathlib import Path
import numpy as np

from .common import save_json,sha256,stamp
from .opensim_io import reference_kinematics
from .storage import read_text,write_motion


def rotation_steps(rotations):
    delta=np.swapaxes(rotations[:-1],-1,-2)@rotations[1:]
    return np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1))


def run(root,output,review,version2_folder='reference_temporal_correlated_pilots_v24'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import opensim as osim
    osim.Logger.removeFileSink()
    root,output,review=map(Path,(root,output,review))
    if output.exists() or review.exists():raise FileExistsError('Preserve prior reference review versions')
    output.mkdir(parents=True);review.mkdir(parents=True);all_rows=[];sections=[]
    for action,index,center in [('ballethighleg',24,1059),('jumpingjack',32,866)]:
        old=root/f'reference_optical_root_batch_v12/{index:04d}/ik';meta=json.loads((old/'reference.json').read_text());model=Path(meta['calibration'])/'calibrated_model.osim'
        first,last=center-80,center+80;sl=slice(first,last+1);times,labels,q,_=read_text((old/'kinematics_raw.mot').read_text());times=times[sl];motion=output/(action+'_baseline.mot');write_motion(motion,times,labels,q[sl])
        with np.load(old/'optical_reference_audit.npz')as d:observed=d['observed'][sl];names=d['names'].tolist();base_error=d['marker_error_m'][sl]
        base=reference_kinematics(model,motion);head=np.array([n.startswith('head_')for n in names]);body_names=base['body_names'].tolist();variants=[dict(id='framewise',k=base,error=base_error,reference=str(old),baseline=True)]
        for version,folder in [('v1','reference_temporal_pilots_v23'),('v2',version2_folder)]:
            for start in ['raw','before','after']:
                path=root/folder/action/start
                receipt=json.loads((path/'reference.json').read_text());registration=json.loads((path/'registration.json').read_text());k=reference_kinematics(model,path/'kinematics_raw.mot')
                if not np.allclose(k['times'],times,atol=1e-10,rtol=0)or not np.array_equal(k['body_names'],base['body_names']):raise ValueError('Reference clocks or body identities changed')
                with np.load(path/'optical_reference_audit.npz')as d:
                    error=d['marker_error_m']
                    if not np.array_equal(d['observed'],observed,equal_nan=True):raise ValueError('Reference optical observations changed')
                variants.append(dict(id=version+'_'+start,k=k,error=error,reference=str(path),receipt=receipt,registration=registration,version=version,start=start))
        selected={version:min([v for v in variants if v.get('version')==version],key=lambda v:v['receipt']['final_costs']['total_cost_m2'])['id']for version in ['v1','v2']}
        curves=[];table=[]
        for v in variants:
            steps=rotation_steps(v['k']['rotations']);frame,body=np.unravel_index(np.argmax(steps),steps.shape);err=v['error']
            row=dict(action=action,id=v['id'],frames=len(times),first_source_frame=first,last_source_frame=last,
                body_marker_rms_m=float(np.sqrt(np.nanmean(err[:,~head]**2))),head_marker_rms_m=float(np.sqrt(np.nanmean(err[:,head]**2))),
                maximum_all_body_rotation_step_rad=float(steps.max()),worst_body=body_names[body],worst_time_s=float(times[frame+1]),
                original_model_sha256=sha256(model),reference=v['reference'],formal_qualification=False)
            if not v.get('baseline'):row.update(objective=v['receipt']['final_costs'],optimizer_success=v['receipt']['optimizer_success'],optimizer_message=v['receipt']['optimizer_message'],optimality=v['receipt']['optimality'],nfev=v['receipt']['nfev'],config_sha256=v['registration']['config_sha256'])
            all_rows.append(row);table.append('<tr><td>'+html.escape(v['id'])+'</td>'+f'<td>{row["body_marker_rms_m"]*1000:.2f}</td><td>{row["head_marker_rms_m"]*1000:.2f}</td><td>{steps.max():.4f}</td><td>{html.escape(body_names[body])}</td><td>{row.get("optimizer_success","基线")}</td></tr>')
            if v['id']=='framewise' or v['id']in selected.values():curves.append(v)
            np.savez_compressed(output/(action+'_'+v['id']+'_full_body_FK.npz'),times=times,rotations=v['k']['rotations'],origins=v['k']['origins'],body_names=v['k']['body_names'])
        fig,ax=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained')
        for v,color in zip(curves,['#7a8494','#4663d6','#c57622']):
            label=v['id'];steps=rotation_steps(v['k']['rotations']);ax[0].plot(times[1:],steps.max(axis=1),label=label,color=color)
            ax[1].plot(times,np.sqrt(np.nanmean(v['error'][:,~head]**2,axis=1))*1000,label=label,color=color)
            ax[2].plot(times,np.sqrt(np.nanmean(v['error'][:,head]**2,axis=1))*1000,label=label,color=color)
        ax[0].set_ylabel('Maximum ALL-body step / rad');ax[1].set_ylabel('Body marker RMS / mm');ax[2].set_ylabel('Head-in-torso RMS / mm');ax[2].set_xlabel('Physical source time / s')
        for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
        fig.suptitle(action+': raw physical rotations and optical fit; objective-based whole-window starts, no force read',fontsize=10);fig.savefig(review/(action+'_curves.png'),dpi=150);fig.savefig(review/(action+'_curves.svg'));plt.close(fig)
        chosen=next(v for v in variants if v['id']==selected['v2']);fig=plt.figure(figsize=(12,5),layout='constrained')
        for panel,frame in enumerate([center-first-1,center-first]):
            a=fig.add_subplot(1,2,panel+1,projection='3d');points=observed[frame];a.scatter(points[:,0],points[:,2],points[:,1],color='#333333',s=8,alpha=.5,label='Raw optical')
            for k,color,label in [(base,'#7a8494','Framewise'),(chosen['k'],'#c57622',chosen['id'])]:
                pos=k['origins'][frame]
                for b,parent in enumerate(k['body_parents']):
                    if parent<0:continue
                    pair=pos[[parent,b]];a.plot(pair[:,0],pair[:,2],pair[:,1],color=color,alpha=.8)
                a.scatter(pos[:,0],pos[:,2],pos[:,1],s=8,color=color,label=label)
            mid=np.nanmedian(points,axis=0);a.set_xlim(mid[0]-.95,mid[0]+.95);a.set_ylim(mid[2]-.95,mid[2]+.95);a.set_zlim(0,2);a.set_box_aspect((1.9,1.9,2));a.view_init(elev=15,azim=-65);a.set_xlabel('World X / m');a.set_ylabel('World Z / m');a.set_zlabel('World Y / m');a.set_title(f'{times[frame]:.3f} s');a.legend(fontsize=8,loc='upper left')
        fig.suptitle('Schematic bone origins, not anatomical surface reconstruction; same source observations',fontsize=10);fig.savefig(review/(action+'_poses.png'),dpi=150);fig.savefig(review/(action+'_poses.svg'));plt.close(fig)
        sections.append('<section><h2>'+html.escape(action)+'</h2><p>所有初值原样保留。图中每版取整窗口目标最低的初值，只作诊断展示；不同噪声模型之间不按目标值比较，未收敛不算通过。</p><table><tr><th>版本／初值</th><th>身体 RMS / mm</th><th>头部 RMS / mm</th><th>最大全部骨段步长 / rad</th><th>骨段</th><th>优化器收敛</th></tr>'+''.join(table)+'</table><img src="'+action+'_curves.png" alt="全部骨段旋转步长、身体与头部光学拟合"><img src="'+action+'_poses.png" alt="同钟原始光学点、逐帧参考和时序参考姿态"><p><a href="'+action+'_curves.svg">曲线 SVG</a> · <a href="'+action+'_poses.svg">姿态 SVG</a></p></section>')
    result=dict(time=stamp(),role='optical temporal reference diagnostics; no measured/predicted external loads read',original_records=2,variant_runs=12,rows=all_rows,
        all_body_FK_checked=True,formal_reference_qualification=False,X_accuracy_acceptance=False,visual_signoff='pending',boundary_caveat='161-frame windows only; complete-record temporal fitting and boundary continuity remain required')
    save_json(output/'review.json',result);save_json(review/'report.json',result)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X 时序参考：光学证据与拟合代价</title><style>body{background:#f3f5f8;color:#253247;font:15px/1.75 system-ui;margin:0}main{max-width:1120px;margin:30px auto;padding:0 22px}h1{font-size:27px}h2{font-size:21px}section{background:white;border:1px solid #dce2eb;border-radius:12px;padding:22px;margin:18px 0}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #e3e7ed;text-align:left;padding:8px}a{color:#304c8b}.tag{background:#fff0cf;color:#805800;padding:6px 12px;border-radius:16px}</style><main><span class="tag">参考方法开发 · 尚未取得正式资格</span><h1>固定光学根、原模型与全部标记的时序 IK</h1><section><h2>实验口径</h2><p>按已确认的时序 IK 推进。保持光学根、惯性／关节模型与全部有效原始标记；只由光学确定连续性，不读外力或 X 误差。目标惩罚模型相对光学刚体观测的三维旋转误差突变，保留真实快速运动。率观测与位置观测来自同一光学资料，这是一项工程正则，不能当成独立似然或生理标准。</p><p>两条 31 帧计时试跑各约 3 秒，随后在同两条原记录的 161 帧窗口上保留 raw／before／after 三种整段初值。v1 使用独立噪声近似；静态残差 lag-1 相关约 0.919，且动态模型不一致不能当成微米级仪器噪声。v2 因此分别估计完整原记录的刚体簇残差幅度和相邻帧增量不确定性，权重仍为 1，未使用外力选解或调带宽。</p><p>v2 的数值续算使用同一物理目标、同一原始边界与停止容差。表中的优化器成功表示达到所报告的停止条件；相对目标变化停止不等于投影梯度已达到容差，更不证明全局最优或参考准确性。完整回执保留停止原因与投影梯度。</p><p>解析标记与旋转导数在真实 CustomJoint／耦合模型上的最大误差约 3×10⁻¹⁰，稀疏目标方向导数相对误差约 3.3×10⁻⁹；自动检查与数值优化收敛都不能代替参考准确性与 X 验收。</p></section>'''+''.join(sections)+'''<section><h2>仍需完成</h2><p>这些是窗口诊断，不能认证整条原记录。必须继续检查整段收敛、窗口边界、全部骨段、标记拟合代价与头部并入躯干误差，再建立同一固定参考下的实测闭合与 X 对照。当前无正式通过组，外验预测仍锁定。</p><p>415 个源文件已归并为 388 条原记录，178 条有现成 B3D 参考，缺参考原记录为 210 条；重复导出、不同初值或参考版本不增加独立记录数。旧逐帧批次在数据盘未挂载后已不再运行，最后落盘 86/232 个旧导出任务、10 个参考工具链失败；该旧任务数不是正式分母，所有回执保留。</p><p><a href="report.json">完整数值回执</a> · <a href="../20261122_x_method_v5.html">此前 X 方法与身份审计</a> · <a href="../20261122_x_reference_branch_v17/index.html">逐帧分支诊断</a></p></section><p>快照：'''+html.escape(result['time'])+'''。未运行冻结 K 拟合、肌肉力或关节内部载荷。</p></main></html>'''
    (review/'index.html').write_text(page);return result
