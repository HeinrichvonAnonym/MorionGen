"""Attribution and visual review of the complete first Han grid; no selection."""
import html
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull

from .bandwidth import common_pair
from .common import ROOT,save_json,sha256
from .identifiability import balance_spans,fixed_force_cop_ranges
from .experiment import load_pilot_contacts
from .opensim_io import export_loads,inverse_dynamics
from .review import clean
from .solver import Contact
from .storage import read_text
from .wrench import WrenchSeries,required_wrench


def run(pilot,reference,output,review,score_report=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import opensim as osim
    osim.Logger.removeFileSink()
    pilot,reference,output,review=map(Path,(pilot,reference,output,review))
    if output.exists() or review.exists():raise FileExistsError('Preserve prior development feedback and visual versions')
    output.mkdir(parents=True);review.mkdir(parents=True);tick=time.monotonic()
    registration=json.loads((pilot/'registration.json').read_text());results=json.loads((Path(score_report) if score_report else pilot/'pilot.json').read_text())
    if score_report and results['pilot_registration_sha256']!=sha256(pilot/'registration.json'):raise ValueError('Updated scores are not bound to the original pilot')
    config_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';config=json.loads(config_path.read_text())
    if sha256(reference)!=registration['reference_sha256'] or sha256(config_path)!=registration['config_sha256']:raise ValueError('Registered pilot inputs changed')
    meta=json.loads(reference.with_suffix('.json').read_text());window=registration['window'];sl=slice(window['first_frame'],window['last_frame']+1)
    with np.load(reference) as d:k={key:d[key] for key in d.files}
    f,m,com=required_wrench(**{key:k[key] for key in ('times','centers','rotations','masses','inertias_body','gravity')})
    f,m,com=f[sl],m[sl],com[sl];times=k['times'][sl];bw=meta['bw_N'];height=meta['height_m']
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz');physics=WrenchSeries.load(pilot/'physics_only.npz')
    contacts=load_pilot_contacts(pilot,gold,config)
    spans=balance_spans(contacts,com,height);frames=np.unique(np.linspace(0,len(times)-1,11).astype(int))
    bounds=[]
    for frame in frames:
        try:bounds.append(dict(frame=int(frame),time_s=float(times[frame]),ranges=fixed_force_cop_ranges(contacts,physics.force,physics.moment,com,bw,frame)))
        except Exception as exc:bounds.append(dict(frame=int(frame),status='diagnostic_failure',error=type(exc).__name__+': '+str(exc)))
    save_json(output/'identifiability.json',dict(spans=spans,cop_ranges_at_fixed_physics_forces_and_net_moment=bounds,
        sampling='11 uniformly spaced source-window frames, fixed independently of GT and prediction errors',
        not_confidence_intervals=True,no_method_selection=True))
    native_indices=np.rint((times-gold.times[0])*2000).astype(int)
    optical_gold=WrenchSeries(times,gold.force[native_indices],gold.moment[native_indices],gold.reference[native_indices],
        gold.force_valid[native_indices],gold.moment_valid[native_indices],gold.contacts).validate()
    # The saved physical map is an algebraic diagnostic, not a cache supplied to
    # production prediction. Its construction used full-record derivatives.
    with np.load(pilot/'physical_joint_map.npz') as d:
        joint_names=d['joint_names'].tolist();mapping=d['map'];offset=d['offset'];joint_refs=d['contact_references']
    def net_joints(w):
        from .wrench import shift_moment
        moments=shift_moment(w.force,w.moment,w.reference,joint_refs)
        loads=np.concatenate([np.concatenate([w.force[:,i]/bw,moments[:,i]/(bw*height)],axis=1) for i in range(len(contacts))],axis=1)
        return (offset+np.einsum('tij,tj->ti',mapping,loads)).reshape(len(times),-1,3)*bw*height
    gold_joints=net_joints(optical_gold)
    gold_t,gold_labels,gold_id,_=read_text((pilot/'gold_id/net_joint_moments.sto').read_text())
    target_labels=[part+'_'+side+'_moment' for side in ['l','r'] for part in ['hip_flexion','knee_angle','ankle_angle']]
    choices=[];diagnostics=[]
    metric_names=['force_full_bw','force_contact_bw','cop_planar_m','free_moment_bwh']
    matrix=[]
    for row in results['results']:
        if row['status']!='diagnostic_scored':
            diagnostics.append(dict(id=row['id'],status='retained_prediction_pipeline_failure'));matrix.append([np.nan]*8);continue
        prediction=WrenchSeries.load(pilot/row['id']/'prediction.npz');dest=output/row['id'];dest.mkdir()
        _,loads=export_loads(prediction,dest/'loads')
        ti,labels,values=inverse_dynamics(meta['model'],reference.parent/'kinematics.mot',loads,dest/'id',[times[0],times[-1]])
        if not np.array_equal(np.round(ti,7),np.round(gold_t,7)) or labels!=gold_labels or not np.isfinite(values).all():raise ValueError('Paired ID clock/channel/finiteness differs')
        differences={label:float(np.sqrt(np.mean((values[:,labels.index(label)]-gold_id[:,labels.index(label)])**2))) for label in target_labels if label in labels}
        pj=net_joints(prediction);np.savez_compressed(dest/'physical_joint_comparison.npz',times=times,joint_names=np.array(joint_names),gold_Nm=gold_joints,prediction_Nm=pj)
        diagnostics.append(dict(id=row['id'],status='paired_ID_diagnostic',coordinate_moment_difference_rmse_Nm=differences,
            physical_joint_moment_difference_vector_rmse_Nm={name:float(np.sqrt(np.mean(np.sum((pj[:,j]-gold_joints[:,j])**2,axis=1)))) for j,name in enumerate(joint_names)},accuracy_hard_line=None))
        rg,rp=common_pair(gold,prediction,config['bandwidth_rule'],bw,gold.times)
        error_force=f-prediction.force.sum(axis=1)
        fig,ax=plt.subplots(4,2,figsize=(11,9),sharex='row',layout='constrained')
        for c in range(2):
            ax[0,c].plot(rg.times,rg.force[:,c,1]/bw,color='#168064',label='Measured, common bandwidth')
            ax[0,c].plot(rp.times,rp.force[:,c,1]/bw,color='#c57622',label='Predicted, common bandwidth')
            ax[0,c].plot(gold.times,gold.force[:,c,1]/bw,color='#168064',alpha=.25,lw=.5,label='Native 2000 Hz')
            ax[0,c].set_title(gold.contacts[c]['id']);ax[0,c].set_ylabel('Vertical force / BW')
            loaded=rg.cop_valid[:,c];valid=loaded & rp.cop_valid[:,c]
            for component,color in [(0,'#4663d6'),(2,'#c57622')]:
                err=np.full(len(rg.times),np.nan);err[valid]=(rp.cop[valid,c,component]-rg.cop[valid,c,component])*100
                ax[1,c].plot(rg.times,err,label='x' if component==0 else 'z',color=color)
            ax[1,c].axhline(2,color='#a7433b',ls='--',lw=.7);ax[1,c].axhline(-2,color='#a7433b',ls='--',lw=.7)
            ax[1,c].set_ylabel('COP component error (cm)');ax[1,c].legend(fontsize=7)
            free=np.linalg.norm(rp.free_moment[:,c]-rg.free_moment[:,c],axis=1)/(bw*height)
            ax[2,c].plot(rg.times,free,color='#7e53ac');ax[2,c].set_ylabel('Free-moment error / BWh')
            if c==0:
                ax[3,c].plot(times,np.linalg.norm(f-optical_gold.force.sum(axis=1),axis=1)/bw,label='Measured closure',color='#168064')
                ax[3,c].plot(times,np.linalg.norm(error_force,axis=1)/bw,label='Predicted closure',color='#c57622');ax[3,c].set_ylabel('Force closure norm / BW')
            else:
                for label in target_labels:
                    if label in labels:ax[3,c].plot(ti,values[:,labels.index(label)]-gold_id[:,labels.index(label)],label=label.replace('_moment',''),lw=.8)
                ax[3,c].set_ylabel('Paired ID difference (Nm)')
            ax[3,c].set_xlabel('Physical source time (s)')
        for a in ax.ravel():a.grid(alpha=.18)
        ax[0,0].legend(fontsize=6);ax[3,0].legend(fontsize=7);ax[3,1].legend(fontsize=6)
        fig.suptitle(row['id']+' — diagnostic interval; no complete-event / record acceptance',fontsize=10)
        image=row['id'].replace('@','_')+'.png';vector=image.replace('.png','.svg')
        fig.savefig(review/image,dpi=130);fig.savefig(review/vector);plt.close(fig)
        choices.append(dict(id=row['id'],force=prediction.force,point=prediction.reference,cop=rp.cop[native_indices],cop_valid=rp.cop_valid[native_indices],image=image,vector=vector))
        matrix.append([next((q['value']/q['limit'] for q in row['metrics'] if q['contact']==desc['id'] and q['name']==name and q.get('value') is not None),np.nan) for desc in gold.contacts for name in metric_names])
        save_json(output/'id_diagnostics.json',dict(candidates=diagnostics,no_ID_accuracy_hard_line=True))
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained');array=np.array(matrix)
    im=ax.imshow(np.clip(array,0,3),aspect='auto',cmap='RdYlGn_r',vmin=0,vmax=2)
    ax.set_xticks(range(8),['L force','L contact F','L COP','L free M','R force','R contact F','R COP','R free M'],rotation=25,ha='right',fontsize=8)
    ax.set_yticks(range(len(results['results'])),[r['id'] for r in results['results']],fontsize=8)
    for i in range(len(array)):
        for j in range(8):ax.text(j,i,'missing' if np.isnan(array[i,j]) else f'{array[i,j]:.2f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im,ax=ax,label='Error / unchanged acceptance line; >1 fails; missing is failure')
    ax.set_title('Complete registered Han grid, first diagnostic interval; no selection / formal record pass',fontsize=10)
    fig.savefig(review/'grid.png',dpi=140);fig.savefig(review/'grid.svg');plt.close(fig)
    with np.load(Path(meta['reference_ik'])/'optical_reference_audit.npz') as d:optical=d['observed'][sl]
    region_polygons=[]
    for frame in range(len(times)):
        polygons=[]
        for contact in contacts:
            v=contact.vertices[frame]
            polygons.append(v[ConvexHull(v[:,[0,2]]).vertices] if np.linalg.matrix_rank(v[:,[0,2]]-v[0,[0,2]])==2 else v)
        region_polygons.append(polygons)
    rg,_=common_pair(gold,physics,config['bandwidth_rule'],bw,gold.times)
    data=dict(times=times,origins=k['origins'][sl],body_names=k['body_names'].tolist(),edges=[[int(p),i] for i,p in enumerate(k['body_parents']) if p>=0],
        head=None,optical=optical,force=optical_gold.force,point=optical_gold.reference,cop=rg.cop[native_indices],cop_valid=rg.cop_valid[native_indices],
        com=com,required=f,complete=np.zeros(len(times),bool),missing=['diagnostic only']*len(times),bw=bw,height_m=height,reference_reconstruction=True,
        predicted_force=choices[0]['force'],predicted_point=choices[0]['point'],predicted_cop=choices[0]['cop'],predicted_cop_valid=choices[0]['cop_valid'],
        candidates=choices,contact_regions=region_polygons,pilot_reference=True)
    template=Path(__file__).with_name('viewer.html').read_text()
    page=template.replace('__DATA__',json.dumps(clean(data),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')).replace('__TITLE__',html.escape(meta['source_original_id'])).replace('__SOURCE__',html.escape(str(pilot)))
    page=page.replace('R + 上游测力分配链路：','固定 R + 实测／估计外力：')
    page=page.replace('href="synchronization.svg"','id="case-vector" href="legacy.svg"')
    begin='固定配套参考运动和惯性模型，检查运动回读、外力导出、物理时间与 ID。当前外力是上游根据传感器数据分配的每脚输出，不能直接当作独立每脚 GT；原始力板分配尚待认证。此页不能证明外力估计准确或阶段通过。'
    page=page.replace(begin,'Han 开发诊断：固定独立光学 IK 与配套惯性模型；逐脚测量来自作者分板标注和光学投影一致的两块独立力板。接触输入为实测阈值二值标签，允许区域是未经 COP 拟合的足部标记投影凸包。全部 13 个配置原样报告，尚未进行参数选择、完整事件或原记录验收。')
    if registration.get('sole_geometry_receipt_sha256'):
        page=page.replace('允许区域是未经 COP 拟合的足部标记投影凸包。','允许区域来自配套显示网格和静态光学标定的固定平面足底包络，经固定运动携带后投影至地面；它是独立几何近似，并非个体实测足底轮廓或实时压力接触域。保留原力矩参考点及全部参数，没有用 COP／预测误差扩边界。')
    page=page.replace('橙圈：有效承重 COP。','绿点：测得承重 COP；橙点／箭头：估计 COP／外力；绿色边框：给定允许区域；橙色小点：原始光学标记。')
    page=page.replace('灰色区间为源文件标记的测力不完整阶段；仍完整保留，不按残余大小删去。源处理、质量与时钟差异分别审计，低闭合残余不替代每脚准确性。','同一 20 Hz、6 阶共同算子作用于双方的力和原点力矩；绿色淡线保留 2000 Hz 原生垂直力。COP 分量虚线仅为读图参考，正式指标使用平面矢量 RMSE。缺失预测不缩小承重掩码。')
    page=page.replace('__BLOCKERS__','<li>此窗按源证据取时间最早区间，只做计时和归因，未认证完整功能事件。</li><li>固定参考仍有头部并入躯干及光学拟合误差；源资格和正式分母待完成。</li><li>没有候选凭本窗口获得资格；未进行外验预测或参数选择。</li>')
    page=page.replace('<section class="card"><h2>当前资格限制</h2>','<section class="card"><h2>全部候选，按登记顺序</h2><img src="grid.png" alt="13 个候选的归一误差矩阵"><a href="grid.svg">矢量图</a></section><section class="card"><h2>当前资格限制</h2>')
    (review/'index.html').write_text(page)
    save_json(review/'review_receipt.json',dict(status='Han_development_diagnostic_only',pilot=str(pilot),diagnostics=str(output),
        candidates=len(choices),default_candidate='legacy; registry order, not score selection',user_visual_signoff='pending',formal_groups_passed=0))
    receipt=dict(status='diagnostic_attribution_complete_no_method_selection',cases=len(choices),review=str(review/'index.html'),elapsed_s=time.monotonic()-tick)
    save_json(output/'diagnostics.json',receipt);return receipt
