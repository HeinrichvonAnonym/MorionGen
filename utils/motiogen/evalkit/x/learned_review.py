"""Traceable learned-control progress, all held-out curves and fixed-case viewers."""
import html
import json
from pathlib import Path

import numpy as np

from .bandwidth import common_pair,common_bandwidth,on_analysis_clock
from .common import ROOT, save_json, stamp
from .experiment import load_contacts
from .review import clean
from .wrench import WrenchSeries


def build(reference_batch, data_output, cv_output, destination, input_audit=None, common_audit=None, event_scores=None, event_root=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reference_batch, data_output, cv_output, destination = map(Path, (reference_batch, data_output, cv_output, destination))
    destination.mkdir(parents=True, exist_ok=True)
    refs = [json.loads(p.read_text()) for p in sorted(reference_batch.glob('*/case.json'))]
    records = [json.loads(p.read_text()) for p in sorted(data_output.glob('*/record.json'))]
    cv = json.loads((cv_output/'index.json').read_text()) if (cv_output/'index.json').exists() else dict(status='not_started', results=[])
    combined={(r['subject'],r['id'],r['original_id']):r for r in cv['results']}
    for receipt in cv_output.glob('*/index.json'):
        for row in json.loads(receipt.read_text())['results']:
            combined[(row['subject'],row['id'],row['original_id'])]=row
    if event_scores:
        for row in json.loads((Path(event_scores)/'index.json').read_text())['results']:
            combined[(row['subject'],row['id'],row['original_id'])]=row
    rows=sorted(combined.values(),key=lambda r:(r['subject'],r['ridge'],r['id']))
    successful = [r for r in rows if r['status'] in ('diagnostic_scored','diagnostic_with_source_events_scored')]
    summary = dict(time=stamp(), status='Han learned-control diagnostic; no formal qualification',
                   reference_completed=len(refs), reference_successes=sum(r['status']=='reference_diagnostic_complete_not_qualified' for r in refs),
                   expected_reference_originals=7, data_originals=len(records), held_out_rows=len(rows),
                   scored_rows=len(successful), pipeline_failures=len(rows)-len(successful), CV_status=cv['status'],
                   continuous_passes=sum(r['continuous_metrics_pass'] for r in successful if r['mode']!='raw_regression'),
                   event_scored_rows=sum(r['status']=='diagnostic_with_source_events_scored'for r in rows),
                   all_applicable_diagnostic_passes=sum(r.get('all_applicable_diagnostic_metrics_pass',False)for r in successful if r['mode']!='raw_regression'),
                   original_source_denominator=388, formal_groups_passed=0, method_selected=False,
                   full_Han_CV_complete=False, nested_inner_selection_complete=False, user_visual_signoff='pending')
    save_json(destination/'summary.json', summary)
    rule = json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text())['bandwidth_rule']
    links = []
    names = ['force_full_bw','force_contact_bw','cop_planar_m','free_moment_bwh','vertical_peak_bw','impulse_per_bw_duration']
    annotations={json.loads(p.read_text())['original_id']:json.loads(p.read_text())for p in Path(event_root).glob('*/events.json')} if event_root else {}
    for record in records:
        subject = record['subject']
        current = [r for r in rows if r['original_id'] == record['original_id']]
        if not current:
            continue
        folder = destination/subject
        folder.mkdir(exist_ok=True)
        matrix = np.array([[max((m['value']/m['limit'] for m in r.get('metrics',[]) if m['contact']=='foot_'+s and m['name']==n and m.get('value') is not None),default=np.nan)
                           for s in ['l','r'] for n in names] for r in current])
        fig, ax = plt.subplots(figsize=(14, 7), layout='constrained')
        im = ax.imshow(np.clip(matrix,0,3), aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=2)
        ax.set_yticks(range(len(current)), [r['id'] for r in current], fontsize=8)
        ax.set_xticks(range(12), ['L F','L contact F','L COP','L free M','L peak (worst event)','L impulse (worst event)','R F','R contact F','R COP','R free M','R peak (worst event)','R impulse (worst event)'], rotation=25, ha='right',fontsize=8)
        for a in range(len(matrix)):
            for b in range(12):
                ax.text(b, a, 'fail/missing' if not np.isfinite(matrix[a,b]) else f'{matrix[a,b]:.2f}', ha='center', va='center', fontsize=7)
        fig.colorbar(im, ax=ax, label='Error / unchanged threshold; >1 fails')
        ax.set_title(subject+' held out: 12 constrained candidates + 3 raw ablations; no method selection')
        fig.savefig(folder/'grid.png', dpi=140)
        fig.savefig(folder/'grid.svg')
        plt.close(fig)
        window = record['windows'][0]  # deterministic chronological first, no error selection
        source = Path(window['path'])
        with np.load(source/'fixed_inputs.npz') as z:
            fixed = {key:z[key] for key in z.files}
        with np.load(record['reference']) as z:
            k = {key:z[key] for key in z.files}
        meta = json.loads(Path(record['reference']).with_suffix('.json').read_text())
        indices = np.arange(window['first_frame'], window['last_frame']+1)
        with np.load(Path(meta['reference_ik'])/'optical_reference_audit.npz') as z:
            optical = z['observed'][indices]
        gold = WrenchSeries.load(source/'gold.npz')
        ni = np.rint((fixed['times']-gold.times[0])*2000).astype(int)
        visual=np.unique(np.linspace(0,len(indices)-1,min(601,len(indices))).astype(int))
        contacts = load_contacts(source/'contacts.npz', fixed['times'])
        count=len(fixed['times'])
        demand=WrenchSeries(fixed['times'],fixed['required_force'][:,None],np.full((count,1,3),np.nan),np.full((count,1,3),np.nan),
               np.ones((count,1),bool),np.zeros((count,1),bool),[dict(id='reference_demand',body='whole_body',kind='other',support='diagnostic',assignment_evidence='fixed R Newton Euler sum')]).validate()
        common_demand=common_bandwidth(on_analysis_clock(demand,gold.times,rule),rule,record['bw_N'])
        annotation=annotations.get(record['original_id'])
        choices = []
        measured = None
        for r in current:
            pred_path = cv_output/subject/r['id']/record['original_id'].replace(':','__')/'window_000/prediction.npz'
            if not pred_path.exists():
                continue
            prediction = WrenchSeries.load(pred_path)
            try:
                rg, rp = common_pair(gold, prediction, rule, record['bw_N'], gold.times)
            except ValueError:
                continue
            measured = rg
            fig, axes = plt.subplots(5,2,figsize=(11,11),sharex=True,layout='constrained')
            for c in range(2):
                axes[0,c].plot(gold.times,gold.force[:,c,1]/record['bw_N'],color='#168064',alpha=.25,lw=.5,label='Native 2000 Hz')
                axes[0,c].plot(rg.times,rg.force[:,c,1]/record['bw_N'],color='#168064',label='Measured/common')
                axes[0,c].plot(rp.times,rp.force[:,c,1]/record['bw_N'],color='#c57622',label='Predicted/common')
                axes[0,c].set_title('left' if c==0 else 'right')
                axes[0,c].set_ylabel('Vertical force / BW')
                axes[1,c].plot(rg.times,np.linalg.norm(rp.force[:,c]-rg.force[:,c],axis=1)/record['bw_N'])
                axes[1,c].set_ylabel('Force error norm / BW')
                valid = rg.cop_valid[:,c] & rp.cop_valid[:,c]
                err = np.full(len(rg.times),np.nan)
                err[valid] = np.linalg.norm(rp.cop[valid,c]-rg.cop[valid,c],axis=1)*100
                axes[2,c].plot(rg.times,err)
                axes[2,c].set_ylabel('COP error norm (cm)')
                axes[3,c].plot(rg.times,np.linalg.norm(rp.free_moment[:,c]-rg.free_moment[:,c],axis=1)/(record['bw_N']*record['height_m']))
                axes[3,c].set_ylabel('Free-M error / BWh')
                axes[4,c].set_xlabel('Source physical time (s)')
            axes[4,0].plot(rg.times,np.linalg.norm(common_demand.force[:,0]-rg.force.sum(axis=1),axis=1)/record['bw_N'],color='#168064',label='Measured closure')
            axes[4,0].plot(rp.times,np.linalg.norm(common_demand.force[:,0]-rp.force.sum(axis=1),axis=1)/record['bw_N'],color='#c57622',label='Predicted closure')
            axes[4,0].set_ylabel('Net force residual / BW');axes[4,0].legend(fontsize=7)
            from .storage import read_text
            gt,gn,gv,_=read_text((source/'gold_id/net_joint_moments.sto').read_text())
            pt,pn,pv,_=read_text((pred_path.parent/'id/net_joint_moments.sto').read_text())
            for label in [p+'_'+s+'_moment'for s in ['l','r']for p in ['hip_flexion','knee_angle','ankle_angle']]:
                if label in gn and label in pn:axes[4,1].plot(pt,pv[:,pn.index(label)]-gv[:,gn.index(label)],lw=.7,label=label.removesuffix('_moment'))
            axes[4,1].set_ylabel('Paired ID difference (Nm)');axes[4,1].legend(fontsize=6)
            for ax in axes.ravel():
                ax.grid(alpha=.18)
                if annotation:
                    for event in annotation['events']:
                        ax.axvspan(event['time_start_s'],event['time_end_s'],color='#168064',alpha=.06)
            axes[0,0].legend(fontsize=7)
            fig.suptitle(subject+' held out / '+r['id']+' / first source interval; not record acceptance',fontsize=10)
            image=r['id']+'.png'
            fig.savefig(folder/image,dpi=120)
            fig.savefig(folder/(r['id']+'.svg'))
            plt.close(fig)
            choices.append(dict(id=r['id'],force=prediction.force[visual],point=prediction.reference[visual],cop=rp.cop[ni[visual]],cop_valid=rp.cop_valid[ni[visual]],image=image,vector=r['id']+'.svg'))
        if choices:
            from scipy.spatial import ConvexHull
            regions = [[c.vertices[i][ConvexHull(c.vertices[i][:,[0,2]]).vertices] if np.linalg.matrix_rank(c.vertices[i][:,[0,2]]-c.vertices[i,0,[0,2]])==2 else c.vertices[i] for c in contacts] for i in visual]
            data = dict(times=fixed['times'][visual],origins=k['origins'][indices[visual]],body_names=k['body_names'].tolist(),
                        edges=[[int(p),i] for i,p in enumerate(k['body_parents']) if p>=0],head=None,optical=optical[visual],
                        force=gold.force[ni[visual]],point=gold.reference[ni[visual]],cop=measured.cop[ni[visual]],cop_valid=measured.cop_valid[ni[visual]],
                        com=fixed['com'][visual],required=fixed['required_force'][visual],complete=np.zeros(len(visual),bool),missing=['diagnostic']*len(visual),
                        bw=record['bw_N'],height_m=record['height_m'],reference_reconstruction=True,pilot_reference=True,
                        contact_regions=regions,candidates=choices,predicted_force=choices[0]['force'],predicted_point=choices[0]['point'],
                        predicted_cop=choices[0]['cop'],predicted_cop_valid=choices[0]['cop_valid'])
            def compact(value):
                if isinstance(value,np.ndarray):return np.round(value,6) if value.dtype.kind=='f' else value
                if isinstance(value,dict):return {key:compact(v) for key,v in value.items()}
                if isinstance(value,list):return [compact(v) for v in value]
                return value
            template=Path(__file__).with_name('viewer.html').read_text()
            page=template.replace('__DATA__',json.dumps(clean(compact(data)),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
            page=page.replace('__TITLE__',html.escape(record['original_id']+' / subject held out'))
            page=page.replace('__SOURCE__',html.escape(str(cv_output/subject)))
            page=page.replace('__BLOCKERS__','<li>Han 学习对照：留出该受试者，12 个约束配置和 3 个无约束回归消融全部显示；没有据此选参。</li><li>源资格、完整事件、全 Han 嵌套 CV 和视觉签收未完成；原 13 配置保留，外验锁定。</li>')
            page=page.replace('href="synchronization.svg"','id="case-vector" href="grid.svg"')
            page=page.replace('R + 上游测力分配链路：','固定 R + Han 学习外力对照：')
            page=page.replace('灰色区间为源文件标记的测力不完整阶段；仍完整保留，不按残余大小删去。源处理、质量与时钟差异分别审计，低闭合残余不替代每脚准确性。','绿色淡线为 2000 Hz 原生垂直力；双方外力统一使用已登记的 20 Hz 共同算子。连续误差、参考闭合偏差和 ID 差异分别保留，完整事件与原记录资格仍待认证。')
            page=page.replace('橙圈：有效承重 COP。','绿点：测得 COP；橙点与箭头：预测 COP／外力；绿色边框：给定区域。3D 均匀抽样最多 601 帧，6 位小数仅用于显示；下方曲线与评分保留全采样。')
            page=page.replace('固定配套参考运动和惯性模型，检查运动回读、外力导出、物理时间与 ID。当前外力是上游根据传感器数据分配的每脚输出，不能直接当作独立每脚 GT；原始力板分配尚待认证。此页不能证明外力估计准确或阶段通过。','固定光学根、全标记时序 IK 和配套机械模型。每脚测量采用作者允许板号与唯一光学投影一致的独立力板；接触二值标签为给定输入。回归特征没有实测外力幅值；当前只是诊断队列，完整资格与事件待完成。')
            (folder/'index.html').write_text(page)
            save_json(folder/'visual_receipt.json',dict(original_id=record['original_id'],source_interval=window,
                      displayed_frame_indices=visual.tolist(),display_only_decimal_places=6,
                      selection='chronological first source interval, uniform display samples; all candidate curves',
                      numerical_scoring_unchanged=True,user_visual_signoff='pending'))
            save_json(folder/'review_receipt.json',dict(original_id=record['original_id'],scores=current,
                      visual_receipt='visual_receipt.json',formal_record_pass=None,user_visual_signoff='pending'))
            links.append(f'<li><a href="{subject}/index.html">{subject}：全配置矩阵、同步曲线与 3D</a></li>')
    ref_rows=''
    for r in refs:
        quality='unavailable'
        if r.get('reference'):
            meta=json.loads(Path(r['reference']).with_suffix('.json').read_text())
            quality=f"{100*meta['source_body_marker_rms_m']:.1f} / {100*meta['source_head_marker_rms_m']:.1f}"
        ref_rows+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['subject'],r['original_id'],r['status'],round(r['elapsed_s'],1),quality,r.get('error','')])+'</tr>'
    score_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['subject'],r['id'],r['status'],r.get('continuous_metrics_pass'),r.get('error','')])+'</tr>' for r in rows)
    from collections import defaultdict
    grouped=defaultdict(list)
    for row in rows:grouped[row['id']].append(row)
    configuration_rows=''
    for identity,group in sorted(grouped.items()):
        def passes(required):
            return sum(bool([m for m in r.get('metrics',[])if m['name']in required]) and all(m['status']in ('passed','not_applicable')for m in r.get('metrics',[])if m['name']in required) for r in group)
        counts=[passes({'force_full_bw','force_contact_bw'}),passes({'cop_planar_m'}),passes({'free_moment_bwh'}),
                passes({'vertical_peak_bw'}),passes({'impulse_per_bw_duration'}),sum(r.get('all_applicable_diagnostic_metrics_pass',False)for r in group)]
        configuration_rows+='<tr><td>'+html.escape(identity)+'</td>'+''.join('<td>'+str(v)+'/7</td>'for v in counts)+'</tr>'
    attribution=''
    common={json.loads(p.read_text())['subject']:json.loads(p.read_text()) for p in Path(common_audit).glob('*/audit.json')} if common_audit else {}
    geometry={json.loads(p.read_text())['subject']:json.loads(p.read_text()) for p in Path(input_audit).glob('*/audit.json')} if input_audit else {}
    for subject in sorted({r['subject'] for r in records}):
        force=common.get(subject,{}).get('windows',[])
        mismatches=', '.join(f"{w['reference_measured_net_force_mismatch_bw']:.3f}" for w in force) or 'pending'
        lower=', '.join(f"{w['minimum_reference_force_residual_bw_if_all_contact_force_limits_pass']:.3f}" for w in force) or 'pending'
        g=geometry.get(subject,{})
        contacts=[c for w in g.get('windows',[]) for c in w['contacts']]
        outside=str(sum(c['loaded_COP_outside_unexpanded_region_samples'] for c in contacts)) if contacts else 'pending'
        attribution+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [subject,mismatches,lower,outside])+'</tr>'
    body=f'''<!doctype html><meta charset="utf-8"><title>X Han 学习先验对照</title><style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;color:#25334a}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:6px 10px;border:1px solid #ccd4df}}code{{background:#edf1f6}}p{{line-height:1.7}}</style>
<h1>X：Han 学习先验对照</h1><p>目标：固定参考运动、机械模型和给定接触，检验低容量监督先验是否能改善每脚六维外力。原 13 配置、388 条原记录完整账本和验收线均保留；没有外验预测。</p>
<p><b>状态：</b>参考完成 {summary['reference_successes']}/7，数据就绪 {len(records)}/7；留出受试者曲线 {len(rows)}/105，计算成功 {len(successful)}。这不是完整 Han CV，没有方法获选，正式通过组数 0。</p>
<p>特征、标准化、Ridge 系数和先验度量仅从训练受试者建立。每条原记录总权重为 1，保留物理时间积分；重复导出不增权。六维目标在给定固定作用参考点，以骨盆轴表达，归一化为 F/BW、M/(BW×身高)。先验度量为训练标签离散度，不是预测置信区间。</p>
<p>训练标签只做 2000→250 Hz 抗混叠，不提前做 20 Hz 验收滤波。验收算子对预测和原生测量各施加一次。约束保持单向承重、摩擦锥和未扩张标记区域，允许动力学残余。</p>
<p>本轮先做 7 人各一条源哈希预选深蹲的诊断队列；下一扩展队列共 33 条，s007 的静立和步行源记录缺失。源资格和完整事件尚未认证，连续指标通过不能宣称原记录通过；嵌套选参和全 Han 验收仍待完成。</p>
<ul>{''.join(links)}</ul><h2>参考与工具链完整分母</h2><p>参考是固定的独立光学重建，尚无金标精度认证。头部合并躯干、骨盆簇非刚性、原模型膝关节 120° 范围及触界另列；没有按外力误差调整参考或范围。</p><table><tr><th>受试者</th><th>原记录</th><th>状态</th><th>秒</th><th>身体／头部标记 RMS（cm）</th><th>失败</th></tr>{ref_rows}</table>
<h2>实测基线与输入归因</h2><p>同一 20 Hz 算子下，固定参考所需合力与实测合力存在下列偏差。如果两脚力误差都 ≤0.10 BW，三角不等式给出所需保留残余的下界。这只是必要条件；计划允许非零残余，不能据此宣称准确外力不可能，也不能据此删样或调整参考。</p><table><tr><th>受试者</th><th>共同带宽合力偏差（BW）</th><th>两脚力达标时残余下界（BW）</th><th>原生承重 COP 区域外样本数</th></tr>{attribution}</table><p>COP 区域检查使用原生测量在光学时钟的样本；它不是共同带宽误差下界或真实足底轮廓精度认证。约束、参考与阈值均未据该检查改变。</p>
<h2>全部留出配置</h2><table><tr><th>受试者</th><th>配置</th><th>计算状态</th><th>连续指标同时达标</th><th>工具链失败</th></tr>{score_rows}</table>
<h2>按同一配置计算的原记录计数</h2><p>每格均保留 7 条预选原记录，缺失与失败不能缩小分母。下表是诊断队列，不是完整 Han 分组验收；各指标列都要求左右脚及对应全部事件同时满足，最后一列要求全部适用指标同时满足。raw 为无约束消融，不能取得接触可行性资格。</p><table><tr><th>配置</th><th>力</th><th>COP</th><th>自由力矩</th><th>峰值</th><th>冲量</th><th>全部指标</th></tr>{configuration_rows}</table>
<p>全部数值、模型、输入、预测、原生测力和 ID 位于外部数据盘：<code>{html.escape(str(cv_output))}</code>。图形按受试者与配置完整保留，3D 默认按登记顺序，显示时间最早源区间，不按误差挑窗。视觉签收待完成。</p><p>更新：{summary['time']}</p>'''
    (destination/'index.html').write_text(body)
    return summary
