"""Read-only full-denominator summaries and preregistered layout strata.

Strata affect reporting only. They never change a solver input, model, mask,
actor roster, motion label, or acceptance state.
"""
import json
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read
from .optical_full_roster import distribution
from .fixed_skeleton_features import DENIALS


def tagged_regions(actor,motion,rules,bodies):
    matched=[r for r in rules if r['actor']==actor and r['motion'] in ('*',motion)]
    return set(bodies) if any(r['body']=='*' for r in matched) else {r['body'] for r in matched}


def summarize(records,cfg):
    names=list(cfg['markers']);bodies=cfg['names'];owners=np.array([bodies.index(cfg['markers'][n]['body']) for n in names])
    errors=[];old_errors=[];statuses=[];included=[];roles=[];counts={};tagged=[]
    for ref in records:
        r=read(ref);verify_asset(r['states'])
        with np.load(r['states']['path']) as z:
            if z['marker_names'].tolist()!=names:raise ValueError('Marker order differs')
            e=z['marker_residual_m'];old=z['old_mask_marker_residual_m'];s=z['solver_status']
        if len(s)!=r['frames']:raise ValueError('Frame denominator changed')
        if np.isfinite(e).sum()!=r['counts']['new_42_retained']:raise ValueError('Point denominator changed')
        tag=tagged_regions(r['actor_id'],r['motion'],cfg['known_layout_anomalies'],bodies)
        mask=np.ones(e.shape,bool)
        for body in tag:mask[:,owners==bodies.index(body)]=False
        errors.append(e);old_errors.append(old);statuses.append(s);included.append(mask)
        roles.append(np.full(len(s),r['role']!='calibration',bool))
        if tag:tagged.append({'actor':r['actor_id'],'motion':r['motion'],'role':r['role'],'bodies':sorted(tag),'frames':len(s),
            'tagged_reliable_points':int(np.isfinite(e[~mask]).sum())})
        for k,v in r['counts'].items():counts[k]=counts.get(k,0)+v
    E=np.concatenate(errors);O=np.concatenate(old_errors);S=np.concatenate(statuses);M=np.concatenate(included);V=np.concatenate(roles)
    result={'motions':len(records),'frames':len(S),'counts':counts,'converged_frames':int((S>0).sum()),
        'converged_fraction':float(np.mean(S>0)),'numerical_budget_failure_frames':int((S==0).sum()),
        'no_observation_frames':int((S<0).sum()),'fit_errors_m':distribution(E),'old_mask_audit_errors_m':distribution(O),
        'calibration_only':{'frames':int((~V).sum()),'fit_errors_m':distribution(E[~V]),'converged_fraction':float(np.mean(S[~V]>0)) if (~V).any() else None},
        'noncalibration_only':{'frames':int(V.sum()),'fit_errors_m':distribution(E[V]),'converged_fraction':float(np.mean(S[V]>0)) if V.any() else None},
        'object_complement':{'fit_errors_m':distribution(E[M]),'report_only':True,'excluded_from_this_statistic_points':int(np.isfinite(E[~M]).sum()),
            'interpretation':'Only preregistered actor/body/motion layout flags omitted from this separate statistic; no admission or fitting changes.'},
        'regions':{},'layout_tags':tagged,'engineering_threshold':None,'A_qualified':False,**DENIALS}
    for j,b in enumerate(bodies):
        e=E[:,owners==j];keep=M[:,owners==j];observed=np.isfinite(e).any(1)
        result['regions'][b]={'fit_errors_m':distribution(e),'old_mask_audit_errors_m':distribution(O[:,owners==j]),
            'noncalibration_errors_m':distribution(e[V]),'known_layout_complement_errors_m':distribution(e[keep]),
            'raw_point_denominator':int(e.size),'retained_original_points':int(np.isfinite(e).sum()),
            'frames_with_any_original_point':int(observed.sum()),
            'whole_tree_converged_observed_frames':int((observed&(S>0)).sum()),
            'whole_tree_convergence_fraction_on_observed_frames':float(np.mean(S[observed]>0)) if observed.any() else None,
            'independent_segment_solver_convergence':'not_applicable; all regions use the same global articulated solver'}
    return result


def table_row(label,s,frames=None,conv=None):
    vals=[s[k]*1000 if s[k] is not None else None for k in ('rms','p50','p90','p95','p99','max')]
    cells=[label,str(s['n'])]+['—' if v is None else f'{v:.3f}' for v in vals]
    if frames is not None:cells += [str(frames),f'{conv*100:.5f}%']
    return '| '+' | '.join(cells)+' |'


def run(index_path,output):
    output.mkdir(parents=True,exist_ok=False);index=read(asset(index_path));reg=read(index['registration']);cfg=reg['config']
    if index.get('identity_preservation_passed') is not True or len(index['actors'])!=13:raise ValueError('Unfinished full roster')
    actors=[];all_refs=[];plain_refs=[];flagged={r['actor'] for r in cfg['known_layout_anomalies']}
    for row in index['actors']:
        actor=read(row['result']);prep=read(actor['prepared']);cal=read(prep['calibration']);refs=[r['result'] for r in actor['records']]
        if len(refs)!=15:raise ValueError('Motion roster changed')
        result=summarize(refs,cfg);result.update(actor_id=row['actor_id'],prepared=actor['prepared'],model=cal['model'],
            calibration_mode=prep['calibration_mode'],geometry_stable=cal['geometry_stable'],calibration_iterations=len(cal['calibration_history']),
            calibration_seed_coverage=cal['original_reliable_seed_counts'],public_feature_probes=prep['feature_probes'])
        ref=write_new(output/(row['actor_id'].replace('/','_')+'.json'),result)
        actors.append({'actor_id':row['actor_id'],'summary':ref,'frames':result['frames'],'converged_fraction':result['converged_fraction'],
            'fit_errors_m':result['fit_errors_m'],'geometry_stable':result['geometry_stable']})
        all_refs+=refs
        if row['actor_id'] not in flagged:plain_refs+=refs
    complete=summarize(all_refs,cfg);plain=summarize(plain_refs,cfg)
    if complete['frames']!=2621445 or complete['motions']!=195:raise ValueError('Complete denominator lost')
    full_ref=write_new(output/'full_roster.json',complete);plain_ref=write_new(output/'eight_actors_without_registered_large_layout_flags.json',plain)
    write_new(output/'index.json',{'source_run':asset(index_path),'actors':actors,'full_roster':full_ref,
        'registered_object_complement':'full_roster.json:object_complement and regions.*.known_layout_complement_errors_m',
        'eight_whole_actors_without_registered_flags':plain_ref,'flagged_actor_ids':sorted(flagged),
        'five_rules':cfg['known_layout_anomalies'],'A_qualified':False,**DENIALS})
    header='| 对象 | 可靠点数 | RMS mm | P50 mm | P90 mm | P95 mm | P99 mm | Max mm | 总帧数 | 全身数值收敛率 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    lines=['# Andy 全员固定模型重构分布','',
        '原始 13 人／195 条／2,621,445 帧全保留；42 个运动学点，RBAK 为辅助字段。失败帧在总分母中，修复值未用于标定或评分。统计包含原两条标定动作，非标定动作另列，不能把标定拟合当作独立泛化证据。','',header]
    lines.append(table_row('完整全员',complete['fit_errors_m'],complete['frames'],complete['converged_fraction']))
    for a in actors:lines.append(table_row(a['actor_id'],a['fit_errors_m'],a['frames'],a['converged_fraction']))
    lines += ['', '## 已登记布局异常分层','',
        '以下仅改变报告统计，不改变输入、模型、掩码或准入。对象补集精确按预登记的演员×动作×部位筛选；另列完全没有这五类已知标记的八位演员，以免将“演员无标记”与“部位无标记”混为一谈。未标记不等于证明没有其他源问题。','',
        '| 统计对象 | 可靠点数 | RMS mm | P50 mm | P90 mm | P95 mm | P99 mm | Max mm |','|---|---:|---:|---:|---:|---:|---:|---:|',
        table_row('精确对象补集',complete['object_complement']['fit_errors_m']),table_row('无已登记大布局异常的八人',plain['fit_errors_m']),
        table_row('全员非标定动作',complete['noncalibration_only']['fit_errors_m']),
        table_row('全员旧质量掩码审计分母',complete['old_mask_audit_errors_m']), '',
        '五处标记：909 全对象（双日期）；2274 Head 全动作；5319 Pelvis S2T2；8524 LFoot S6T3；3327 LForearm 全动作（标定布局差）。这些范围在本次运行前冻结。','',
        '## 逐演员、逐部位','',
        '部位收敛列表示该部位有原始观测的帧中，全身同一次 IK 的数值收敛率；不存在独立逐段求解器。点误差和覆盖不能被数值收敛率替代。','']
    for a in actors:
        d=read(a['summary']);lines += ['### '+a['actor_id'],'',header]
        for body,s in d['regions'].items():
            lines.append(table_row(body,s['fit_errors_m'],s['frames_with_any_original_point'],s['whole_tree_convergence_fraction_on_observed_frames'] or 0.))
        lines += ['','非标定、旧掩码及精确布局对象补集的逐部位分布、标定稳定性和全部计数见同名 JSON。','']
    (output/'table.md').write_text('\n'.join(lines)+'\n')
    write_new(output/'report_receipt.json',{'table':asset(output/'table.md'),'index':asset(output/'index.json'),'A_qualified':False,**DENIALS})
