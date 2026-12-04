"""Paired accounting: solver changes and source-mask changes cannot share credit."""
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read
from .optical_articulated import distribution
from .fixed_tree_ik_review import TRACE_FIELDS


def paired_mask_metrics(before,after,old_mask,new_mask):
    if before.shape!=after.shape or old_mask.shape!=before.shape or new_mask.shape!=before.shape:
        raise ValueError('Paired observation shapes differ')
    if np.any(new_mask&~old_mask):raise ValueError('New mask restores an old missing observation')
    if not np.array_equal(np.isfinite(before),old_mask) or not np.array_equal(np.isfinite(after),old_mask):
        raise ValueError('Both audits must retain the complete old denominator')
    return {'old_denominator':int(old_mask.sum()),'common_retained_denominator':int(new_mask.sum()),
        'removed_denominator':int((old_mask&~new_mask).sum()),
        'original_old_points':{'before':distribution(before),'after':distribution(after)},
        'common_retained_points':{'before':distribution(before[new_mask]),'after':distribution(after[new_mask])},
        'newly_unreliable_points_audit_only':{'before':distribution(before[old_mask&~new_mask]),'after':distribution(after[old_mask&~new_mask])}}


def transitions(before,after):
    return {'frames':len(before),'both_converged':int(((before>0)&(after>0)).sum()),
        'both_failed':int(((before<=0)&(after<=0)).sum()),'resolved':int(((before<=0)&(after>0)).sum()),
        'new_failures':int(((before>0)&(after<=0)).sum())}


def load_states(row):
    verify_asset(row['states'])
    with np.load(row['states']['path']) as z:return {k:z[k] for k in z.files}


def trace_case(row,frame):
    verify_asset(row['iteration_trace'])
    with np.load(row['iteration_trace']['path']) as z:
        if z['fields'].tolist()!=list(TRACE_FIELDS):raise ValueError('Trace schema differs')
        trace=z['records'];t=trace[trace[:,1]==frame]
    if not len(t):raise ValueError('Mandatory case trace missing')
    attempted=t[t[:,2]==0];ix={n:i for i,n in enumerate(TRACE_FIELDS)}
    selected=np.unique(np.r_[0,min(9,len(attempted)-1),min(29,len(attempted)-1),len(attempted)-1])
    return {'attempted_iterations':len(attempted),'accepted_steps':int(attempted[:,ix['accepted']].sum()),
        'clipped_steps':int(attempted[:,ix['clipped']].sum()),
        'damping_min':float(attempted[:,ix['damping']].min()),'damping_max':float(attempted[:,ix['damping']].max()),
        'initial_objective':float(attempted[0,ix['objective_before']]),'final_objective':float(t[-1,ix['objective_after']]),
        'final_gradient_inf':float(t[-1,ix['gradient_inf']]),
        'selected_iterations':[dict(zip(TRACE_FIELDS,map(float,v))) for v in attempted[selected]],
        'final_record':dict(zip(TRACE_FIELDS,map(float,t[-1]))),'full_trace':row['iteration_trace']}


def run(solver_index,mask_index,fit_index,output):
    output.mkdir(parents=True,exist_ok=False)
    refs=[asset(p) for p in (solver_index,mask_index,fit_index)];solver,mask,fit=[read(r) for r in refs]
    if solver['model']!=fit['model']:raise ValueError('Actor model differs between steps')
    summaries={a['arm']:read(a['summary']) for a in solver['arms']};new=read(fit['arms'][0]['summary'])
    base=summaries['stop_fix'];baseline={r['motion']:r for r in base['motions']}
    cal=read(read(solver['registration'])['calibration']);names=list(cal['attachments'])
    paired={};all_base_status=[];all_new_status={k:[] for k in summaries};initialization_audit=[]
    case_traces={};all_before=[];all_after=[];old_masks=[];new_masks=[];mask_status=[]
    for motion,b in baseline.items():
        bz=load_states(b);all_base_status.append(bz['solver_status'])
        for arm,summary in summaries.items():
            row=next(r for r in summary['motions'] if r['motion']==motion);z=load_states(row)
            if not np.array_equal(z['time'],bz['time']) or not np.array_equal(z['marker_names'],bz['marker_names']):raise ValueError('Paired source identity differs')
            if not np.array_equal(z['fit_mask'],bz['fit_mask']):raise ValueError('Step one changed its mask')
            all_new_status[arm].append(z['solver_status'])
            if arm=='causal_init':
                ix=np.arange(len(z['time']));source=z['initial_analytic_source'];valid=source>=0
                if np.any(source>ix[:,None]):raise ValueError('Causal analytic initializer used future data')
                age=z['time'][:,None]-z['time'][np.maximum(source,0)]
                history=z['initial_history_source'];good=history>=0;ha=z['time'][good]-z['time'][history[good]]
                if np.any(history[good]>=ix[good]) or np.any(ha>.1) or np.any(age[valid]>.1):raise ValueError('Causal history age violated')
                if np.any(z['solver_status'][history[good]]<=0):raise ValueError('History used a failed state')
                initialization_audit.append({'motion':motion,'history_frames':int(good.sum()),'fallback_frames':int((~good).sum()),
                    'history_max_age_s':float(ha.max()) if len(ha) else None,'analytic_max_age_s':float(age[valid].max()) if valid.any() else None,'future_frame_uses':0})
            for case in row['cases']:
                key=f'{motion}/{case["frame_zero_based"]}'
                case_traces.setdefault(key,{})[arm]={'case':case,'trace':trace_case(row,case['frame_zero_based'])}
        row=next(r for r in new['motions'] if r['motion']==motion);z=load_states(row)
        if not np.array_equal(z['time'],bz['time']) or not np.array_equal(z['old_mask'],bz['old_mask']):raise ValueError('Step two original denominator changed')
        if not np.array_equal(z['initial_analytic_source'],bz['initial_analytic_source']):raise ValueError('Mask experiment changed initialization')
        if np.any(z['initial_history_source']!=-1):raise ValueError('Source-only comparison introduced history initialization')
        before=bz['old_mask_marker_residual_m'];after=z['old_mask_marker_residual_m']
        paired[motion]=paired_mask_metrics(before,after,bz['old_mask'],z['fit_mask'])
        all_before.append(before);all_after.append(after);old_masks.append(bz['old_mask']);new_masks.append(z['fit_mask']);mask_status.append(z['solver_status'])
        for case in row['cases']:
            key=f'{motion}/{case["frame_zero_based"]}';case_traces.setdefault(key,{})['source_mask']={'case':case,'trace':trace_case(row,case['frame_zero_based'])}
    bstatus=np.concatenate(all_base_status);before=np.concatenate(all_before);after=np.concatenate(all_after)
    om=np.concatenate(old_masks);nm=np.concatenate(new_masks);metrics=paired_mask_metrics(before,after,om,nm)
    regions={}
    for body in cal['geometry']['names']:
        js=[i for i,n in enumerate(names) if cal['attachments'][n]['body']==body]
        regions[body]=paired_mask_metrics(before[:,js],after[:,js],om[:,js],nm[:,js])
    summary={'schema':'andy-pig-decoupled-engineering-comparison-v1','inputs':refs,'model':solver['model'],
        'solver_controls':{arm:{'frames':s['frames'],'observations':s['fit_observations'],'failed_frames':s['failed_frames'],
            'wall_elapsed_s':s['wall_elapsed_s'],'summed_solver_s':s['summed_solver_s'],'errors':s['fit_errors'],
            'converged_errors':s['converged_fit_errors'],'regions':s['regions'],
            'status_transitions_vs_stop_fix':transitions(bstatus,np.concatenate(all_new_status[arm]))} for arm,s in summaries.items()},
        'source_mask_comparison':metrics,'source_mask_regions':regions,'source_mask_motions':paired,
        'source_mask_solver':{'failed_frames':new['failed_frames'],'wall_elapsed_s':new['wall_elapsed_s'],
            'converged_fit_errors':new['converged_fit_errors'],'status_transitions_vs_stop_fix':transitions(bstatus,np.concatenate(mask_status))},
        'source_mask_coverage':read(mask['summary']),'causal_initialization_audit':initialization_audit,
        'no_combined_causal_plus_new_mask_experiment':True,'A_qualified':False,'new_engineering_threshold':None}
    write_new(output/'comparison.json',summary);write_new(output/'case_traces.json',case_traces)
    for ref in refs:verify_asset(ref)
    write_new(output/'index.json',{'comparison':asset(output/'comparison.json'),'cases':asset(output/'case_traces.json'),
        'implementation':asset(__file__),'inputs':refs})
