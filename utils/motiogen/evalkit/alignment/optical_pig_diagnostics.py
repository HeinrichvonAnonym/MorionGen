"""Read-only attribution of a frozen optical PiG run. Never calls an optimizer.

Raw-frame distances, frozen-anchor closure, layout statistics, saved-state
comparisons and terminal gradients are diagnostics, not acceptance decisions.
All output goes to a new directory. Source masks and frozen results are verified
before and after; no model, site, pose trajectory or threshold is recalibrated.
"""
from pathlib import Path
import json
import re
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read, progress
from .optical_sources import load_reliable_original
from .optical_quality import centre_innovation
from .pig_tracking import tracking_frames, initial_states
from .articulated import FixedSkeleton
from .fixed_tree_ik import FixedTreeIK


def stats(a):
    v=np.asarray(a).ravel();v=v[np.isfinite(v)]
    if not len(v):return {'n':0,'min':None,'p05':None,'p50':None,'p95':None,'p99':None,'max':None,'rms':None}
    return {'n':len(v),**dict(zip(('min','p05','p50','p95','p99','max'),map(float,np.quantile(v,[0,.05,.5,.95,.99,1])))),
            'rms':float(np.sqrt(np.mean(v*v)))}


def rms(a,axis=-1):
    good=np.isfinite(a);n=good.sum(axis)
    return np.sqrt(np.divide(np.where(good,a*a,0).sum(axis),n,out=np.full(n.shape,np.nan),where=n>0))


def correlation(a,b):
    good=np.isfinite(a)&np.isfinite(b);a=np.asarray(a)[good];b=np.asarray(b)[good]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return {'n':len(a),'spearman':None}
    return {'n':len(a),'spearman':float(np.corrcoef(rankdata(a),rankdata(b))[0,1])}


def pairs_for(fields):
    return [(a,b) for i,a in enumerate(fields) for b in fields[i+1:]]


def pair_distances(points,names,pairs):
    return np.stack([np.linalg.norm(points[:,names.index(a)]-points[:,names.index(b)],axis=-1) for a,b in pairs],1)


def source_initial_indices(frames,anchors,times):
    """Recover exact index choices of frozen initial_states, without solving."""
    n,joints=len(frames),frames.shape[1]
    source=np.full((n,joints),-1,int);missing=~np.isfinite(frames).all((2,3))
    for j in range(joints):
        good=np.flatnonzero(~missing[:,j])
        if not len(good):continue
        k=np.searchsorted(good,np.arange(n));before=good[np.maximum(k-1,0)];after=good[np.minimum(k,len(good)-1)]
        source[:,j]=np.where(np.arange(n)-before<=after-np.arange(n),before,after)
    age=np.where(source>=0,times[np.maximum(source,0)]-times[:,None],np.nan)
    good=np.flatnonzero(np.isfinite(anchors[:,0]).all(1));k=np.minimum(np.searchsorted(good,np.arange(n)),len(good)-1)
    root_source=good[k]
    return source,age,root_source


def raw_pose_features(R,S,cal):
    up=R[:,1,:,1]
    tilt=np.degrees(np.arccos(np.clip(up[:,1],-1,1)))
    relative=np.swapaxes(R[:,0],-1,-2)@R[:,1]
    headrel=np.swapaxes(R[:,1],-1,-2)@R[:,2]
    pitch=lambda F:np.degrees(np.arctan2(-F[:,1,0],np.hypot(F[:,0,0],F[:,2,0])))
    yaw=lambda F:np.degrees(np.arctan2(F[:,2,0],F[:,0,0]))
    f={'thorax_tilt':tilt,'thorax_relative_pitch':pitch(relative),
       'thorax_twist':yaw(relative),'head_relative_pitch':pitch(headrel),'head_relative_yaw':yaw(headrel)}
    for parent,child,label in [(0,1,'pelvis_thorax'),(1,2,'thorax_head')]:
        anchors=cal['functional_anchor_initialization'][('Thorax','Head')[child-1]]
        a=np.asarray(anchors['parent_source_local_anchor_m']);b=np.asarray(anchors['child_source_local_anchor_m'])
        delta=S[:,child]-S[:,parent]
        parent_anchor=S[:,parent]+np.einsum('tij,j->ti',R[:,parent],a)
        child_anchor=S[:,child]+np.einsum('tij,j->ti',R[:,child],b)
        f[label+'_origin_distance']=np.linalg.norm(delta,axis=-1)
        f[label+'_relative_vector']=np.einsum('tji,tj->ti',R[:,parent],delta)
        f[label+'_anchor_gap']=np.linalg.norm(child_anchor-parent_anchor,axis=-1)
        f[label+'_anchor_gap_vector']=np.einsum('tji,tj->ti',R[:,parent],child_anchor-parent_anchor)
    f['complete_axial_frames']=np.isfinite(R[:,:3]).all((1,2,3))&np.isfinite(S[:,:3]).all((1,2))
    return f


def pose_groups(f):
    t,h,w=f['thorax_tilt'],f['head_relative_pitch'],np.abs(f['thorax_twist'])
    return {'upright_neutral':(t<=15)&(np.abs(h)<=15)&(w<=15),
        'thorax_tilt_0_15':t<=15,'thorax_tilt_15_30':(t>15)&(t<=30),
        'thorax_tilt_30_60':(t>30)&(t<60),'deep_bend_60_plus':t>=60,
        'head_down_30_plus':h>=30,'head_neutral_abs_15':np.abs(h)<=15,
        'large_relative_twist_45_plus':w>=45}


def summarize_pose(f,groups=None):
    result={}
    for name,mask in (groups or pose_groups(f)).items():
        valid=mask&f['complete_axial_frames']
        result[name]={'frames':int(valid.sum()),'eligible_complete_axial_frames':int(f['complete_axial_frames'].sum()),
            **{key:stats(f[key][valid]) for key in ('Head_errors','Thorax_errors','Pelvis_errors',
                'pelvis_thorax_origin_distance','thorax_head_origin_distance','pelvis_thorax_anchor_gap','thorax_head_anchor_gap',
                'Head_layout_rms','Thorax_layout_rms','Head_within_motion_layout_rms','Thorax_within_motion_layout_rms')}}
    return result


def scan_motion(row,cal,cfg,layout_reference,pair_spec,output):
    r=read(row['result']);record,p,t,columns,raw,reasons=load_reliable_original({'result':r['raw_source']})
    names=list(cfg['markers']);order=[columns.index(n) for n in names];p=p[:,order]@np.asarray(cfg['source_to_OSIM_world']).T
    verify_asset(r['states'])
    with np.load(r['states']['path']) as z:z={k:z[k] for k in z.files}
    if z['marker_names'].tolist()!=names or not np.array_equal(z['time'],t):raise ValueError('Frozen source clock or marker order differs')
    if not np.array_equal(np.isfinite(z['marker_residual_m']),np.isfinite(p).all(-1)):raise ValueError('Reliable denominators differ')
    e=np.linalg.norm(z['native_FK_positions_m']-p,axis=-1)
    np.testing.assert_allclose(e,z['marker_residual_m'],atol=1e-12,equal_nan=True)
    R,O,S=tracking_frames(p,names,cal['anthropometry'],cal['inter_ASIS_calibrated_m'],cfg)
    f=raw_pose_features(R,S,cal);n=len(t);source,age,root_source=source_initial_indices(R,O,t)
    missing=~np.isfinite(R).all((2,3))
    if not np.array_equal(missing,z['initial_missing_frame_mask']):raise ValueError('Initial raw-frame mask differs from frozen record')
    f.update(time=t,relative_time=t-t[0],status=z['solver_status'],iterations=z['solver_iterations'],
        visible_markers=np.isfinite(p).all(-1).sum(1),raw_finite_markers=np.isfinite(raw).all(-1).sum(1),
        initial_missing_bodies=missing.sum(1),initial_max_borrow_age_s=np.nanmax(np.abs(age),axis=1),
        initial_future_borrow_bodies=(age>0).sum(1),initial_root_borrow_age_s=t[root_source]-t,
        all_frame_rms=rms(e),all_frame_max=np.nanmax(e,axis=1),worst_marker=np.nanargmax(e,axis=1))
    current_cost=np.nansum(e*e,axis=1)/2
    previous=np.full_like(z['native_FK_positions_m'],np.nan);previous[1:]=z['native_FK_positions_m'][:-1]
    previous_cost=np.nansum((previous-p)**2,axis=(1,2))/2;previous_cost[0]=np.nan
    latest=np.maximum.accumulate(np.where(z['solver_status']>0,np.arange(n),-1));last=np.r_[-1,latest[:-1]]
    saved=z['native_FK_positions_m'][np.maximum(last,0)]
    last_cost=np.nansum((saved-p)**2,axis=(1,2))/2;last_cost[last<0]=np.nan
    f.update(current_cost=current_cost,previous_saved_pose_cost=previous_cost,last_converged_saved_pose_cost=last_cost,
        previous_cost_ratio=previous_cost/np.maximum(current_cost,1e-30),
        last_converged_cost_ratio=last_cost/np.maximum(current_cost,1e-30),
        last_converged_age_s=np.where(last>=0,t-t[np.maximum(last,0)],np.nan))
    layout={}
    for body,pairs in pair_spec.items():
        ds=pair_distances(p,names,pairs);med=np.nanmedian(ds,axis=0);js=[names.index(n) for n,v in cfg['markers'].items() if v['body']==body]
        f[body+'_errors']=e[:,js];f[body+'_frame_rms']=rms(e[:,js])
        f[body+'_layout_rms']=rms(ds-layout_reference[body]);f[body+'_within_motion_layout_rms']=rms(ds-med)
        layout[body]={'pairs':['/'.join(pair) for pair in pairs],'raw_pair_medians_m':med.tolist(),
            'calibration_pair_medians_m':layout_reference[body].tolist(),
            'motion_median_shift_rms_m':float(rms(med-layout_reference[body])),
            'maximum_motion_median_shift_m':float(np.max(np.abs(med-layout_reference[body]))),
            'within_motion_pair_deviation_m':stats(ds-med),
            'within_motion_absolute_pair_deviation_m':stats(np.abs(ds-med))}
    # These are frozen detector statistics, used for forensic descriptions only.
    detector=read(record['detector']);innovation=centre_innovation(raw,t)
    threshold=np.array([np.inf if x is None else x for x in detector['innovation_threshold_m']])
    reliable= reasons[:,order]==0
    f['retained_innovation_over_frozen_threshold_count']=np.sum((innovation[:,order]>threshold[order])&reliable,axis=1)
    f['retained_innovation_ratio_max']=np.nanmax(np.where(reliable,innovation[:,order]/threshold[order],np.nan),axis=1)
    fail=np.flatnonzero(z['solver_status']==0);chosen=set()
    for ids in (np.arange(n),np.flatnonzero(z['solver_status']>0),fail):
        if not len(ids):continue
        chosen.add(int(ids[np.argmax(f['all_frame_max'][ids])]))
    if len(fail):
        chosen.add(int(fail[np.argsort(f['all_frame_rms'][fail])[len(fail)//2]]))
        complete=fail[f['visible_markers'][fail]==42]
        if len(complete):chosen.add(int(complete[np.argmax(f['all_frame_max'][complete])]))
    # Include three separate extreme episodes per motion, never remove frames.
    for i in np.argsort(f['all_frame_max'])[::-1]:
        if all(abs(t[i]-t[j])>=.1 for j in chosen):chosen.add(int(i))
        if len(chosen)>=7:break
    terminal=np.array(sorted(set(fail.tolist())|chosen))
    skeleton=FixedSkeleton.from_dict(cal['geometry']);owners=[skeleton.names.index(cfg['markers'][n]['body']) for n in names]
    sites=np.array([cal['local_sites_m'][n] for n in names]);ik=FixedTreeIK(skeleton,owners,sites)
    gradient=np.full(n,np.nan);rank=np.full(n,-1,int);condition=np.full(n,np.nan)
    for start in range(0,len(terminal),128):
        ids=terminal[start:start+128];q=z['rotations_rad'][ids]
        local=np.stack([Rotation.from_euler(order,q[:,j]).as_matrix() for j,order in enumerate(skeleton.orders)],1)
        pred,J=ik.evaluate(local,z['root_translation_m'][ids],True)
        np.testing.assert_allclose(pred,z['native_FK_positions_m'][ids],atol=1e-10)
        mask=np.isfinite(p[ids]).all(-1);res=np.where(mask[...,None],pred-p[ids],0.);J*=mask[...,None,None]
        gradient[ids]=np.max(np.abs(np.einsum('tmid,tmi->td',J,res)),axis=1)
        sv=np.linalg.svd(J.reshape(len(ids),-1,54),compute_uv=False)
        tol=np.finfo(float).eps*max(J.shape[1]*3,54)*sv[:,0,None];ranks=(sv>tol).sum(1)
        rank[ids]=ranks;condition[ids]=sv[:,0]/sv[np.arange(len(ids)),np.maximum(ranks-1,0)]
    f['terminal_gradient_inf']=gradient;f['terminal_jacobian_rank']=rank;f['terminal_identifiable_condition']=condition
    cases=[]
    for i in sorted(chosen):
        marker=names[f['worst_marker'][i]];j=columns.index(marker);owner=cfg['markers'][marker]['body']
        peers=detector['peer_markers'][marker];peer_rows=[]
        fraction=(t[i]-t[i-1])/(t[i+1]-t[i-1]) if 0<i<n-1 else np.nan
        for peer in peers:
            k=columns.index(peer);d=np.linalg.norm(raw[:,j]-raw[:,k],axis=-1)
            pair_innovation=abs(d[i]-((1-fraction)*d[i-1]+fraction*d[i+1])) if 0<i<n-1 else np.nan
            peer_rows.append({'marker':peer,'raw_pair_distance_m':float(d[i]),'frozen_site_pair_distance_m':float(np.linalg.norm(sites[names.index(marker)]-sites[names.index(peer)])),
                'quality_reason':int(reasons[i,k]),'pair_innovation_m':float(pair_innovation),
                'pair_innovation_threshold_m':float(threshold[j]+threshold[k]),
                'peer_temporal_innovation_m':float(innovation[i,k]),'peer_temporal_threshold_m':float(threshold[k])})
        ids=np.arange(max(0,i-6),min(n,i+7))
        context=output/'contexts'/f'{row["short_name"]}_frame_{i:05d}.npz';context.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(context,frame_indices=ids,time=t[ids],raw_names=columns,raw_points_m=raw[ids],quality_reasons=reasons[ids],
            modeled_names=names,frozen_predicted_points_m=z['native_FK_positions_m'][ids],residual_m=e[ids],solver_status=z['solver_status'][ids],
            initial_source_indices=source[ids],initial_borrow_age_s=age[ids])
        cases.append({'motion':row['short_name'],'member':r['member'],'frame_zero_based':i,'time_s_from_start':float(t[i]-t[0]),
            'worst_marker':marker,'owner':owner,'maximum_residual_m':float(f['all_frame_max'][i]),'frame_rms_m':float(f['all_frame_rms'][i]),
            'status':int(f['status'][i]),'iterations':int(f['iterations'][i]),'visible_42':int(f['visible_markers'][i]),
            'raw_finite_43':int(f['raw_finite_markers'][i]),'bad_or_missing_markers':{name:int(v) for name,v in zip(columns,reasons[i]) if v},
            'terminal_gradient_inf':float(gradient[i]),'terminal_jacobian_rank':int(rank[i]),'terminal_identifiable_condition':float(condition[i]),
            'current_cost':float(current_cost[i]),'previous_saved_pose_cost':float(previous_cost[i]),
            'last_converged_saved_pose_cost':float(last_cost[i]),'last_converged_frame':int(last[i]),
            'last_converged_age_s':float(f['last_converged_age_s'][i]),'actual_previous_frame_warm_start_used':False,
            'initial_sources':{b:{'frame':int(source[i,k]),'age_s':float(age[i,k]),'borrowed':bool(missing[i,k])} for k,b in enumerate(skeleton.names)},
            'source_marker_quality_reason':int(reasons[i,j]),'source_marker_innovation_m':float(innovation[i,j]),
            'source_marker_innovation_threshold_m':float(threshold[j]),'detector_peers':peer_rows,
            'pose':{k:float(f[k][i]) for k in ('thorax_tilt','head_relative_pitch','thorax_twist')},
            'context':asset(context),'source':r['raw_source'],'states':r['states']})
    correlations={}
    common=f['complete_axial_frames']
    for body,gap in [('Head','thorax_head_anchor_gap'),('Thorax','pelvis_thorax_anchor_gap')]:
        correlations[body]={key:correlation(f[body+'_frame_rms'][common],f[key][common]) for key in
            (gap,'thorax_tilt','head_relative_pitch',body+'_layout_rms',body+'_within_motion_layout_rms')}
    summary={'motion':row['short_name'],'member':r['member'],'role':r['role'],'frames':n,'frame_interval_s':stats(np.diff(t)),
        'complete_axial_frames':int(common.sum()),'layout':layout,'pose_groups':summarize_pose(f),
        'raw_relative_motion':{k:stats(f[k]) for k in ('pelvis_thorax_origin_distance','thorax_head_origin_distance','pelvis_thorax_anchor_gap','thorax_head_anchor_gap')},
        'source_axes_correlations':correlations,'overall':{b:stats(f[b+'_errors']) for b in pair_spec},
        'visibility':{str(k):{'frames':int(np.sum(f['visible_markers']==k)),'budget_failures':int(np.sum((f['visible_markers']==k)&(f['status']==0)))} for k in np.unique(f['visible_markers'])},
        'status_counts':{str(k):int(np.sum(f['status']==k)) for k in np.unique(f['status'])},
        'failure_count':len(fail),'failure_statistics':cohort(f,f['status']==0),'converged_statistics':cohort(f,f['status']>0)}
    np.savez_compressed(output/(row['short_name']+'_features.npz'),**f)
    return summary,f,cases


def cohort(f,mask):
    out={'frames':int(mask.sum())}
    for key in ('visible_markers','initial_missing_bodies','initial_max_borrow_age_s','initial_future_borrow_bodies',
                'all_frame_rms','all_frame_max','previous_cost_ratio','last_converged_cost_ratio','last_converged_age_s',
                'terminal_gradient_inf','terminal_jacobian_rank','terminal_identifiable_condition',
                'retained_innovation_over_frozen_threshold_count','retained_innovation_ratio_max'):
        a=f[key][mask];out[key]=stats(a[a>=0] if key=='terminal_jacobian_rank' else a)
    for name,key in [('previous','previous_cost_ratio'),('last_converged','last_converged_cost_ratio')]:
        a=f[key][mask];out[name+'_saved_pose_has_lower_cost']=int(np.sum(a<1-1e-9));out[name+'_saved_pose_cost_less_than_half']=int(np.sum(a<.5))
    out['no_analytic_initial_frame_missing']=int(np.sum(mask&(f['initial_missing_bodies']==0)))
    out['all_42_visible']=int(np.sum(mask&(f['visible_markers']==42)))
    return out


def pose_standardization(features,motion_rows):
    eligible=[];cell_data=[]
    for f in features:
        mask=f['complete_axial_frames']
        tilt=np.searchsorted([15,30,60],np.nan_to_num(f['thorax_tilt'],nan=999),side='left')
        head=np.searchsorted([0,15,30,60],np.nan_to_num(f['head_relative_pitch'],nan=999),side='left')
        twist=np.searchsorted([15,45],np.nan_to_num(np.abs(f['thorax_twist']),nan=999),side='left')
        key=tilt*15+head*3+twist;key[~mask]=-1
        ids={int(k):np.flatnonzero(key==k) for k in np.unique(key[mask])}
        eligible.append({k for k,v in ids.items() if len(v)>=50});cell_data.append(ids)
    shared=set.intersection(*eligible);scores=[]
    for f,row,ids in zip(features,motion_rows,cell_data):
        out={'motion':row['motion'],'matched_frames':sum(len(ids[k]) for k in shared),'common_pose_cells':len(shared)}
        for body in ('Head','Thorax'):
            # Same equal cell weights in every motion; no fitted model or labels.
            out[body+'_pose_standardized_rms_m']=float(np.sqrt(np.mean([np.mean(f[body+'_errors'][ids[k]]**2) for k in sorted(shared)]))) if shared else None
        scores.append(out)
    return {'cell_definition':'thorax tilt [15,30,60], relative head pitch [0,15,30,60], absolute thorax/pelvis twist [15,45] deg',
        'minimum_original_frames_in_every_motion_cell':50,'common_cells':sorted(shared),'weighting':'Equal shared pose cells for each motion',
        'not_an_acceptance_threshold':True,'scores':scores}


def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value


def run(run_dir,output,root):
    started=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    index=read(asset(run_dir/'index.json'));registration=read(index['registration']);cfg=registration['config']
    actor=read(index['actors'][0]['result']);cal=read(actor['calibration'])
    if actor['natural_actor_id']!='andy/2274' or cfg['model_family']!='andy_PiG_tracking_17':raise ValueError('Wrong frozen actor/family')
    frozen=[asset(p) for p in sorted(run_dir.rglob('*')) if p.is_file()]
    frozen+=registration['identities']
    for ref in frozen:verify_asset(ref)
    analysis_registration={'schema':'andy-PiG-readonly-diagnosis-v1','frozen_assets':frozen,
        'analysis_implementation':asset(__file__),'entry_point':asset(root/'python/scripts/osim_optical_pig_diagnostics.py'),
        'commit_at_start':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'operations':['read original points and masks','read frozen states','derive raw frame geometry','evaluate saved-state objectives and terminal Jacobians'],
        'optimizer_called':False,'model_or_mask_modified':False,'new_engineering_threshold':False,
        'pose_categories':'Descriptive surface-frame bins, not clinical angles or acceptance gates; upright tilt<=15, deep bend>=60, head pitch>=30, absolute relative trunk twist>=45 degrees',
        'origin_distance_warning':'Distances between surface-frame origins can vary under a perfectly fixed ball joint. Evaluate frozen-anchor closure separately; do not infer moving joint centres from origin distance alone.',
        'comparison':'Same-frame current raw observations for all saved-pose objective comparisons; no optimization or trajectory replacement',
        'exposure':'Existing development-exposed 2274 v3 only; no independent acceptance claim'}
    write_new(output/'registration.json',analysis_registration)
    pairs={b:pairs_for([n for n,v in cfg['markers'].items() if v['body']==b]) for b in ('Head','Thorax','Pelvis')}
    reference={b:[] for b in pairs};calibration_layout=[]
    for row in actor['records']:
        if row['role']!='calibration':continue
        r=read(row['result']);_,p,_,names,_,_=load_reliable_original({'result':r['raw_source']})
        summary={'member':r['member']}
        for b,ps in pairs.items():
            med=np.nanmedian(pair_distances(p,names,ps),axis=0);reference[b].append(med);summary[b]=med.tolist()
        calibration_layout.append(summary)
    reference={b:np.mean(v,axis=0) for b,v in reference.items()}
    rows=[];features=[];cases=[]
    for row in actor['records']:
        if row['role']=='calibration':continue
        seq,trial=re.search(r'Seq_(\d+)_Trial_(\d+)',row['member']).groups();row={**row,'short_name':f'S{seq}T{trial}'}
        summary,f,c=scan_motion(row,cal,cfg,reference,pairs,output);rows.append(summary);features.append(f);cases+=c
        write_new(output/(row['short_name']+'_summary.json'),json_safe(summary))
        progress(output/'progress.json',{'completed_motions':len(rows),'total_motions':13,'state':'deriving_existing_outputs','elapsed_s':time.monotonic()-started})
    allf={k:np.concatenate([f[k] for f in features]) for k in features[0]}
    matched=pose_standardization(features,rows);cross={}
    for body in ('Head','Thorax'):
        shift=np.array([r['layout'][body]['motion_median_shift_rms_m'] for r in rows])
        err=np.array([r['overall'][body]['p95'] for r in rows]);standard=np.array([r[body+'_pose_standardized_rms_m'] for r in matched['scores']],float)
        cross[body]={'layout_shift_vs_motion_p95':correlation(shift,err),
            'layout_shift_vs_pose_standardized_rms':correlation(shift,standard),
            'inference_limit':'Thirteen repeated motions of one actor; descriptive correlation only, no independent-frame p-values or causal contribution claims'}
    fail=allf['status']==0
    outcome={'schema':'andy-PiG-readonly-diagnosis-result-v1','motions':rows,'validation_frames':len(allf['status']),
        'complete_original_axial_frames':int(allf['complete_axial_frames'].sum()),'pose_groups':summarize_pose(allf),
        'pose_standardization':matched,'between_motion_associations':cross,'calibration_raw_layout_reference':calibration_layout,
        'failure_statistics':cohort(allf,fail),'converged_statistics':cohort(allf,allf['status']>0),
        'budget_stopped_final_gradient_at_or_below_registered_tolerance':int(np.sum(fail&(allf['terminal_gradient_inf']<=cfg['ik']['gradient_tolerance']))),
        'frozen_status_counts_preserved':{str(k):int(np.sum(allf['status']==k)) for k in np.unique(allf['status'])},
        'no_previous_frame_solution_warm_start_in_frozen_code':True,'frozen_results_changed':False,
        'A_qualified':False,'engineering_thresholds_set':False}
    failure_rows=[]
    for row,f in zip(rows,features):
        for i in np.flatnonzero(f['status']==0):
            failure_rows.append({'motion':row['motion'],'frame_zero_based':int(i),
                **{k:float(f[k][i]) for k in ('relative_time','visible_markers','all_frame_rms','all_frame_max','initial_missing_bodies',
                    'initial_max_borrow_age_s','initial_future_borrow_bodies','terminal_gradient_inf','terminal_jacobian_rank',
                    'previous_cost_ratio','last_converged_cost_ratio','last_converged_age_s','retained_innovation_ratio_max')}})
    write_new(output/'failed_frame_ledger.json',json_safe(failure_rows));write_new(output/'case_ledger.json',json_safe(cases))
    write_new(output/'result.json',json_safe(outcome))
    for ref in frozen:verify_asset(ref)
    verify_asset(analysis_registration['analysis_implementation'])
    write_new(output/'preservation_check.json',{'frozen_assets_verified':len(frozen),'all_unchanged':True,'optimizer_called':False})
    progress(output/'progress.json',{'state':'completed_readonly_diagnostics','motions':13,'frames':len(allf['status']),'elapsed_s':time.monotonic()-started})
