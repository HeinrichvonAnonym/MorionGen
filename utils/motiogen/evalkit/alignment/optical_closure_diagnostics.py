"""Read-only motion/marker attribution of the frozen optical closure.

No optimization, filtering, relabeling, calibration, or acceptance decisions.
Tail references are the already published quantiles, never new thresholds.
"""
from itertools import combinations
from pathlib import Path
import json
import subprocess
import time
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .object_registry import read
from .optical_sources import load_reliable_original
from .optical_pig_diagnostics import stats, correlation


PAIRS = list(combinations(('LASI','RASI','LPSI','RPSI'),2)) + [
    (s+a,s+b) for s in ('L','R') for a,b in (
        ('THI','KNE'),('ASI','THI'),('ASI','KNE'),('THI','TIB'),
        ('THI','ANK'),('KNE','ANK'),('TIB','ANK'),('KNE','TIB'))]


def distances(p,names):
    return {a+'/'+b:np.linalg.norm(p[:,names.index(a)]-p[:,names.index(b)],axis=1) for a,b in PAIRS}


def lateral(p,names,first,second):
    a=p[:,names.index(first[0])]-p[:,names.index(first[1])]
    b=p[:,names.index(second[0])]-p[:,names.index(second[1])]
    value=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    valid=np.isfinite(value)
    return {'cosine':stats(value),'negative_frames':int((value[valid]<0).sum()),
            'valid_frames':int(valid.sum()),'negative_fraction':float(np.mean(value[valid]<0)) if valid.any() else None}


def metric(values,thresholds):
    v=np.asarray(values);finite=np.isfinite(v)
    return {**stats(v),'squared_error_sum_m2':float(np.nansum(v*v)),
            'tail_points':{k:int((v[finite]>t).sum()) for k,t in thresholds.items()}}


def run(index_path,distribution_path,output):
    started=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    inputs={};stamps={}
    def remember(ref):
        verify_asset(ref);p=Path(ref['path']);s=p.stat();inputs[str(p)]=ref;stamps[str(p)]=(s.st_size,s.st_mtime_ns)
        return ref
    def doc(ref):remember(ref);return read(ref)
    index=doc(asset(index_path));registration=doc(index['registration']);cfg=registration['config']
    full=doc(asset(distribution_path/'full_roster.json'));left_ref=full['regions']['LThigh']['fit_errors_m']['p95']
    write_new(output/'registration.json',{'implementation':asset(__file__),
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_index':asset(index_path),'published_distribution':asset(distribution_path/'full_roster.json'),
        'requested_actors':['andy/2193','andy/8524','andy/5124'],'left_thigh_published_p95_m':left_ref,
        'raw_pair_specification':PAIRS,'no_engineering_threshold':True,'optimizer_called':False,
        'historical_exposure':'Previously exposed development outputs; descriptive attribution only',
        'model_mask_labels_and_admission_unchanged':True})
    actor_results=[];left_all=[]
    for entry in index['actors']:
        actor=doc(entry['result']);summary=doc(asset(distribution_path/(entry['actor_id'].replace('/','_')+'.json')))
        prep=doc(actor['prepared']);cal=doc(prep['calibration']);remember(cal['model'])
        sites=cal['local_sites_m'];thresholds={k:summary['fit_errors_m'][k] for k in ('p95','p99')}
        rows=[];all_errors=[]
        for rr in actor['records']:
            r=doc(rr['result']);remember(r['states']);src=doc(r['source'])
            remember(src['decoded']);remember(src['quality']);mask=doc(r['source_mask']);remember(mask['mask'])
            _,old,t,names,raw,old_reasons=load_reliable_original({'result':r['source']})
            with np.load(mask['mask']['path']) as z:new_reasons=z['reasons'];mask_names=z['names'].tolist()
            if mask_names!=names:raise ValueError('Source mask names differ')
            p=raw.copy();p[new_reasons!=0]=np.nan
            with np.load(r['states']['path']) as z:
                e=z['marker_residual_m'];markers=z['marker_names'].tolist();status=z['solver_status']
                gradient=z['final_gradient_inf'];iterations=z['solver_iterations'];history=z['initial_history_source']
                if not np.array_equal(t,z['time']):raise ValueError('Raw and fitted clocks differ')
            if not np.array_equal(np.isfinite(e),np.isfinite(p[:,[names.index(n) for n in markers]]).all(-1)):
                raise ValueError('Residual and original observation denominators differ')
            pairs=distances(p,names);left_ix=[markers.index(n) for n in ('LTHI','LKNE')]
            left=e[:,left_ix];left_all.append(left.ravel());visible=np.isfinite(e).sum(1)
            row={k:r[k] for k in ('actor_id','motion','role','frames','source','source_mask','model','states','iterations','status_counts','fit_errors_m','regions_m')}
            row['body_squared_error_m2']={b:v['n']*v['rms']**2 if v['n'] else 0. for b,v in r['regions_m'].items()}
            row['whole']=metric(e,thresholds);row['left_thigh']=metric(left,{'global_p95':left_ref})
            row['marker_errors']={n:metric(e[:,j],thresholds) for j,n in enumerate(markers)}
            row['source_pairs']={}
            for k,v in pairs.items():
                measured=stats(v);center=measured['p50']
                row['source_pairs'][k]={'distance_m':measured,
                    'absolute_deviation_from_motion_median_m':stats(abs(v-center) if center is not None else [])}
            row['source_coverage']={n:{'raw_visible':int(np.isfinite(raw[:,j]).all(-1).sum()),
                'old_reliable':int((old_reasons[:,j]==0).sum()),'new_reliable':int((new_reasons[:,j]==0).sum())} for j,n in enumerate(names)}
            row['pelvis_lateral']={
                'posterior_vs_anterior':lateral(p,names,('LPSI','RPSI'),('LASI','RASI')),
                'anterior_vs_knees':lateral(p,names,('LASI','RASI'),('LKNE','RKNE')),
                'posterior_vs_knees':lateral(p,names,('LPSI','RPSI'),('LKNE','RKNE'))}
            row['solver_groups']={}
            for group,sel in [('converged',status>0),('budget_failed',status==0),('no_observation',status<0)]:
                row['solver_groups'][group]={'frames':int(sel.sum()),'errors_m':stats(e[sel]),
                    'visible_markers':stats(visible[sel]),'gradient':stats(gradient[sel]),'iterations':stats(iterations[sel]),
                    'missing_history_frames':int((sel&(history<0)).sum())}
            row['thigh_pair_controls']={}
            for side in ('L','R'):
                a,b=side+'THI',side+'KNE';model_dist=float(np.linalg.norm(np.array(sites[a])-sites[b]));v=pairs[a+'/'+b]
                ea,eb=e[:,markers.index(a)],e[:,markers.index(b)];delta=abs(v-model_dist)
                # Reverse triangle inequality: unavoidable residual-sum lower bound for any rigid pose.
                slack=ea+eb-delta
                minimum_slack=stats(slack)['min']
                if minimum_slack is not None and minimum_slack<-1e-8:raise ValueError('Frozen geometry/marker residual identity failed')
                row['thigh_pair_controls'][side]={'frozen_distance_m':model_dist,'raw_minus_model_m':stats(v-model_dist),
                    'unavoidable_residual_sum_m':stats(delta),'actual_residual_sum_m':stats(ea+eb),
                    'minimum_triangle_slack_m':minimum_slack,
                    'raw_pair_change_vs_marker_error':correlation(delta,ea)}
            # Concrete native rows for each of the four highest-energy markers; no filtering decisions.
            top=np.argsort(np.nansum(e*e,axis=0))[-4:][::-1];cases=[]
            for j in top:
                frames=np.flatnonzero(np.isfinite(e[:,j]))
                if not len(frames):continue
                f=int(frames[np.argmax(e[frames,j])]);n=markers[j]
                nearest=np.linalg.norm(raw[f]-raw[f,names.index(n)],axis=1);nearest[names.index(n)]=np.inf
                peers=np.argsort(np.where(np.isfinite(nearest),nearest,np.inf))[:3]
                cases.append({'marker':n,'frame_zero_based':f,'time_from_motion_start_s':float(t[f]-t[0]),
                    'error_m':float(e[f,j]),'solver_status':int(status[f]),'iterations':int(iterations[f]),
                    'gradient':float(gradient[f]),'visible_markers':int(visible[f]),'history_source':int(history[f]),
                    'raw_point_m':raw[f,names.index(n)].tolist(),'old_reason':int(old_reasons[f,names.index(n)]),
                    'new_reason':int(new_reasons[f,names.index(n)]),
                    'nearest_raw_markers':[{'marker':names[k],'distance_m':float(nearest[k])} for k in peers]})
            row['case_frames']=cases;rows.append(row);all_errors.append(e)
        E=np.concatenate(all_errors);full_stats=stats(E)
        for k in ('rms','p50','p95','p99','max'):
            if abs(full_stats[k]-summary['fit_errors_m'][k])>1e-12:raise ValueError('Published whole-actor metric differs')
        total=float(np.nansum(E*E));tail_totals={k:int((E[np.isfinite(E)]>v).sum()) for k,v in thresholds.items()}
        for row in rows:
            row['whole']['squared_error_fraction']=row['whole']['squared_error_sum_m2']/total
            row['whole']['actor_tail_fraction']={k:row['whole']['tail_points'][k]/v if v else None for k,v in tail_totals.items()}
        ranked=sorted(range(15),key=lambda i:rows[i]['whole']['squared_error_sum_m2'],reverse=True)
        concentration={}
        for count in (1,2):
            ix=ranked[:count];complement=np.concatenate([e for i,e in enumerate(all_errors) if i not in ix])
            concentration[str(count)]={'motions':[rows[i]['motion'] for i in ix],'motion_fraction':count/15,
                'squared_error_fraction':sum(rows[i]['whole']['squared_error_fraction'] for i in ix),
                'actor_tail_fraction':{k:sum(rows[i]['whole']['tail_points'][k] for i in ix)/v if v else None for k,v in tail_totals.items()},
                'diagnostic_complement_only':stats(complement),'source_disposition_changed':False}
        result={'actor_id':entry['actor_id'],'published_summary':asset(distribution_path/(entry['actor_id'].replace('/','_')+'.json')),
            'calibration':prep['calibration'],'calibration_motion_names':[r['motion'] for r in rows if r['role']=='calibration'],
            'geometry_stable':cal['geometry_stable'],'calibration_last_iteration':cal['calibration_history'][-1],
            'motions':rows,'top_motion_concentration':concentration,'A_qualified':False,'k2_0_allowed':False}
        ref=write_new(output/(entry['actor_id'].replace('/','_')+'.json'),result);actor_results.append({'actor_id':entry['actor_id'],'result':ref})
        print(entry['actor_id'],'15/15 read-only diagnostics complete',flush=True)
    left=np.concatenate(left_all);s=stats(left)
    if abs(s['p95']-left_ref)>1e-12:raise ValueError('Published left-thigh P95 differs')
    write_new(output/'index.json',{'actors':actor_results,'left_thigh':s,'original_frames':full['frames'],
        'original_motions':195,'original_actors':13,'optimizer_called':False,'A_qualified':False,'k2_0_allowed':False})
    # Every consumed asset is content checked; confirm again after the scan.
    for path,ref in inputs.items():
        current=Path(path).stat()
        if (current.st_size,current.st_mtime_ns)!=stamps[path]:raise ValueError('Input changed during scan: '+path)
        verify_asset(ref)
    write_new(output/'preservation.json',{'assets':list(inputs.values()),'all_unchanged':True,
        'elapsed_s':time.monotonic()-started,'optimizer_called':False,'new_masks_created':False})
