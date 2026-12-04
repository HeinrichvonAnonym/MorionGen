"""Paired window discrimination with clean-only, actor-held-out thresholds."""
import numpy as np
from collections import defaultdict
from x_tipping_access import *
from x_tipping_injection import CASES
from motiogen.evalkit.alignment.core.s8_core2a_propagation import resample
from motiogen.evalkit.alignment.core.s8_core2a_math import auc

def cohort(label):return 'R_K' if label=='R_K' else 'position_only' if label in ('motionlcm','omnicontrol') else 'six_rotation'

def discriminate(rows):
    a=np.array([r['clean'] for r in rows]);b=np.array([r['defect'] for r in rows]);actors=np.array([r['actor'] for r in rows]);folds=[]
    if not len(a):return dict(n=0,auc=None,fp=None,fn=None,loo_fp=None,loo_fn=None,threshold=None,folds=[])
    threshold=float(np.quantile(a,.95,method='higher'))
    for actor in ACTORS:
        test=actors==actor;train=~test
        if test.any() and train.any():
            cut=float(np.quantile(a[train],.95,method='higher'));folds.append(dict(actor=actor,n=int(test.sum()),threshold=cut,fp=float(np.mean(a[test]>cut)),fn=float(np.mean(b[test]<=cut))))
    return dict(n=len(a),auc=auc(a,b),threshold=threshold,fp=float(np.mean(a>threshold)),fn=float(np.mean(b<=threshold)),loo_fp=float(np.mean([f['fp'] for f in folds])) if folds else None,loo_fn=float(np.mean([f['fn'] for f in folds])) if folds else None,folds=folds,clean_mean=float(a.mean()),defect_mean=float(b.mean()))

def main():
    reg=read(OUT/'registration.json');rows=[];receipts=[];missing=[];coverage=[]
    for i,r in enumerate(reg['routes']):
        require_actor(r['actor_id']);dest=OUT/'final_runs'/r['window_id']/r['label']
        if not (dest/'control.json').exists():missing.append(dict(route=i,case='all'));continue
        cr=read(dest/'control.json');control=arrays(r['actor_id'],cr['arrays'])
        cv=control['eligible']&np.isfinite(control['J_force'])&np.isfinite(control['L_force'])
        nc=control['active'].sum(1)
        coverage.append(dict(actor=r['actor_id'],window=r['window_id'],family=r['family'],label=r['label'],cohort=cohort(r['label']),native_frames=cr['native_frames'],control_grid_frames=len(cv),control_common_frames=int(cv.sum()),control_single_frames=int(np.sum(cv&(nc==1))),control_double_frames=int(np.sum(cv&(nc==2))),control_flight_frames=int(np.sum(cv&(nc==0)))))
        for name,kind,value in CASES:
            p=dest/(name+'.json')
            if not p.exists():missing.append(dict(route=i,case=name));continue
            receipt=read(p);receipts.append(receipt)
            z=arrays(r['actor_id'],receipt['arrays'])
            receipt['outside_double_frames']=int(np.sum(z['eligible']&(z['outside']>0)&(z['active'].sum(1)==2)))
            receipt['outside_single_frames']=int(np.sum(z['eligible']&(z['outside']>0)&(z['active'].sum(1)==1)))
            if name=='control':continue
            cv=control['eligible']&np.isfinite(control['J_force'])&np.isfinite(control['L_force']);br=np.zeros(len(cv),bool)
            count=resample(control['time'],control['active'].sum(1).astype(float),cv,br,z['phase_time'])
            targetvalid=z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['L_force'])&np.isfinite(count)
            if kind.startswith('ankle'):targetvalid&=count==2
            splits=('all','single','double') if kind.startswith('lumbar') else ('all',)
            for split in splits:
                mask=targetvalid.copy()
                if split!='all':mask&=count==(1 if split=='single' else 2)
                for kernel in ('J','L'):
                    for metric in ('geometry','force','moment_com','joint6','moment_world'):
                        field=metric if metric=='geometry' else kernel+'_'+metric
                        base=resample(control['time'],control[field],cv,br,z['phase_time']);good=mask&np.isfinite(base)&np.isfinite(z[field]);n=int(good.sum())
                        reduce=(lambda x:float(np.max(x))) if metric=='geometry' else (lambda x:float(np.sqrt(np.mean(x*x))))
                        rows.append(dict(actor=r['actor_id'],window=r['window_id'],source_family=r['family'],label=r['label'],cohort=cohort(r['label']),case=name,kind=kind,split=split,kernel=kernel,metric=metric,frames=n,clean=reduce(base[good]) if n else None,defect=reduce(z[field][good]) if n else None,actual_deg=receipt['geometry']['actual_deg'],target_reached=receipt['geometry']['target_reached']))
    write(OUT/'paired_route_scores.json',rows)
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in ('cohort','case','split','kernel','metric','window'))].append(row)
    pooled=[];unscored=[]
    for k,rs in groups.items():
        expected={'R_K':1,'six_rotation':6,'position_only':2}[k[0]]
        if len(rs)!=expected or any(r['clean'] is None for r in rs):unscored.append(dict(key=k,expected=expected,available=sum(r['clean'] is not None for r in rs)));continue
        pooled.append(dict(zip(('cohort','case','split','kernel','metric','window'),k),actor=rs[0]['actor'],source_family=rs[0]['source_family'],clean=float(np.sqrt(np.mean([r['clean']**2 for r in rs]))),defect=float(np.sqrt(np.mean([r['defect']**2 for r in rs]))),frames=sum(r['frames'] for r in rs)))
    tables=defaultdict(list)
    for row in pooled:tables[tuple(row[k] for k in ('cohort','case','split','kernel','metric'))].append(row)
    table=[]
    for k,rs in sorted(tables.items()):table.append(dict(zip(('cohort','case','split','kernel','metric'),k),**discriminate(rs)))
    geometry=[]
    for name,kind,value in CASES:
        rs=[r for r in receipts if r['case']==name]
        geometry.append(dict(case=name,routes=len(rs),target_reached=sum(r['geometry']['target_reached'] for r in rs),zero_fallback_routes=sum(kind.startswith('ankle') and abs(r['geometry']['actual_deg'])<=1e-10 for r in rs),tilt_min=min((r['geometry'].get('actual_deg_min',r['geometry']['actual_deg']) for r in rs),default=None),tilt_max=max((r['geometry'].get('actual_deg_max',r['geometry']['actual_deg']) for r in rs),default=None),foot_drift_max_m=max((r['foot_drift_max_m'] for r in rs),default=None),sole_drift_max_m=max((r['sole_vertex_drift_max_m'] for r in rs),default=None),fk_max_m=max((r['native_fk_max_m'] for r in rs),default=None),eligible_frames=sum(r['eligible_frames'] for r in rs),outside_frames=sum(r['outside_frames'] for r in rs),outside_double_frames=sum(r['outside_double_frames'] for r in rs),outside_single_frames=sum(r['outside_single_frames'] for r in rs),single=sum(r['single'] for r in rs),double=sum(r['double'] for r in rs)))
    violations={}
    for label in ('J','L'):
        rs=[r['constraints'][label] for r in receipts]
        violations[label]={k:max((v[k] for v in rs),default=None) for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')}
        violations[label].update(missing_frames=sum(v['missing_frames'] for v in rs),frames=sum(v['frames'] for v in rs),all_numerical_zero=all(v['numerical_zero_at_1e_9'] for v in rs))
    summary=dict(schema='x-tip-dev-results-v1',actors=list(ACTORS),planned_windows=12,planned_routes=108,planned_cases=1512,completed_cases=len(receipts),missing_cases=missing,window_pooling='RMS across all six or both methods, no pseudo-replication; missing method invalidates pooled row',quantile='higher empirical 95%; positive iff score>threshold; LOAO thresholds fit clean training actors only; folds macro averaged',geometry=geometry,constraints=violations,native_failure_frames=sum(len(r['native_failed']) for r in receipts),native_identity_max=max(r['native_identity_max'] for r in receipts),tables=table,unscored_pooled_rows=len(unscored),S6_calls=0,K2_calls=0,force_eligible=False,X_qualified=False)
    summary['reference_window_coverage']=[r for r in coverage if r['label']=='R_K']
    summary['coverage_policy']='Preserve cached X4.1 source_eligible and common_kinematic_support at both phase interpolation neighbours; add current native/derivative validity. These cached observation gates can make walking coverage sparse. A additionally requires baseline double support. No post-result widening.'
    write(OUT/'scoring_coverage.json',coverage)
    write(OUT/'unscored_windows.json',unscored);write(OUT/'analysis.json',summary)
    print('cases',len(receipts),'tables',len(table),'bytes',len(__import__('json').dumps(summary).encode()),flush=True)

if __name__=='__main__':main()
