"""Frozen paired-phase window statistics, complete missing-case denominators."""
from collections import defaultdict
import numpy as np
from . import read,asset,write_new
from .stress import arrays
from ..core.s8_core2a_propagation import resample
from x_tipping_v2_geometry import CASES
from x_tipping_analyze import cohort,discriminate

METRICS=('geometry','geometry_contactaware','force','moment_com','joint6','moment_world')


def rms(a):return float(np.sqrt(np.mean(a*a))) if len(a) else None


def analyze(run):
    reg=read(asset(run/'registration.json'));pairs=[];coverage=[];monotonic=[];failed=[];receipts=[]
    for actor in (r['actor_id'] for r in reg['actors'] if r['actor_id'].startswith('han/')):
        result=read(asset(run/actor.replace('/','__')/'xtip_result.json'))
        for route in map(read,result['records']):
            variant=route['variant'];info=route['route'];cases={c['case']:c for c in map(read,route['cases'])}
            cleanrow=cases['control'];clean=arrays(cleanrow['arrays']) if cleanrow['status']=='COMPUTED' else None
            valid=None if clean is None else clean['eligible']&np.isfinite(clean['J_force'])&np.isfinite(clean['L_force'])
            br=None if clean is None else np.r_[True,np.diff(clean['segment_id'])!=0]
            angles={}
            for name,kind,d in CASES:
                c=cases[name];z=arrays(c['arrays']) if c['status']=='COMPUTED' else None
                receipts.append(c)
                scored_frames=0 if z is None else int(np.sum(z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['L_force'])))
                coverage.append(dict(actor=actor,variant=variant,window=info['window_id'],label=info['label'],case=name,
                    total=c.get('grid_frames',c['native_frames']),valid=scored_frames,kinematic_support=c['eligible_frames'],
                    missing_prediction_frames=c['eligible_frames']-scored_frames,
                    total_clock='evaluation_grid' if 'grid_frames' in c else 'native_frames_grid_unavailable',status=c['status']))
                if z is None:failed.append(dict(actor=actor,variant=variant,window=info['window_id'],label=info['label'],case=name,error=c.get('error')))
                if kind in ('forward','lateral') and z is not None:angles[name]=z['outside']
                if name=='control':continue
                values={}
                if z is not None and clean is not None:
                    scored=z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['L_force'])
                    base={field:resample(clean['time'],clean[field],valid,br,z['phase_time']) for field in ('geometry',*[k+'_'+m for k in ('J','L') for m in ('force','moment_com','joint6','moment_world')])}
                    cm=resample(clean['time'],clean['minimum'],valid,br,z['phase_time']);ca=cm<=.02
                    hover=np.max(np.where(ca,np.maximum(z['minimum']-.02,0.),0.),axis=1)
                    penetration=np.max(np.maximum(-.025-z['minimum'],0.),axis=1)
                    z['geometry_contactaware']=np.maximum.reduce((hover,penetration,z['slip']))
                    base['geometry_contactaware']=np.max(np.maximum(-.025-cm,0.),axis=1)
                    for kernel in ('J','L'):
                        for metric in METRICS:
                            field=metric if metric.startswith('geometry') else kernel+'_'+metric
                            good=scored&np.isfinite(base[field])&np.isfinite(z[field])
                            values[(kernel,metric)]=dict(frames=int(good.sum()),clean=rms(base[field][good]),defect=rms(z[field][good]))
                for kernel in ('J','L'):
                    for metric in METRICS:
                        pairs.append(dict(actor=actor,variant=variant,window=info['window_id'],label=info['label'],cohort=cohort(info['label']),
                            source_family=info['family'],case=name,kernel=kernel,metric=metric,
                            **values.get((kernel,metric),dict(frames=0,clean=None,defect=None))))
            for kind in ('forward','lateral'):
                keys=[f'rigid_{kind}_{d}' for d in (10,20,30)]
                if all(k in angles for k in keys):
                    v=np.asarray([angles[k] for k in keys]);ok=np.isfinite(v).all(0);strict=(np.diff(v,axis=0)>1e-10).all(0)
                    monotonic.append(dict(actor=actor,variant=variant,window=info['window_id'],label=info['label'],axis=kind,total=len(ok),
                        finite=int(ok.sum()),strictly_increasing=int(np.sum(ok&strict)),nonincreasing=int(np.sum(ok&~strict))))
    groups=defaultdict(list)
    for r in pairs:groups[tuple(r[k] for k in ('variant','cohort','case','kernel','metric','window'))].append(r)
    pooled=[];unscored=[]
    for key,rs in sorted(groups.items()):
        expected={'R_K':1,'six_rotation':6,'position_only':2}[key[1]]
        if len(rs)!=expected or any(r['clean'] is None or r['defect'] is None for r in rs):
            unscored.append(dict(key=key,expected=expected,available=sum(r['clean'] is not None and r['defect'] is not None for r in rs)));continue
        pooled.append(dict(zip(('variant','cohort','case','kernel','metric','window'),key),actor=rs[0]['actor'],source_family=rs[0]['source_family'],
            clean=rms(np.asarray([r['clean'] for r in rs])),defect=rms(np.asarray([r['defect'] for r in rs]))))
    tables=[]
    for subset in ('all12','low_dynamic'):
        gg=defaultdict(list)
        for r in pooled:
            if subset=='low_dynamic' and r['source_family']!='low_dynamic':continue
            gg[tuple(r[k] for k in ('variant','cohort','case','kernel','metric'))].append(r)
        for key,rs in sorted(gg.items()):tables.append(dict(subset=subset,**dict(zip(('variant','cohort','case','kernel','metric'),key)),**discriminate(rs)))
    checks={}
    for variant in ('old','new'):
        rs=[r for r in receipts if r['variant']==variant and r['status']=='COMPUTED']
        cov=[r for r in coverage if r['variant']==variant]
        maxima=lambda key:max((r[key] for r in rs),default=None)
        constraints={}
        for kernel in ('J','L'):
            cs=[r['constraints'][kernel] for r in rs]
            constraints[kernel]=dict(
                **{k:max((r[k] for r in cs),default=None) for k in ('normal_violation_N','friction_violation_N',
                    'cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')},
                frames=sum(r['frames'] for r in cs),missing_frames=sum(r['missing_frames'] for r in cs),
                all_zero_at_1e_9=bool(cs) and all(r['numerical_zero_at_1e_9'] for r in cs))
        checks[variant]=dict(computed_cases=len(rs),case_receipts=len(cov),
            native_frames=sum(r['native_frames'] for r in rs),evaluation_grid_frames=sum(r['grid_frames'] for r in rs),
            kinematic_support_frames=sum(r['kinematic_support'] for r in cov),scored_prediction_frames=sum(r['valid'] for r in cov),
            missing_prediction_frames=sum(r['missing_prediction_frames'] for r in cov),
            native_failure_frames=sum(len(r['native_failures']) for r in rs),
            native_fk_max_m=maxima('native_fk_max_m'),native_fk_rotation_matrix_max=maxima('native_fk_rotation_matrix_max'),
            all22_rigid_max_m=maxima('native_all22_rigid_error_m'),minimum_sole_match_max_m=maxima('minimum_sole_match_max_m'),
            native_balance_identity_max=maxima('native_balance_identity_max'),
            XML_excess_max=max((r['geometry']['XML_excess'] for r in rs),default=None),
            target_reached_cases=sum(r['geometry']['target_reached'] for r in rs),constraints=constraints)
    return write_new(run/'X_Tip_regression_statistics.json',dict(planned_actor_variants=8,planned_routes=216,planned_cases=1944,
        completed_case_receipts=len(coverage),failed_cases=failed,coverage=coverage,monotonicity=monotonic,tables=tables,unscored_pooled_rows=unscored,
        geometry_constraints_summary=checks,
        paired_route_scores=pairs,window_pooling='RMS of all six rotation or both position representations; no pseudoreplicates; missing method invalidates pooled score',
        threshold='frozen higher empirical clean95%; positive iff score>threshold; LOAO clean training Dev actors only',
        source_plate_mask_used=False,heldout_actor_data_used=False,qualification_promoted=False))
