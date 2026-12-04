"""Full-window paired scores; all source windows remain in the denominator."""
from collections import defaultdict
import numpy as np
from x_tipping_v2_access import *
from x_tipping_v2_geometry import CASES,segments
from x_tipping_analyze import cohort,discriminate
from motiogen.evalkit.alignment.core.s8_core2a_propagation import resample
METRICS=('geometry','geometry_contactaware','force','moment_com','joint6','moment_world')

def rms(x):return float(np.sqrt(np.mean(x*x))) if len(x) else None

def main():
    reg=read(OUT/'registration.json');rows=[];receipts=[];missing=[];coverage=[];monotonic=[]
    for index,r in enumerate(reg['routes']):
        require_actor(r['actor_id']);dest=OUT/'runs'/r['window_id']/r['label']
        if not (dest/'control.json').exists():missing.append(dict(route=index,case='all'));continue
        clean=arrays(r['actor_id'],read(dest/'control.json')['arrays']);br=np.r_[True,np.diff(clean['segment_id'])!=0];valid=clean['eligible']&np.isfinite(clean['J_force'])&np.isfinite(clean['L_force'])
        angles={};
        for name,kind,d in CASES:
            path=dest/(name+'.json')
            if not path.exists():missing.append(dict(route=index,case=name));continue
            rec=read(path);z=arrays(r['actor_id'],rec['arrays']);receipts.append(rec)
            scored=z['eligible']&np.isfinite(z['J_force'])&np.isfinite(z['L_force']);coverage.append(dict(route=index,actor=r['actor_id'],window=r['window_id'],label=r['label'],family=r['family'],case=name,total=len(scored),valid=int(scored.sum()),ratio=float(scored.mean())))
            rec['ground_shift_speed_max_mps']=0.;rec['ground_shift_acceleration_max_mps2']=0.
            for sid in sorted(set(z['segment_id'])-{-1}):
                ids=np.flatnonzero((z['segment_id']==sid)&np.isfinite(z['ground_shift']))
                if len(ids)<5:continue
                velocity=np.gradient(z['ground_shift'][ids],z['time'][ids]);acceleration=np.gradient(velocity,z['time'][ids])
                rec['ground_shift_speed_max_mps']=max(rec['ground_shift_speed_max_mps'],float(np.max(abs(velocity))))
                rec['ground_shift_acceleration_max_mps2']=max(rec['ground_shift_acceleration_max_mps2'],float(np.max(abs(acceleration))))
            if kind in ('forward','lateral'):angles[name]=z['outside']
            if name=='control':continue
            basefields={field:resample(clean['time'],clean[field],valid,br,z['phase_time']) for field in ('geometry',*[k+'_'+m for k in ('J','L') for m in ('force','moment_com','joint6','moment_world')])}
            cm=resample(clean['time'],clean['minimum'],valid,br,z['phase_time']);ca=cm<=.02
            hover=np.max(np.where(ca,np.maximum(z['minimum']-.02,0.),0.),axis=1);penetration=np.max(np.maximum(-.025-z['minimum'],0.),axis=1)
            z['geometry_contactaware']=np.maximum.reduce((hover,penetration,z['slip']))
            basefields['geometry_contactaware']=np.max(np.maximum(-.025-cm,0.),axis=1)
            outside=z['outside'][scored&np.isfinite(z['outside'])];shift=z['ground_shift']
            for kernel in ('J','L'):
                for metric in METRICS:
                    field=metric if metric.startswith('geometry') else kernel+'_'+metric;good=scored&np.isfinite(basefields[field])&np.isfinite(z[field]);n=int(good.sum())
                    rows.append(dict(actor=r['actor_id'],window=r['window_id'],label=r['label'],cohort=cohort(r['label']),source_family=r['family'],case=name,kernel=kernel,metric=metric,frames=n,clean=rms(basefields[field][good]),defect=rms(z[field][good]),
                        outside_cm=float(np.mean(outside)*100) if len(outside) else None,outside_max_cm=float(np.max(outside)*100) if len(outside) else None,outside_fraction=float(np.mean(outside>0)) if len(outside) else None,original_active_foot_hover_fraction=float(np.mean(hover[scored]>0)) if scored.any() else None,any_foot_penetration_fraction=float(np.mean(penetration[scored]>0)) if scored.any() else None))
        for kind in ('forward','lateral'):
            keys=[f'rigid_{kind}_{d}' for d in (10,20,30)]
            if all(k in angles for k in keys):
                v=np.array([angles[k] for k in keys]);ok=np.isfinite(v).all(0);strict=(np.diff(v,axis=0)>1e-10).all(0)
                monotonic.append(dict(route=index,axis=kind,total=len(ok),finite=int(ok.sum()),strictly_increasing=int(np.sum(ok&strict)),nonincreasing=int(np.sum(ok&~strict))))
    write(OUT/'geometry_judge_definition.json',dict(primary='geometry_contactaware: max of original-active-foot min sole hover excess above .02m, any-foot penetration below -.025m, and matched material contact-point displacement. Original activity is clean kinematics, never force-platform labels.',diagnostic='geometry retains the pre-registered global lowest-point proxy as a separate diagnostic; allowing the other foot to lift does not make a conventional foot-specific geometric judge blind.',frozen_kernels_or_predictions_changed=False));
    write(OUT/'paired_route_scores.json',rows);write(OUT/'coverage.json',coverage);write(OUT/'COM_monotonicity.json',monotonic)
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in ('cohort','case','kernel','metric','window'))].append(row)
    pooled=[];unscored=[]
    for key,rs in sorted(groups.items()):
        expected={'R_K':1,'six_rotation':6,'position_only':2}[key[0]]
        if len(rs)!=expected or any(r['clean'] is None for r in rs):unscored.append(dict(key=key,expected=expected,available=sum(r['clean'] is not None for r in rs)));continue
        pooled.append(dict(zip(('cohort','case','kernel','metric','window'),key),actor=rs[0]['actor'],source_family=rs[0]['source_family'],clean=rms(np.array([r['clean'] for r in rs])),defect=rms(np.array([r['defect'] for r in rs])),outside_cm=float(np.mean([r['outside_cm'] for r in rs if r['outside_cm'] is not None])) if any(r['outside_cm'] is not None for r in rs) else None))
    tables=[]
    for subset in ('all12','low_dynamic'):
        gg=defaultdict(list)
        for row in pooled:
            if subset=='low_dynamic' and row['source_family']!='low_dynamic':continue
            gg[tuple(row[k] for k in ('cohort','case','kernel','metric'))].append(row)
        for key,rs in sorted(gg.items()):
            stats=discriminate(rs);stats['ratio']=stats['defect_mean']/stats['clean_mean'] if stats['clean_mean']>0 else None
            tables.append(dict(subset=subset,**dict(zip(('cohort','case','kernel','metric'),key)),**stats,outside_cm=float(np.mean([r['outside_cm'] for r in rs if r['outside_cm'] is not None])) if any(r['outside_cm'] is not None for r in rs) else None))
    geometry=[]
    for name,kind,d in CASES:
        rs=[r for r in receipts if r['case']==name]
        if not rs:continue
        geometry.append(dict(case=name,routes=len(rs),target_reached=sum(r['geometry']['target_reached'] for r in rs),angle_error_max_deg=max(r['geometry']['angle_error_deg'] for r in rs),rotation_jump_max_deg=max(r['geometry']['relative_rotation_jump_deg'] for r in rs),internal_change_max=max(r['geometry']['internal_change_max'] for r in rs),XML_excess=max(r['geometry']['XML_excess'] for r in rs),fk_max_m=max(r['native_fk_max_m'] for r in rs),all22_rigid_max_m=max(r['native_all22_rigid_error_m'] for r in rs),minimum_height_max_error_m=max(r['min_sole_match_max_m'] for r in rs),heel_edge_lift_max_cm=max(r['geometry']['heel_or_edge_lift_max_m'] for r in rs)*100,contact_switch_frames=sum(r['geometry']['contact_switch_frames'] for r in rs),ground_shift_max_m=max(r['geometry']['ground_shift_max_m'] for r in rs),ground_shift_speed_max_mps=max(r['ground_shift_speed_max_mps'] for r in rs),ground_shift_acceleration_max_mps2=max(r['ground_shift_acceleration_max_mps2'] for r in rs),single=sum(r['single'] for r in rs),double=sum(r['double'] for r in rs),flight=sum(r['flight'] for r in rs),hover_native_frames=sum(r['hover_frames'] for r in rs),penetration_native_frames=sum(r['penetration_frames'] for r in rs)))
    constraints={}
    for kernel in ('J','L'):
        rs=[r['constraints'][kernel] for r in receipts];constraints[kernel]={k:float(max(r[k] for r in rs)) for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')}
        constraints[kernel].update(missing_frames=sum(r['missing_frames'] for r in rs),frames=sum(r['frames'] for r in rs),all_zero=all(r['numerical_zero_at_1e_9'] for r in rs))
    out=dict(schema='x-tip-v2-results-v1',planned_windows=12,planned_routes=108,planned_cases=972,completed_cases=len(receipts),missing=missing,geometry=geometry,constraints=constraints,
        native_failure_frames=sum(len(r['native_failed']) for r in receipts),native_identity_max=max(r['native_identity_max'] for r in receipts),native_frames=sum(r['native_frames'] for r in receipts),
        coverage=dict(total=sum(r['total'] for r in coverage),valid=sum(r['valid'] for r in coverage),minimum_ratio=min(r['ratio'] for r in coverage),maximum_ratio=max(r['ratio'] for r in coverage),source_plate_mask_used=False,derivative_edge_frames_retained=sum(r['native_derivative_edge_frames'] for r in receipts),filter_edge_frames_retained=sum(r['filter_edge_frames'] for r in receipts)),
        monotonicity=dict(finite_frames=sum(r['finite'] for r in monotonic),strictly_increasing=sum(r['strictly_increasing'] for r in monotonic),nonincreasing=sum(r['nonincreasing'] for r in monotonic)),tables=tables,unscored=unscored,S6_calls=0,K2_calls=0,force_eligible=False,X_qualified=False)
    write(OUT/'analysis.json',out);print('cases',len(receipts),'min coverage',out['coverage']['minimum_ratio'],'constraints',constraints,'COM monotonic',out['monotonicity'],flush=True)
if __name__=='__main__':main()
