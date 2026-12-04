"""Record-macro confirmation tables; missing official metrics remain missing."""
import collections
import json
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2b_frozen import CONFIGURATIONS,validate_manifest
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import key

CONDITIONS=('walking','walkingTS','squats','squatsAsym','STS','STSweakLegs','DJ')
NAMES=[key(*c) for c in CONFIGURATIONS]


def stats(values):
    v=[float(v) for v in values if v is not None and np.isfinite(v)]
    return dict(mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,n=len(v),missing=len(values)-len(v))


def table(rows,config,subset):
    v=[r['configurations'][config][subset] for r in rows];s=[r['score'] for r in v]
    keys=s[0]['values'].keys() if s else []
    return dict(records=len(rows),scored_records=sum(x['frames']>0 for x in s),frames=sum(x['frames'] for x in s),
        strict_pass=sum(x['record_pass'] for x in s),complete_event_records=sum(x['event_coverage_complete'] for x in s),
        undefined_COP_foot_frames=sum(f['undefined_predicted_cop'] for x in s for f in x['per_foot']),
        five_metrics={k:stats([x['values'][k] for x in s]) for k in keys},
        complete_COP_record_metrics={k:stats([x['values'][k] if not any(f['undefined_predicted_cop'] for f in x['per_foot']) else None for x in s]) for k in ('foot_cop_planar_rmse_m','foot_free_moment_vector_rmse_bwh')},
        normalized_error=stats([x['normalized_error'] for x in s]),
        official_finite_error=bool(s and all(x['normalized_error'] is not None for x in s)),
        total_force_rmse_bw=stats([x['total_force_rmse_bw'] for x in s]),total_moment_rmse_bwh=stats([x['total_moment_rmse_bwh'] for x in s]),
        pairwise_force_rmse_bw=stats([x['pairwise_foot_force_rmse_bw'] for x in s]),
        balance_force_rms_bw=stats([x['balance']['force']['rms'] for x in v]),balance_moment_rms_bwh=stats([x['balance']['moment']['rms'] for x in v]),
        observed_segment_peak_bw=stats([max((f['censored_segment_peak'] for f in x['per_foot'] if f['censored_segment_peak'] is not None),default=None) for x in s]),
        observed_segment_impulse=stats([max((f['censored_segment_impulse'] for f in x['per_foot'] if f['censored_segment_impulse'] is not None),default=None) for x in s]))


def closure(rows):
    return {b:dict(records=len(rows),scored_records=sum(r['eligible_frames']>0 for r in rows),frames=sum(r['eligible_frames'] for r in rows),
        force_rms_bw=stats([r['branches'][b]['force']['rms'] for r in rows]),force_p95_bw=stats([r['branches'][b]['force']['p95'] for r in rows]),
        moment_rms_bwh=stats([r['branches'][b]['moment']['rms'] for r in rows]),moment_p95_bwh=stats([r['branches'][b]['moment']['p95'] for r in rows]),
        vertical_dc_bw=stats([r['branches'][b]['vertical_dc'] for r in rows])) for b in ('unfiltered','lp10')}


def direction(rows):
    answer={}
    for base,modified in [('squats','squatsAsym'),('walking','walkingTS'),('STS','STSweakLegs')]:
        details=[]
        for subject in SUBJECTS:
            pair=[[r for r in rows if r['actor_id']=='opencap/subject'+str(subject) and r['condition']==c and r['eligible_frames']>0] for c in (base,modified)]
            if not all(pair):
                details.append(dict(subject=subject,status='missing_retained_paired_condition',source_trials=[len(p) for p in pair]));continue
            metrics={}
            for metric in ('left_ratio','vertical_peak_bw','ml_shear_bw','left_cop_z_m','right_cop_z_m'):
                gold=[stats([r['gold_directional'][metric] for r in p])['mean'] for p in pair]
                g=None if None in gold else gold[1]-gold[0];pred={}
                for name in NAMES:
                    values=[stats([r['configurations'][name]['directional'][metric] if r['configurations'][name]['directional'] else None for r in p])['mean'] for p in pair]
                    delta=None if None in values else values[1]-values[0]
                    pred[name]=dict(delta=delta,sign_agrees=None if g is None or delta is None or g==0 else bool(np.sign(g)==np.sign(delta)))
                metrics[metric]=dict(gold_delta=g,predictions=pred)
            details.append(dict(subject=subject,status='paired',source_trials=[len(p) for p in pair],metrics=metrics))
        summary={}
        for metric in ('left_ratio','vertical_peak_bw','ml_shear_bw','left_cop_z_m','right_cop_z_m'):
            summary[metric]={}
            for name in NAMES:
                valid=[r['metrics'][metric] for r in details if r['status']=='paired' and r['metrics'][metric]['gold_delta'] is not None and r['metrics'][metric]['predictions'][name]['delta'] is not None]
                g=np.array([r['gold_delta'] for r in valid]);p=np.array([r['predictions'][name]['delta'] for r in valid]);sg=[r['predictions'][name]['sign_agrees'] for r in valid if r['predictions'][name]['sign_agrees'] is not None]
                summary[metric][name]=dict(pairs=len(valid),sign_n=len(sg),sign_correct=sum(sg),sign_rate=float(np.mean(sg)) if sg else None,
                    delta_mae=float(np.mean(abs(p-g))) if len(g) else None,delta_correlation=float(np.corrcoef(g,p)[0,1]) if len(g)>1 and np.std(g)>0 and np.std(p)>0 else None)
        answer[modified+'_minus_'+base]=dict(details=details,summary=summary,aggregation='Equal original-trial means within actor/condition; difference modified minus baseline. Same eligible intervals for gold and predictions. STS conservative post-seatoff fragments, not full rising events.')
    return answer


def main():
    reg=read(OUT/'registration.json');natives=[];preds=[];models=[]
    for r in reg['records']:
        natives.append(read(OUT/r['subject']/r['motion']/'native.json'));preds.append(read(OUT/r['subject']/r['motion']/'prediction.json'))
    for subject in SUBJECTS:models.append(read(OUT/('subject'+str(subject))/'model_audit.json'))
    constraints={name:{k:max(r['constraints'][name][k] for r in preds) for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')} for name in NAMES}
    for name in NAMES:
        constraints[name].update(frames=sum(r['constraints'][name]['frames'] for r in preds),missing_frames=sum(r['constraints'][name]['missing_frames'] for r in preds),all_numerical_zero=all(r['constraints'][name]['numerical_zero_at_1e_9'] for r in preds))
    ledger=[{k:r[k] for k in ('actor_id','motion','frames','decision','X4_2_disposition')} for r in reg['ledger']]
    result=dict(schema='s8-core2b-confirmation-summary-v1',freeze_lock=read(OUT/'frozen_manifest_lock.json'),
        positioning='Post-freeze cross-laboratory confirmation; all10 source subjects overlap old Uhlrich2023; no unseen-subject/blind-test claim',
        aggregation='Equal original-record macro means with n/missing shown; per-record metric is max of feet as frozen Han. Missing official COP retains infinite penalty. Observed segment peak/impulse are separately descriptive, never promoted to complete-event pass.',
        denominator=dict(original_records=len(ledger),original_optical_frames=sum(r['frames'] for r in ledger),categories=dict(collections.Counter(r['X4_2_disposition'] for r in ledger)),formal_records=len(preds),attempted_records=len(natives),native_ik_frames=sum(r['source_frames'] for r in natives),grid_frames=sum(r['grid_frames'] for r in natives),eligible_frames=sum(r['eligible_frames'] for r in natives),native_domain_frames=sum(r['model_domain_failure_frames'] for r in natives),native_failure_frames=sum(r['native_failure_frames'] for r in natives),unmeasured_chair_frames=sum(r['unmeasured_chair_support_frames'] for r in natives),unknown_foot_frames=sum(r['unknown_foot_frames'] for r in natives)),
        ledger=ledger,model_audits=models,constraints=constraints,
        closure={'all':closure(natives),**{c:closure([r for r in natives if r['condition']==c]) for c in CONDITIONS}},
        prediction={name:{s:table(preds,name,s) for s in ('all','positive_demand','single','double')} for name in NAMES},
        conditions={c:{name:table([r for r in preds if r['condition']==c],name,'all') for name in NAMES} for c in CONDITIONS},
        walking_single={name:table([r for r in preds if r['condition'] in ('walking','walkingTS')],name,'single') for name in NAMES},
        jump_variants={c:{name:table([r for r in preds if r['variant']==c],name,'all') for name in NAMES} for c in ('DJ','DJAsym')},
        direction=direction(preds),nonpositive_conflicts=[{k:r[k] for k in ('actor_id','motion','condition','conflict_foot_frames','conflict_time_frames','conflict_intervals')} for r in preds if r['conflict_foot_frames']],
        source_audits=[{k:r[k] for k in ('actor_id','motion','condition','source_frames','source_optical_frames','grid_frames','eligible_frames','code_counts','support_counts','unmeasured_chair_support_frames','model_domain_failure_frames','native_failure_frames','clocks','force_audit','cop_audit','unloaded_channels','quiet_frames','quiet_vertical_BW','native_ID_balance_identity_max','native_ID_checks','filter_edge_frames','short_segments')} for r in natives],
        missing_capabilities=['Raw individual force-plate electronics, unthresholded unloaded baseline and physical plate corners absent; provided R/L assigned channels are source processing','No measured chair support; conservative near-upright windows censor rising portions and seated frames','Three-marker foot outline is a surface proxy with incomplete sole extent; force-derived correction and expansion forbidden','Independent collection-state weighing / soft-tissue dynamics not established; closure residual not uniquely BSIP error'],
        **FLAGS)
    write(OUT/'scientific_summary.json',result)
    print('denominator',result['denominator'],flush=True)
    print('constraints',constraints,flush=True)
    print('comparison',{name:{k:result['prediction'][name]['all'][k] for k in ('pairwise_force_rmse_bw','balance_force_rms_bw','undefined_COP_foot_frames','strict_pass')} for name in NAMES},flush=True)


if __name__=='__main__':main()
