"""Offline aggregation; retains failed windows and unchanged missing metrics."""
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,ANTHRO,read,write,asset
from motiogen.evalkit.alignment.kx2b_runtime import FORCE,DYNAMICS,FLAGS,bind_io
from motiogen.evalkit.alignment.core.s8_core2a_metrics import TARGETS
from s8_core2a_summary import source_pool,defect_table
from s8_core2a_v2_summary import metrics_table,clean_judge_decomposition
from kx2b_predict import KERNELS,arrays
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import key
from kx2b_kinematic_summary import s6_summary,k2_summary,conversion_summary

def closure(native):
    result=[]
    for actor in ('all3',*ACTORS):
        scoped=[r for r in native if actor=='all3' or r['actor_id']==actor]
        for family in ('static','walk','squat','jump','other'):
            lengths=[seg['frames'] for r in scoped if r['family']==family for seg in r.get('segments',[])]
            for branch in ('raw','lp6','lp10','lp15'):
                result.append(dict(actor_id=actor,family=family,branch=branch,**source_pool(scoped,family,branch),
                    continuous_segments=len(lengths),segments_without_lowpass_lt3=sum(n<3 for n in lengths),
                    segments_with_shortened_padding_lt16=sum(3<=n<16 for n in lengths),
                    median_segment_frames=float(np.median(lengths)) if lengths else None))
    return result

def constraint_maximum(rows):
    checks=[c for r in rows for c in r['constraints'].values()]
    keys=('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max')
    return dict(outputs=len(checks),missing_frames=sum(c['missing_frames'] for c in checks),frames=sum(c['frames'] for c in checks),
        maxima={k:max((c[k] for c in checks),default=0.) for k in keys},all_numerical_zero=all(c['numerical_zero_at_1e_9'] for c in checks))

def propagation_summary(rows):
    chains={};defects={}
    chain_names=['R_K_X_gold','F_K_X_gold','F_K_X_pred_minimum_joint_moment_temporal_0.0001','F_K_X_pred_legacy_0']
    for group,labels in [('six_rotation',('ardy','chois','closd','dart','kimodo','primal')),('position_only',('motionlcm','omnicontrol'))]:
        selected=[r for r in rows if r['label'] in labels];values=[]
        for r in selected:
            if not r['chains']:continue
            z=arrays(r['arrays']);values.append(z['chain_force_bw'][z['chain_support']])
        v=np.concatenate(values) if values else np.zeros((0,4))
        chains[group]=dict(expected_routes=12*len(labels),completed_routes=len(selected),scored_routes=len(values),frames=len(v),
            force_rms_bw={k:float(np.sqrt(np.mean(v[:,i]**2))) if len(v) else None for i,k in enumerate(chain_names)},
            force_p95_bw={k:float(np.percentile(v[:,i],95)) if len(v) else None for i,k in enumerate(chain_names)},
            unscored=[dict(window_id=r['window_id'],actor_id=r['actor_id'],method=r['label'],reason=r['unscored_reason']) for r in selected if not r['chains']])
    frozen=bind_io(defect_table,DYNAMICS)
    for family,weight in KERNELS[:2]:
        name=key(family,weight);records=[{**r,'cases':r['cases'][name]} for r in rows]
        d=frozen(records);d['selection_exposure']='Frozen Han Dev/OpenCap J/L selection; Track B is independent blind evaluation; no blind tuning.'
        # The frozen routine includes an empty R_K defect group. It has no
        # scored windows here; do not average an empty population into NaN.
        active={g:v for g,v in d['groups'].items() if v['control_windows']}
        d['groups']=active;d['clean_judge_decomposition']=clean_judge_decomposition(d)
        defects[name]=d
    return dict(chains=chains,defects=defects,constraints=constraint_maximum(rows),routes=len(rows),expected_routes=96)

def main():
    reg=read(DYNAMICS/'registration.json');plan=read(DYNAMICS/'execution_plan.json')
    native=[read(DYNAMICS/r['actor_id'].replace('/','__')/'native'/r['motion_id']/'result.json') for r in reg['records']]
    predictions=[read(DYNAMICS/r['actor_id'].replace('/','__')/'prediction'/r['motion_id']/'result.json') for r in reg['records'] if r['motion_id'] in plan['prediction_motions']]
    pred={};diag={};missing={}
    for f,w in KERNELS:
        name=key(f,w)
        pred[name]={kind:metrics_table(predictions,name,'lp10',kind) for kind in ('all','single','double')}
        pred[name]['families']={fam:metrics_table(predictions,name,'lp10','all',fam) for fam in ('static','walk','squat','jump','other')}
        positive=[{**r,'scores':{name:{'lp10':{'all':r['positive_demand_diagnostic'][name]}}}} for r in predictions]
        diag[name]=metrics_table(positive,name,'lp10','all')
        missing[name]=dict(foot_frames=sum(p['undefined_predicted_cop'] for r in predictions for p in r['scores'][name]['lp10']['all']['per_foot']),
            records=sum(any(p['undefined_predicted_cop'] for p in r['scores'][name]['lp10']['all']['per_foot']) for r in predictions))
    refs=[ref for actor in ACTORS for ref in read(DYNAMICS/actor.replace('/','__')/'propagation/index.json')['records']]
    propagation=propagation_summary(list(map(read,refs)))
    force=read(FORCE/'source_evidence.json');interfaces=read(FORCE/'external_interface_registry.json')
    ledger=[read(ref) for ref in interfaces['records']]
    buckets={a:{str(b):sum(b in r['bucket_flags'] for r in ledger if r['actor_id']==a) for b in (1,2,3,4)} for a in ACTORS}
    gate,conversions=conversion_summary()
    result=dict(schema='kx2b-blind-science-summary-v1',sources=read(OUT/'registration.json')['source_denominators'],source_files=read(FORCE/'registration.json')['source_files'],
        S6=s6_summary(),MX=[read(r) for r in read(FORCE/'model_registry.json')['actors']],force_evidence=force,effective_fourway_record_counts=buckets,
        closure=closure(native),native_domain_overshoot_frames=sum(r['domain_overshoot_frames'] for r in native),native_failure_frames=sum(r['native_failure_frames'] for r in native),
        native_records=len(native),native_source_frames=sum(r['source_frames'] for r in native),native_scored_frames=sum(r['scored_frames'] for r in native),
        native_not_attempted_source_failures=[{k:r[k] for k in ('actor_id','motion_id','source_receipt','unscored_reason')} for r in native if r.get('native_attempted') is False],
        native_record_denominators=[{k:r[k] for k in ('actor_id','motion_id','family','source_frames','scored_frames','source_eligible','native_failure_frames','domain_overshoot_frames')} for r in native],
        prediction=pred,positive_demand_diagnostic=diag,missing_COP=missing,prediction_constraints=constraint_maximum(predictions),prediction_records=len(predictions),prediction_frames=sum(r['evaluation_frames'] for r in predictions),schedule=plan,
        nonpositive_gold_loaded_foot_frames=sum(r['nonpositive_gold_loaded_foot_frames'] for r in predictions),propagation=propagation,selection=read(OUT/'selected_panel.json'),
        conversions=conversions,conversion_gate_accepted=gate['accepted'],conversion_failures=gate['failures'],K2=k2_summary(),TARGETS=TARGETS,
        heldout_feedback_parameter_updates=0,window_replacements=0,**FLAGS)
    # Complete detailed receipts stay external. The compact delivery is built
    # separately and must satisfy the user's 500 KB bound.
    write(OUT/'summary/science.json',result)
    print('Track B science aggregation complete',flush=True)

if __name__=='__main__':main()
