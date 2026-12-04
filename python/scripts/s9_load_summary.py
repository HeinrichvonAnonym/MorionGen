"""Compact Chinese-facing evidence rollup; missing or failed data never pass."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,read,write,asset
from motiogen.evalkit.alignment.s9_load_native import read_storage
from motiogen.evalkit.alignment.core.s9_load_metrics import wording
from s9_load_score import CHAINS


def stats(values):
 v=[float(x) for x in values if x is not None and np.isfinite(x)]
 return dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,max=max(v) if v else None)


def native_counts(result):
 branches=[c for w in result['segments'] for c in w.get('chains',{}).values()]
 completed=[c for c in branches if 'health' in c]
 return dict(branches_attempted=len(branches),branches_completed=len(completed),branches_failed=len(branches)-len(completed),
  branches_reused=sum(bool(c.get('reused_native_output')) for c in branches),branches_newly_run=sum(not c.get('reused_native_output',False) for c in branches),
  SO_output_samples=sum(c['health']['SO_output_samples'] for c in completed),
  SO_failed_samples=sum(c['health']['SO_failure_messages'] for c in completed),
  insufficient_context_segments=sum('reason' in w for w in result['segments']),
  branch_seconds=sum(c['seconds'] for c in branches if not c.get('reused_native_output',False)))


def timing_summary(selection):
 pilots=[]
 for trial in ('sc_bouncy_og3','sc_2legsquat1'):
  r=read(OUT/'pilots_gauge_v2/3'/trial/'result.json');counts=native_counts(r)
  pilots.append(dict(trial=trial,elapsed_seconds=r['elapsed_seconds'],**counts,
   seconds_per_SO_output_sample=counts['branch_seconds']/counts['SO_output_samples'],
   initialization_and_other_seconds=max(0.,r['elapsed_seconds']-counts['branch_seconds']),
   reference_IK_prepared_before_timing=True))
 slow=max(p['seconds_per_SO_output_sample'] for p in pilots)
 init=max(p['initialization_and_other_seconds'] for p in pilots)
 grid=sum(r['numerical_context_grid_frames'] for r in selection['source_ledger'] if r['numerical_eligible'])
 # Four branches at step=2; 25% margin; two workers idealized. This is a
 # planning estimate, not a claim that omitted source windows were computed.
 estimate=1.25*(grid*4/2*slow+selection['numerical_eligible_records']*init)/2
 return dict(pilots=pilots,slower_pilot_seconds_per_SO_output_sample=slow,source_numerical_grid_frames=grid,
  idealized_full_two_worker_seconds=estimate,reference_IK_cost_excluded=True,
  estimate_limitation='Reference IK was prepared separately; per-window initialization and imbalance can add time. Runtime authorization preceded completion of the slow pilot.',
  decision='fixed source-selected panel; user explicitly authorizes completion beyond two hours')


def main():
 selection=read(OUT/'panel_selection.json');execution=read(OUT/'panel_execution_aa.json');sources=read(OUT/'gc/source_ledger.json');observed=read(OUT/'gc/observation_ledger_v2.json');ortho=read(OUT/'orthoload/ledger.json');trials=[];windows=[];emg=[]
 bounds=read(ROOT/'config/evalkit_osim_alignment_v1/s9_load_protocol_v1.json')['engineering_bounds']['knee']
 # The publisher's first hierarchy label is sometimes only "Standing".
 # Retain the exact AKF activity descriptions so per-day coverage is explicit.
 for day in ortho['summary']['per_day']:
  day['AKF_activity_descriptions']=sorted({r['comments'][0] for r in ortho['rows'] if r.get('included') and r['patient']==day['patient'] and r['day']==day['day'] and r['comments']})
 for e in execution['rows']:
  brief={k:e[k] for k in ('competition','subject','trial','family','status')};brief['source_frames']=e['strict_frames']
  if 'result' not in e:brief['unscorable']='execution_failed';trials.append(brief);continue
  r=read(e['result']);path=Path(e['result']['path']).parent;score=read(path/'scores.json');brief.update(common_grid_frames=r['common_grid_frames'],common_SO_success_samples=score['common_success_samples'],elapsed_seconds=r['elapsed_seconds'],prediction=r['prediction'],score_ref=asset(path/'scores.json'),result=e['result'],native=native_counts(r))
  brief['transport_difference']=r['transport_difference'];brief['filter_context_grid_frames']=read(r['preparation'])['score_context_frames']
  brief['metric_samples']=sum(w.get('common_success_samples',0) for w in score['segments'] if w.get('common_success_samples',0)>=3)
  reference_path=Path(r['source_result']['path']).parent
  _,nn,err=read_storage(reference_path/'reference_ik/reference_ik_marker_errors.sto') if (reference_path/'reference_ik/reference_ik_marker_errors.sto').exists() else read_storage(OUT/'pilots_gauge_v2'/e['competition']/e['trial']/'reference_ik/reference_ik_marker_errors.sto')
  brief['reference_marker_rms_m']=stats(err[:,nn.index('marker_error_RMS')]);brief['norm_available']=score['norm_available']
  for w in score['segments']:windows.append(dict(competition=e['competition'],subject=e['subject'],trial=e['trial'],family=e['family'],**w))
  for w in score['EMG']:emg.append(dict(subject=e['subject'],trial=e['trial'],family=e['family'],**w))
  trials.append(brief)
 rows=[]
 for subject in ('JW','SC','PS','DM'):
  for family in ('walk','squat'):
   relevant=[w for w in windows if w['subject']==subject and w['family']==family]
   for chain in CHAINS:
    selected=[w['chains'][chain] for w in relevant if chain in w['chains'] and 'health' in w['chains'][chain]];health=[x['health'] for x in selected]
    row=dict(subject=subject,family=family,chain=chain,selected_records=sum(x['subject']==subject and x['family']==family for x in selection['selected']),completed_records=sum(x['subject']==subject and x['family']==family and 'result' in x for x in trials),native_windows=len(selected),common_success_samples=sum(w.get('common_success_samples',0) for w in relevant),single_support_samples=sum(w.get('single_support_samples',0) for w in relevant),double_support_samples=sum(w.get('double_support_samples',0) for w in relevant),health={k:stats([h.get(k) for h in health]) for k in ('reserve_rms_nm','reserve_peak_nm','SO_failure_fraction')})
    row['health']['SO_output_samples']=sum(h['native_output_samples'] for h in health)
    row['health']['SO_failed_samples']=sum(h['SO_failure_messages'] for h in health)
    row['health']['SO_sample_weighted_failure_fraction']=row['health']['SO_failed_samples']/row['health']['SO_output_samples'] if row['health']['SO_output_samples'] else None
    for label in ('successful_common','all_finite_output_diagnostic'):
     row[label]={field:{k:stats([x[label].get(field,{}).get(k) for x in selected]) for k in ('rmse_bw','peak_error_bw','peak_relative_error','pearson_r')} for field in ('norm','axial')}
    row['numerical_bounds_only']={}
    for field in ('norm','axial'):
     mm=[dict(x['successful_common'][field],**x['health']) for x in selected if field in x['successful_common']]
     row['numerical_bounds_only'][field]=dict(scored_windows=len(mm),passed_windows=sum(wording(m,bounds,eligible=True,coverage_complete=True)=='与体内实测一致' for m in mm),unscored_native_windows=len(selected)-len(mm),qualification=False)
    rows.append(row)
 increments=[]
 for subject in ('JW','SC','PS','DM'):
  for family in ('walk','squat'):
   ww=[w for w in windows if w['subject']==subject and w['family']==family]
   for field in ('norm','axial'):
    for chain,previous in [('degraded_gold','reference_gold'),('degraded_J','degraded_gold'),('degraded_L','degraded_gold')]:
     differences=[]
     for w in ww:
      a=w['chains'].get(chain,{}).get('successful_common',{}).get(field);b=w['chains'].get(previous,{}).get('successful_common',{}).get(field)
      if a and b:differences.append(a['rmse_bw']-b['rmse_bw'])
     increments.append(dict(subject=subject,family=family,field=field,increment=chain+' - '+previous,rmse_bw=stats(differences)))
 emg_summary=[]
 for subject in ('JW','SC','PS','DM'):
  for chain in ('reference_gold','degraded_J','degraded_L'):
   for label in sorted({e['channel'] for e in emg if e['subject']==subject}):
    rows0=[e for e in emg if e['subject']==subject and e['chain']==chain and e['channel']==label]
    emg_summary.append(dict(subject=subject,chain=chain,channel=label,windows=len(rows0),samples=sum(e['n'] for e in rows0),r=stats(e['pearson_r'] for e in rows0),peak_difference_s=stats(e['peak_difference_s'] for e in rows0),phase_fraction=stats(e['peak_phase_fraction'] for e in rows0)))
 audit=read(OUT/'access_acceptance_final.json');tests=read(OUT/'tests/accepted_tests_final_v7.json')
 summary=dict(schema='s9-load-summary-v1',environment=read(OUT/'environment.json'),access_incident=read(OUT/'native_log_incident.json'),baseline='7d816ebeb2207e50c26b17cb1407fcd70054ad01',protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s9_load_protocol_v1.json'),out=str(OUT),flags=dict(force_eligible=False,X_qualified=False),wording=dict(knee='仅为 evalkit 测得量',L5_S1='仅为 evalkit 测得量'),qualification_reasons=['No independently established implant-to-native tibia rotation; axial channel comparison is a compression proxy','Source surface gauges and native fixed physiological model remain an approximation; inherited muscle paths and unobserved upper posture limit interpretation','All prospective bounds must pass; SO failures remain invalid and common denominators exclude them','Censored support windows do not establish complete gait-cycle performance; missing dual support for DM remains uncovered','No qualified same-day quiet relaxed VBR baseline; relative L5 comparison cannot be scored'],denominators=dict(GC_retained=172,GC_paired=136,GC_C2_failed_records=35,GC_quarantined=54,GC_source_observed_records=observed['strict_records'],GC_source_observed_frames=observed['strict_frames'],GC_numerical_eligible_records=selection['numerical_eligible_records'],GC_selected=len(selection['selected']),GC_completed=sum('result' in r for r in trials),GC_selected_subjects=sorted({r['subject'] for r in selection['selected']}),GC_common_success_samples=sum(r.get('common_SO_success_samples',0) for r in trials),Ortho_original=1221,VBR=869,fixator_unused=352,VBR_qualified_baselines=ortho['summary']['qualified_baselines'],VBR_scorable=ortho['summary']['scorable']),source_by_collection=[dict(competition=c,paired=sum(r['competition']==c for r in observed['rows']),observed=sum(r['competition']==c and r['strict_frames']>0 for r in observed['rows']),frames=sum(r['strict_frames'] for r in observed['rows'] if r['competition']==c)) for c in ('1','3','4','5','6')],paired_ledger=[{k:r[k] for k in ('competition','subject','trial','family','strict_frames','conditional_frames','source_support_reasons')} for r in observed['rows']],selection=selection['selected'],execution={k:v for k,v in execution.items() if k!='rows'},trials=trials,knee_by_subject_family=rows,paired_error_increments=increments,EMG=emg_summary,OrthoLoad=ortho['summary'],relaxed_title_rejections=[{k:r[k] for k in ('trial_id','patient','day','comments','baseline_rejection')} for r in ortho['rows'] if r.get('included') and any(s.lower().startswith('standing relaxed') for s in r['labels'])],unit_audit=read(OUT/'gc/unit_frame_checks_v2.json'),tests={k:tests[k] for k in ('unique_passed','historical_passed','restored_Grand_Challenge','new_passed','skipped','frontend_passed')},access={k:audit[k] for k in ('preserved_assets','preserved_hashes_identical','sealed_payload_accesses','external_locked_payload_accesses','main_tree_scope_violations','outside_output_writes','shared_actor_root_enumerations','actual_path_truncations','unresolved_syscalls')},strace_count=len(audit['traces']),receipts=[asset(OUT/p) for p in ('gc/source_ledger.json','gc/observation_ledger_v2.json','orthoload/ledger.json','panel_selection.json','panel_execution.json','models_gauge_v2/registry.json','engineering_pilot_v1_stop.json','input_manifest_v2.json','access_acceptance_final.json','tests/accepted_tests_final_v7.json')])
 summary['timing']=timing_summary(selection)
 summary['native_execution']={key:sum(r.get('native',{}).get(key,0) for r in trials) for key in ('branches_attempted','branches_completed','branches_failed','branches_reused','branches_newly_run','SO_output_samples','SO_failed_samples','insufficient_context_segments')}
 summary['antialias_correction']=dict(protocol=asset(OUT/'protocol/antialias_addendum.json'),original_execution=asset(OUT/'panel_execution.json'),corrected_execution=asset(OUT/'panel_execution_aa.json'),original_wall_seconds=read(OUT/'panel_execution.json')['elapsed_seconds'],correction_wall_seconds=execution['elapsed_seconds'],original_outputs_preserved=True,kinematics_native_demands_and_J_L_reused=True,original_same_time_GRF_results_not_primary=True)
 summary['receipts'].append(asset(OUT/'panel_execution_aa.json'))
 summary['denominators']['GC_metric_samples']=sum(r.get('metric_samples',0) for r in trials)
 summary['denominators']['GC_subjects_with_metric_samples']=sorted({r['subject'] for r in trials if r.get('metric_samples',0)})
 summary['denominators']['GC_records_with_metric_samples']=sum(r.get('metric_samples',0)>0 for r in trials)
 summary['denominators']['GC_selected_with_filter_context']=sum(r.get('filter_context_grid_frames',0)>0 for r in trials)
 summary['denominators']['GC_numerical_eligible_interpretation']='70 source-only SO preselection candidates, not 70 validated muscle-load records; full corrected filter context and SO success are evaluated only for the fixed panel'
 summary['receipts'].append(asset(OUT/'native_log_remediation_audit.json'))
 summary['receipts'].append(asset(OUT/'result_manifest.json'))
 summary['access'].update(result_assets=audit['result_assets'],result_hashes_identical=audit['result_hashes_identical'])
 plate=read(OUT/'gc/per_trial_plate_geometry.json')
 summary['plate_geometry_by_collection']=[dict(competition=c,status_counts=dict(Counter(r['status'] for r in plate['rows'] if r['competition']==c))) for c in ('3','4','5')]
 summary['plate_geometry_exceptions']=[{k:r.get(k) for k in ('competition','trial','status','max_corner_error_m','reason')} for r in plate['rows'] if r['status']!='identical']
 assignment=read(OUT/'gc/plate_assignment_consistency.json')
 summary['plate_assignment_check']={k:assignment[k] for k in ('changed_predicates','changed_frames','scope')}
 summary['plate_assignment_check']['max_corner_error_m']=max(r.get('max_corner_error_m') or 0. for r in plate['rows'])
 summary['plate_assignment_check']['frames']=sum(r['frames'] for r in assignment['rows'])
 summary['receipts'].append(asset(OUT/'gc/per_trial_plate_geometry.json'))
 summary['receipts'].append(asset(OUT/'gc/plate_assignment_consistency.json'))
 summary['receipts'].append(asset(OUT/'protocol/antialias_addendum.json'))
 summary['receipts'].append(asset(OUT/'protocol/antialias_implementation.json'))
 summary['predictor_constraint_maxima']={chain:{field:max((r['prediction']['constraints'][chain][field] for r in trials if 'prediction' in r),default=0.) for field in ('normal_violation','friction_violation','cop_outside_m','free_moment_bound_violation','inactive_nonzero')} for chain in ('J','L')}
 if len((json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())>=500000:raise ValueError('summary_exceeds_500KB_before_write')
 ref=write(OUT/'summary.json',summary);assert Path(ref['path']).stat().st_size<500000;print(summary['denominators'],flush=True)
if __name__=='__main__':main()
