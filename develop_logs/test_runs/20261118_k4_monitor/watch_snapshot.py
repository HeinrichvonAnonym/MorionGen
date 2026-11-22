"""One-shot filesystem status snapshot, no scheduling, fitting, or scoring."""
import json,datetime,shutil
from pathlib import Path
B=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/evalkit_k4_20261117');O=B/'monitor_cache_20261118/snapshots';O.mkdir(parents=True,exist_ok=True);prior_path=O/'watch_latest.json';prior=json.loads(prior_path.read_text()) if prior_path.exists() else {};current={}
for n in ['pool_transfer','real_fidelity','composed_pool','real_centres']:
 p=B/f'closure_{n}_20261118_v1';q=p/'progress.json';d=json.loads(q.read_text()) if q.exists() else {'results':[]};current[n]={'completed_records':len(d['results']),'execution_failed':sum(r.get('status')=='failed' for r in d['results']),'completion':(p/'completion.json').exists()}
p=B/'full_regression_20261118_unified_v2';d=json.loads((p/'progress.json').read_text());current['full_v2']={k:d.get(k) for k in ['state','stage','finished','completed','passed','failed']};current['full_v2'].update(stage_failure=(p/'stage_failure.json').exists(),completion=(p/'completion.json').exists())
p=B/'full_regression_20261118_unified_v2/scheduling_superseded.json';current['full_v2']['superseded_before_fitting']=p.exists()
p=B/'full_regression_20261118_budget_v3';d=json.loads((p/'progress.json').read_text());current['full_budget_v3']={k:d.get(k) for k in ['state','stage','finished','completed','passed','failed']};current['full_budget_v3'].update(stage_failure=(p/'stage_failure.json').exists(),completion=(p/'completion.json').exists())
for suffix in ['controlled','actual']:
 p=B/('closure_solver_trust_20261118_v1_'+suffix);q=p/'progress.json';d=json.loads(q.read_text()) if q.exists() else {'results':[]}
 current['solver_trust_'+suffix]={'started':p.exists(),'completed_records':len(d['results']),'execution_failed':sum(r.get('status')=='failed' for r in d['results']),'completion':(p/'completion.json').exists()}
for suffix in ['controlled','actual']:
 p=B/('closure_solver_trust_20261118_v2_'+suffix);q=p/'progress.json';d=json.loads(q.read_text()) if q.exists() else {'results':[]}
 current['solver_trust_v2_'+suffix]={'started':p.exists(),'completed_records':len(d['results']),'execution_failed':sum(r.get('status')=='failed' for r in d['results']),'completion':(p/'completion.json').exists()}
controllers={'pool_transfer':(277867,'evalkit_k4_optimize.py'),'real_fidelity':(278611,'evalkit_k4_real_fidelity.py'),'composed_pool':(282105,'evalkit_k4_optimize.py'),'real_centres':(291017,'evalkit_k4_real_ablation.py'),'full_v2':(288821,'evalkit_k4_full_regression.py'),'solver_trust_controlled':(292847,'run_solver_trust_v1.py'),'solver_trust_actual':(292847,'run_solver_trust_v1.py'),'solver_trust_v2_controlled':(293942,'run_solver_trust_v2.py'),'solver_trust_v2_actual':(293942,'run_solver_trust_v2.py'),'full_budget_v3':(301370,'evalkit_k4_full_regression.py')}
p=B/'closure_actual_path_20261118_v1';q=p/'completion.json';d=json.loads(q.read_text()) if q.exists() else {}
current['actual_path_v1']={'started':p.exists(),'completion':q.exists(),'status':d.get('status','running'),'error':d.get('error'),'native_score_exactly_unchanged':d.get('native_score_exactly_unchanged')}
controllers['actual_path_v1']=(298718,'evalkit_k4_actual_path.py')
for n,(pid,script) in controllers.items():
 try:running=script in Path('/proc',str(pid),'cmdline').read_bytes().decode(errors='replace')
 except OSError:running=False
 current[n]['controller_running']=running
 if not running and not current[n]['completion'] and not current[n].get('stage_failure') and not current[n].get('superseded_before_fitting') and prior.get('states',{}).get(n,{}).get('controller_running') is not False:print('ALERT controller missing before completion',n,pid)
p=B/'full_candidate_ablation_20261118_v1/progress.json'
if p.exists():
 d=json.loads(p.read_text());current['candidate_ablation']={k:d.get(k) for k in ['expected_routes','applicable_cells','independently_evaluated_cells','candidate_passed_cells','candidate_metric_failed_cells','execution_failed_cells','pending_cells','fully_evaluated_routes','all_candidates_passed_routes','selector_evaluated_routes','selector_passed_routes','selector_missed_passing_routes','selector_comparison_complete_routes']}
if 'candidate_ablation' in current:
 current['candidate_ablation']['fully_reviewed_without_passing_candidate']=[r['window']+'_'+r['method'] for r in d.get('rows',[]) if r.get('fully_evaluated') and r.get('any_candidate_passed') is False]
 n='candidate_ablation';handoff=B/'full_candidate_ablation_20261118_v1/handoff_v3.json';pid=json.loads(handoff.read_text())['pid'] if handoff.exists() else 307857
 try:running='evalkit_k4_candidate_ablation.py' in Path('/proc',str(pid),'cmdline').read_bytes().decode(errors='replace')
 except OSError:running=False
 current[n]['controller_running']=running;current[n]['completion']=(B/'full_candidate_ablation_20261118_v1/completion.json').exists()
 if not running and not current[n]['completion'] and prior.get('states',{}).get(n,{}).get('controller_running') is not False:print('ALERT ablation controller missing',pid)
for k,v in current.items():
 if prior.get('states',{}).get(k)!=v:print(k,json.dumps(v))
free=shutil.disk_usage(B).free/2**30
if free<80:print('ERROR disk reserve',free)
prior_path.write_text(json.dumps({'timestamp':datetime.datetime.now().isoformat(),'states':current,'free_GiB':free},indent=2)+'\n')
