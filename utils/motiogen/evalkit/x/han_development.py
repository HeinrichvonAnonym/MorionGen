"""Serial full-grid Han development, retaining source-qualified tool failures."""
import json
from pathlib import Path
import time

from .common import identity,save_json,sha256
from .experiment import predict
from .evaluate import run as score
from .registry import grid
from .scoring import aggregate
from .selection import subject_cv


def run(inventory_path,output):
    inventory_path,output=map(Path,(inventory_path,output))
    registration=json.loads(inventory_path.read_text());inventory=registration['inventory']
    if registration.get('status')!='registered_before_prediction' or not inventory or any(r['dataset']!='han' for r in inventory):
        raise ValueError('Supply the complete pre-registered Han source-qualification inventory')
    if not any(r['eligibility']=='eligible' for r in inventory):raise ValueError('Source qualification must precede development scoring')
    ids=[r['segment_id'] for r in inventory]
    if len(ids)!=len(set(ids)):raise ValueError('Each supplied interval needs a unique segment ID; original IDs still group repeated exports')
    if output.exists():raise FileExistsError('Use a new development version; preserve all feedback')
    output.mkdir(parents=True);candidates=[];timing=[];started=time.monotonic()
    for entry in grid():
        candidate=dict(entry,results={})
        for index,row in enumerate(inventory):
            if row['eligibility']!='eligible':continue
            case=output/entry['id']/f'{index:05d}';case.mkdir(parents=True)
            tick=time.monotonic()
            stage='reference_and_independent_normalization'
            try:
                height=float(row['height_m']);bw=float(row['bw_N'])
                if not row.get('reference') or not Path(row['reference']).is_file():raise FileNotFoundError('Source-qualified record lacks a fixed reference')
                stage='contact_input'
                if not row.get('contacts') or not Path(row['contacts']).is_file():raise FileNotFoundError('Explicit contact input missing')
                # No GT loads, score masks or event labels are passed to predict.
                stage='estimation'
                predict(row['reference'],row['contacts'],case/'estimate','han',height,entry['family'],entry['weight'],output/'not_frozen')
                stage='source_export_and_scoring'
                result=score(row['gold'],case/'estimate/prediction.npz',row['score_spec'],case/'score.json','han',bw,height,output/'not_frozen')
            except Exception as exc:
                result=dict(pass_numerical=False,failures=['pipeline_failure: '+type(exc).__name__+': '+str(exc)],metrics=[],
                    acceptance_status='failed_pipeline',failure_stage=stage,visual_status='pending',dataset='han',segment_id=row['segment_id'],original_id=row['original_id'])
                save_json(case/'score.json',result)
            candidate['results'][row['segment_id']]=result
            elapsed=time.monotonic()-tick
            save_json(case/'timing.json',dict(elapsed_s=elapsed,original_id=row['original_id'],segment_id=row['segment_id']))
            if len(timing)<2:
                timing.append(dict(candidate=entry['id'],segment_id=row['segment_id'],elapsed_s=elapsed,status=result['acceptance_status']))
                save_json(output/'timing_pilot.json',dict(cases=timing,workers=1,remaining_policy='serial; no external prediction, no per-record parameter selection'))
                print(json.dumps(dict(timing_pilot=timing[-1]),ensure_ascii=False),flush=True)
        candidates.append(candidate);save_json(output/'candidates.json',dict(candidates=candidates,complete_grid=len(candidates)==13))
    cv=subject_cv(inventory,candidates);selected=cv['full_development_selection']['selected']
    selected_candidate=next((c for c in candidates if c['id']==selected),None)
    diagnostic=selected_candidate or next(c for c in candidates if c['id']==cv['full_development_selection']['provisional_best'])
    selected_report=aggregate(inventory,diagnostic['results'])
    result=dict(status=cv['full_development_selection']['status'],cv=cv,groups=selected_report['groups'],
        method={k:selected_candidate[k] for k in ('id','family','weight')} if selected_candidate else None,
        diagnostic_candidate_id=diagnostic['id'],groups_are_provisional=selected_candidate is None,
        inventory_path=str(inventory_path.resolve()),inventory_sha256=sha256(inventory_path),
        candidate_results_sha256=sha256(output/'candidates.json'),code_identity=identity(),elapsed_s=time.monotonic()-started,
        visual_status='pending_user_review',formal_acceptance=False,
        conclusion='Development selection only; no qualifying candidate means attribution, not threshold relaxation or external test tuning')
    save_json(output/'development.json',result);return result
