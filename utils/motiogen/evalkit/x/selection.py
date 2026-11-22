"""Subject-grouped Han development selection, never an external-data oracle."""
from collections import defaultdict

from .scoring import aggregate
from .registry import validate


def rank(inventory, candidates):
    registered=validate(candidates)
    if not inventory or any(row['dataset']!='han' for row in inventory):
        raise ValueError('Method parameters may only be selected on Han development records')
    if not any(row['eligibility']=='eligible' for row in inventory):
        raise ValueError('No source-qualified development records yet; complete qualification before candidate selection')
    ranked=[]
    for candidate in candidates:
        report=aggregate(inventory,candidate['results']);groups=report['groups']
        usable=[g for g in groups if g['eligible_original_records']]
        qualified=bool(usable) and all(g['numerical_group_pass'] for g in usable)
        worst=max((1-g['fraction'] for g in usable),default=1.)
        # Equal weight per original record, averaging aliases/segments first.
        record_errors=defaultdict(list)
        for row in inventory:
            if row['eligibility']!='eligible':continue
            result=candidate['results'].get(row['segment_id'],{})
            values=[m['value']/m['limit'] for m in result.get('metrics',[])
                    if m.get('value') is not None and m.get('limit',0)>0]
            if not values or any(m.get('status')=='failed' and m.get('value') is None for m in result.get('metrics',[])):
                error=None
            else:error=sum(values)/len(values)
            record_errors[row['original_id']].append(error)
        errors=[sum(v)/len(v) for v in record_errors.values() if v and all(x is not None for x in v)]
        # Missing tool results are a ranking failure, never silently competitive.
        incomplete=sum(any(x is None for x in v) for v in record_errors.values())
        error=sum(errors)/len(errors) if errors and not incomplete else None
        ranked.append(dict(id=candidate['id'],family=registered[candidate['id']]['family'],weight=registered[candidate['id']]['weight'],
                           qualified=qualified,worst_group_failure=worst,normalized_error=error,
                           incomplete_original_records=incomplete,complexity=registered[candidate['id']]['complexity'],groups=groups))
    # Simpler qualifying candidates first. Otherwise prioritize worst action-group
    # failures, then normalized error (missing runs make it unavailable); no GT
    # choice within a run. Same-complexity qualifiers keep the same failure order.
    ranked.sort(key=lambda r: (0,r['complexity'],r['worst_group_failure'],r['normalized_error'] if r['normalized_error'] is not None else float('inf'),r['id']) if r['qualified'] else
                (1,r['worst_group_failure'],r['normalized_error'] if r['normalized_error'] is not None else float('inf'),r['incomplete_original_records'],r['complexity'],r['id']))
    return dict(ranking=ranked,selected=ranked[0]['id'] if ranked and ranked[0]['qualified'] else None,
                provisional_best=ranked[0]['id'] if ranked else None,
                status='candidate_selected_pending_visual_and_freeze' if ranked and ranked[0]['qualified'] else 'attribution_required_no_qualifying_candidate')


def subject_cv(inventory,candidates):
    subjects=sorted(set(row['subject'] for row in inventory));folds=[]
    if len(subjects)<2:raise ValueError('Subject-grouped development CV requires multiple subjects')
    for subject in subjects:
        train=[row for row in inventory if row['subject']!=subject];test=[row for row in inventory if row['subject']==subject]
        selection=rank(train,candidates)
        chosen=next((c for c in candidates if c['id']==(selection['selected'] or selection['provisional_best'])),None)
        folds.append(dict(held_out_subject=subject,selection=selection,
                          development_fold_report=aggregate(test,chosen['results']) if chosen else None))
    return dict(role='Han development cross-validation, not an unseen external validation',folds=folds,
                full_development_selection=rank(inventory,candidates))
