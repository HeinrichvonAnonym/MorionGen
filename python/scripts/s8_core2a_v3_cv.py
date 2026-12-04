"""Actor-grouped nested weight selection; test actors never select fold weights."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import FAMILIES,GRID
from motiogen.evalkit.alignment.core.s8_core2a_metrics import rank_records
from s8_core2a_v3_predict import key


def ordering(rank):
    return (rank['worst_family_failure'],rank['normalized_error'] if rank['normalized_error'] is not None else float('inf'))


def select_weight(rows,family,train_actors):
    candidates=[]
    for f,w in GRID:
        if f!=family:continue
        records=[dict(actor_id=r['actor_id'],original_group=r['original_group'],family=r['family'],
            score=r['scores'][key(f,w)]['lp10']['all']) for r in rows if r['actor_id'] in train_actors]
        candidates.append(dict(weight=w,ranking=rank_records(records)))
    choice=min(candidates,key=lambda c:(*ordering(c['ranking']),c['weight']))
    return choice,candidates


def main():
    install_guard();reg=read(OUT/'registration.json');rows=[]
    rows=[read(OUT/r['actor_id'].replace('/','__')/'prediction'/r['motion_id']/'result.json') for r in reg['records'] if r['motion_id'] in reg['prediction_motions']]
    assert len(rows)==27
    folds=[];oof={f:[] for f in FAMILIES}
    for heldout in ACTORS:
        train=[a for a in ACTORS if a!=heldout];choices={}
        for family in FAMILIES:
            choice,grid=select_weight(rows,family,train);choices[family]=dict(selected_weight=choice['weight'],training_grid=grid)
            for r in rows:
                if r['actor_id']==heldout:oof[family].append(dict(actor_id=heldout,original_group=r['original_group'],
                    motion_id=r['motion_id'],family=r['family'],weight=choice['weight'],score=r['scores'][key(family,choice['weight'])]['lp10']['all']))
        folds.append(dict(test_actor=heldout,training_actors=train,choices=choices))
    ranks={f:rank_records(oof[f]) for f in FAMILIES}
    family=min(FAMILIES,key=lambda f:(*ordering(ranks[f]),FAMILIES.index(f)))
    final,grid=select_weight(rows,family,list(ACTORS))
    finite_winner=ranks[family]['normalized_error'] is not None
    all_configs={key(f,w):rank_records([dict(actor_id=r['actor_id'],original_group=r['original_group'],family=r['family'],
        score=r['scores'][key(f,w)]['lp10']['all']) for r in rows]) for f,w in GRID}
    result=dict(folds=folds,out_of_fold_family_ranking=ranks,out_of_fold_rows=oof,all_fixed_configurations=all_configs,
        recommended_family=family if finite_winner else None,final_development_weight=final['weight'] if finite_winner else None,
        final_development_grid=grid,deterministic_rank_first=dict(family=family,weight=final['weight'],finite=finite_winner),
        finite_rank_families=[f for f in FAMILIES if ranks[f]['normalized_error'] is not None],
        all_five_families_finite=all(ranks[f]['normalized_error'] is not None for f in FAMILIES),
        finite_error_ranking_identifiable=any(ranks[f]['normalized_error'] is not None for f in FAMILIES),
        structural_fallback_if_all_errors_undefined=True,
        qualification_claim=False,test_fold_weight_tuning=False,
        selection_status='candidate_pending_user_review' if finite_winner else 'no_finite_official_winner_no_candidate',
        strict_record_pass_includes_full_event_coverage=True,undefined_predicted_COP_or_solver_failure_rank_as_infinite_error=True,
        selected_trial_count=len(rows),**FLAGS)
    write(OUT/'cross_validation.json',result)
    print('Official finite winner',result['recommended_family'],result['final_development_weight'],'OOF',ranks,flush=True)


if __name__=='__main__':main()
