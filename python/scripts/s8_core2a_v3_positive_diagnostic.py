"""User-authorized positive-demand subset; never changes the official CV."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import FAMILIES,GRID,key
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score,rank_records
from s8_core2a_v3_predict import load_array
from s8_core2a_v3_cv import select_weight,ordering


if __name__=='__main__':
    install_guard();write(OUT/'diagnostic_addendum_freeze.json',dict(protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_v3_diagnostic_addendum.json')))
    reg=read(OUT/'registration.json');official_ref=asset(OUT/'cross_validation.json');official=read(official_ref)
    rows=[];coverage=[]
    for source in reg['records']:
        actor=source['actor_id'];require_actor(actor)
        if source['motion_id'] not in reg['prediction_motions']:continue
        z=load_array(actor,source['native_arrays']);p=OUT/actor.replace('/','__')/'prediction'/source['motion_id']/'result.json'
        result=read(p);pred=load_array(actor,result['arrays']);mass,height=ANTHRO[actor]
        mask=z['eligible']&(z['required_lp10'][:,1]>0);scores={}
        for family,weight in GRID:
            name=key(family,weight)
            scores[name]={'lp10':{'all':score(pred[name+'_lp10'],z['gold_lp10'],z['time'],mask,mass,height,result['events'])}}
        rows.append(dict(actor_id=actor,original_group=source['original_group'],motion_id=source['motion_id'],family=source['family'],scores=scores))
        coverage.append(dict(actor_id=actor,motion_id=source['motion_id'],family=source['family'],official_frames=int(z['eligible'].sum()),
            diagnostic_positive_frames=int(mask.sum()),excluded_nonpositive_frames=int(np.sum(z['eligible']&~mask)),source=source['native_arrays'],prediction=asset(p)))
    score_ref=write(OUT/'positive_demand_scores.json',dict(rows=rows,coverage=coverage,official_scoring_changed=False,prediction_reruns=0))
    modes={}
    for mode in ('official_fold_weights','diagnostic_nested_weights'):
        oof={f:[] for f in FAMILIES};folds=[]
        for fold in official['folds']:
            held=fold['test_actor'];train=[a for a in ACTORS if a!=held];choices={}
            for family in FAMILIES:
                if mode=='official_fold_weights':
                    weight=fold['choices'][family]['selected_weight'];choices[family]=dict(selected_weight=weight)
                else:
                    selected,grid=select_weight(rows,family,train);weight=selected['weight']
                    choices[family]=dict(selected_weight=weight,training_grid=grid)
                for r in rows:
                    if r['actor_id']==held:oof[family].append(dict(actor_id=held,original_group=r['original_group'],
                        family=r['family'],motion_id=r['motion_id'],weight=weight,score=r['scores'][key(family,weight)]['lp10']['all']))
            folds.append(dict(test_actor=held,training_actors=train,choices=choices))
        ranks={family:rank_records(oof[family]) for family in FAMILIES}
        ordered=sorted(FAMILIES,key=lambda f:(*ordering(ranks[f]),FAMILIES.index(f)))
        modes[mode]=dict(folds=folds,family_scores=ranks,rank_order=ordered,
            all_five_finite=all(ranks[f]['normalized_error'] is not None for f in FAMILIES),
            missing_COP={f:sum(foot['undefined_predicted_cop'] for r in oof[f] for foot in r['score']['per_foot']) for f in FAMILIES})
    verify(official_ref)
    result=dict(schema='s8-core2a-v3-positive-demand-diagnostic',diagnostic_only=True,official_CV=official_ref,scores=score_ref,
        authorization='User approved a read-only required_lp10_y>0 diagnostic subset while retaining official zero-demand safety and infinite-COP rules; no candidate or winner downstream without a finite official winner.',
        definition='eligible & (required_lp10_y > 0); exclude ALL nonpositive-demand frames, not only loaded-reference conflicts; no interpolation or altered prediction',
        coverage=coverage,official_frames=sum(r['official_frames'] for r in coverage),
        diagnostic_frames=sum(r['diagnostic_positive_frames'] for r in coverage),excluded_frames=sum(r['excluded_nonpositive_frames'] for r in coverage),
        modes=modes,prediction_reruns=0,official_rules_changed=False,qualification_claim=False,external_lock=True,**FLAGS)
    write(OUT/'positive_demand_diagnostic.json',result)
    print('DIAGNOSTIC ONLY',result['diagnostic_frames'],'/',result['official_frames'],
        {mode:{f:r['normalized_error'] for f,r in m['family_scores'].items()} for mode,m in modes.items()},flush=True)
