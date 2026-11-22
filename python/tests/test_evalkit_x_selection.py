"""Scientific selection order, subject isolation and failure denominator checks."""
import copy
from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.registry import grid
from motiogen.evalkit.x.selection import rank,subject_cv


def fixtures():
    rows=[dict(segment_id=f'{s}:{action}',original_id=f'{s}:{action}',subject=s,dataset='han',
        action=action,condition='known',eligibility='eligible',reason='source evidence')
        for s in ['s1','s2','s3'] for action in ['walk','squat']]
    candidates=[dict(c,results={r['segment_id']:dict(pass_numerical=False,metrics=[dict(value=2.,limit=1.,status='failed')]) for r in rows}) for c in grid()]
    return rows,candidates


def set_results(candidates,name,rows,passes,error):
    c=next(c for c in candidates if c['id']==name)
    for row in rows:c['results'][row['segment_id']]=dict(pass_numerical=passes(row),metrics=[dict(value=error,limit=1.,status='passed' if passes(row) else 'failed')])


def test_qualifying_simpler_prior_wins_and_registry_cannot_be_edited():
    rows,candidates=fixtures()
    set_results(candidates,'minimum_contact_wrench@0.1',rows,lambda r:True,.7)
    set_results(candidates,'minimum_joint_moment@0.1',rows,lambda r:True,.1)
    # Arbitrary caller complexity fields cannot override registered structure.
    next(c for c in candidates if c['id']=='minimum_joint_moment@0.1')['complexity']=-100
    assert rank(rows,candidates)['selected']=='minimum_contact_wrench@0.1'
    with pytest.raises(ValueError,match='complete registered'):rank(rows,candidates[:-1])


def test_worst_action_failure_precedes_mean_normalized_error():
    rows,candidates=fixtures()
    set_results(candidates,'minimum_contact_wrench@0.1',rows,lambda r:r['subject']!='s3',.8)
    set_results(candidates,'minimum_joint_moment@0.1',rows,lambda r:r['action']=='walk',.01)
    result=rank(rows,candidates)
    assert result['selected'] is None and result['provisional_best']=='minimum_contact_wrench@0.1'


def test_held_out_subject_cannot_change_its_training_fold_selection():
    rows,candidates=fixtures()
    set_results(candidates,'minimum_contact_wrench@0.1',rows,lambda r:True,.7)
    before=subject_cv(rows,candidates)['folds'][-1]['selection']
    changed=copy.deepcopy(candidates)
    for candidate in changed:
        for row in rows:
            if row['subject']=='s3':candidate['results'][row['segment_id']]=dict(pass_numerical=True,metrics=[dict(value=0.,limit=1.,status='passed')])
    after=subject_cv(rows,changed)['folds'][-1]['selection']
    assert before==after


def test_missing_reference_failures_remain_qualified_denominator(tmp_path):
    from motiogen.evalkit.x.han_development import run
    from motiogen.evalkit.x.common import save_json
    rows,_=fixtures()
    # All these source-qualified records lack a reference, never a reason to
    # remove them from their action denominator or drop a failed candidate.
    inventory=tmp_path/'inventory.json';save_json(inventory,dict(status='registered_before_prediction',inventory=rows))
    result=run(inventory,tmp_path/'development')
    assert result['method'] is None
    selection=result['cv']['full_development_selection']
    assert len(selection['ranking'])==13
    assert len(result['groups'])==2 and result['groups_are_provisional']
    assert all(g['eligible_original_records']==3 and g['passed_original_records']==0 for g in selection['ranking'][0]['groups'])
