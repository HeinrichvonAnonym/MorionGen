import numpy as np
from motiogen.evalkit.alignment.rigidity import (percentile_pair_witness,shortest_coverage_interval,
    allowable_fixed_distance,cross_action_fixed_distance)


def test_p95_rigid_pair_refutation_is_not_a_maximum_error_rule():
    values=np.r_[np.full(95,.2),np.full(5,.5)]
    assert percentile_pair_witness(values)['status']=='not_refuted'
    changed=np.r_[np.full(50,.2),np.full(50,.25)]
    witness=percentile_pair_witness(changed)
    assert witness['status']=='refuted'
    assert np.isclose(witness['any_fixed_shape_endpoint_bound_lower_m'],.0125)
    assert not witness['source_exclusion']


def test_minimum_interval_is_not_a_central_percentile_range():
    values=np.r_[np.zeros(95),np.ones(5)]
    assert shortest_coverage_interval(values,.95)['width']==0
    assert shortest_coverage_interval([], .95) is None


def test_cross_action_change_fails_despite_each_action_being_perfectly_rigid():
    rows=[{'member':name,'witness':allowable_fixed_distance(np.full(100,length),[100,100])}
          for name,length in [('one',.10),('two',.14)]]
    assert all(r['witness']['status']=='not_refuted' for r in rows)
    result=cross_action_fixed_distance(rows)
    assert result['status']=='refuted' and not result['source_exclusion']
    assert result['common_fixed_distance_intervals_m']==[]
    rows[1]['witness']=allowable_fixed_distance(np.full(100,.103),[100,100])
    assert cross_action_fixed_distance(rows)['status']=='not_refuted'


def test_missing_reference_cannot_strengthen_distance_refutation():
    a=allowable_fixed_distance(np.r_[np.full(5,.1),np.full(5,.2)],[10,10])
    b=allowable_fixed_distance(np.r_[np.full(5,.1),np.full(5,.2)],[1000,10])
    assert a['status']=='refuted'
    assert b['status']=='insufficient_common_coverage' and b['intervals_m'] is None
    assert cross_action_fixed_distance([{'member':'one','witness':b}])['status']=='insufficient_observations'


def test_allowable_set_keeps_outlier_budget_and_all_disconnected_intervals():
    a=allowable_fixed_distance(np.r_[np.full(95,.2),np.full(5,1.)],[100,100])
    assert a['status']=='not_refuted'
    assert any(l<=.2<=r for l,r in a['intervals_m'])
    # Large marginal masks can leave two disjoint necessary sets. A central
    # quantile or a mean would lose feasible constants and create false proof.
    b=allowable_fixed_distance(np.r_[np.full(10,.2),np.full(10,.4)],[200,20])
    assert b['status']=='not_refuted' and len(b['intervals_m'])==2
