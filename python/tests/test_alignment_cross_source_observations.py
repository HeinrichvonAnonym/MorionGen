import numpy as np
import pytest
from motiogen.evalkit.alignment.cross_source_observations import sampled_native,local_observations,balanced_sites,evaluate_sites,named_points


def test_source_column_permutation_is_named_without_repairing_ambiguity():
    p=np.arange(18).reshape(2,3,3)
    np.testing.assert_array_equal(named_points(p[:,[2,0,1]],['C','A','B'],['A','B','C']),p)
    with pytest.raises(ValueError):named_points(p,['A','A','C'],['A','B','C'])
    with pytest.raises(ValueError):named_points(p,['A','B','D'],['A','B','C'])


def test_actual_clock_interpolation_preserves_overlap_without_offset_search():
    times=np.array([1000000,1000004,1000009,1000014],dtype=np.int64)
    q=np.tile([1.,0,0,0],(4,1,1));p=np.zeros((4,1,3));p[:,0,0]=[0,4,9,14]
    r,x,keep=sampled_native(times,q,p,np.array([999.99,1000.002,1000.007,1000.02]))
    np.testing.assert_array_equal(keep,[False,True,True,False]);np.testing.assert_allclose(x[:,0,0],[2,7],atol=1e-9)


def test_fixed_local_sites_use_equal_actions_and_holdout_detects_drift():
    r=np.tile(np.eye(3),(10,1,1,1));origin=np.zeros((10,1,3));p=np.tile([[[.1,.2,.3]]],(10,1,1))
    local,valid=local_observations(p,r,origin,[0],np.ones(10,bool))
    fixed,counts=balanced_sites([(local,valid),(local[:1]+.002,valid[:1])])
    np.testing.assert_allclose(fixed,[[.101,.201,.301]])
    good=evaluate_sites(np.tile(fixed,(10,1,1)),valid,fixed)[0]
    assert good['distance_quantiles_m'][-1]==0
    bad=evaluate_sites(np.tile(fixed,(10,1,1))+.01,valid,fixed)[0]
    assert bad['distance_quantiles_m'][-1]>.01
    with pytest.raises(ValueError):balanced_sites([(local,np.zeros_like(valid)),(local,valid)])
