from copy import deepcopy
import numpy as np
import pytest
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.optical_pig_report import paired_errors, pair_distance_lower_bound


def test_comparison_excludes_only_registered_auxiliary_and_checks_raw_clock(tmp_path):
    a=tmp_path/'new.npz';b=tmp_path/'old.npz'
    np.savez(a,time=[1.,2.],marker_names=['A','B'],marker_residual_m=[[1.,2.],[np.nan,3.]])
    np.savez(b,time=[1.,2.],marker_names=['B','RBAK','A'],marker_residual_m=[[4.,99.,5.],[6.,99.,np.nan]])
    new={'member':'source','role':'development_validation','frames':2,'raw_source':{'identity':'same'},'states':asset(a)}
    old={**new,'states':asset(b)}
    x,y=paired_errors(new,old,['A','B'])
    np.testing.assert_allclose(y,[[5.,4.],[np.nan,6.]])
    wrong=deepcopy(old);wrong['raw_source']={'identity':'wrong'}
    with pytest.raises(ValueError,match='identity'):paired_errors(new,wrong,['A','B'])
    np.savez(b,time=[1.1,2.1],marker_names=['A','B'],marker_residual_m=[[5.,4.],[np.nan,6.]])
    old['states']=asset(b)
    with pytest.raises(ValueError,match='clock'):paired_errors(new,old,['A','B'])
    np.savez(b,time=[1.,2.],marker_names=['A','B'],marker_residual_m=[[5.,4.],[5.,6.]])
    old['states']=asset(b)
    with pytest.raises(ValueError,match='masks'):paired_errors(new,old,['A','B'])


def test_pair_distance_bound_cannot_exceed_observed_max_error():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(43);sites=rng.normal(size=(4,3))
    true=np.einsum('tij,mj->tmi',Rotation.random(20,random_state=rng).as_matrix(),sites)+rng.normal(size=(20,1,3))
    observed=true+rng.normal(0,.003,true.shape);observed[0]=np.nan
    bound=pair_distance_lower_bound(observed,sites)
    assert np.isnan(bound[0])
    assert np.all(bound[1:]<=np.max(np.linalg.norm(observed-true,axis=-1),axis=1)[1:]+1e-12)
    assert np.isnan(pair_distance_lower_bound(observed[:,:1],sites[:1])).all()
