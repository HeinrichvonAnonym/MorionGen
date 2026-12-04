import numpy as np
import pytest
from motiogen.evalkit.alignment.optical_pig_review_report import paired_mask_metrics


def test_removing_an_outlier_cannot_be_counted_as_same_denominator_solver_gain():
    before=np.array([[.01,.1,.02]]);after=np.array([[.005,.2,.01]])
    old=np.ones((1,3),bool);new=np.array([[True,False,True]])
    r=paired_mask_metrics(before,after,old,new)
    assert r['old_denominator']==3 and r['common_retained_denominator']==2 and r['removed_denominator']==1
    assert r['original_old_points']['after']['max_m']>r['original_old_points']['before']['max_m']
    assert r['common_retained_points']['after']['max_m']<r['common_retained_points']['before']['max_m']


def test_original_masked_audit_or_restoring_missing_points_is_rejected():
    before=np.array([[.01,np.nan]]);old=np.array([[True,False]])
    with pytest.raises(ValueError):paired_mask_metrics(before,before,old,np.ones((1,2),bool))
    with pytest.raises(ValueError):paired_mask_metrics(before,np.array([[np.nan,np.nan]]),old,np.zeros((1,2),bool))
