from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.force_compatibility import bound


def test_exact_net_balance_can_require_each_foot_to_miss_accuracy_target():
    measured=np.zeros((10,2,3));required=np.tile([0.,300.,0.],(10,1))
    b=bound(required,measured,1000.,[.1,.1])
    assert b['minimum_reference_force_residual_bw_if_all_contact_force_limits_pass']==pytest.approx(.1)
    assert b['minimum_largest_contact_force_error_bw_if_reference_residual_zero']==pytest.approx(.15)


def test_force_accuracy_with_nonzero_reference_residual_remains_possible():
    measured=np.tile([[0.,400.,0.],[0.,400.,0.]],(10,1,1));required=np.tile([0.,810.,0.],(10,1))
    assert bound(required,measured,1000.,[.1,.1])['minimum_reference_force_residual_bw_if_all_contact_force_limits_pass']==0.
    measured[0,0,0]=np.nan
    with pytest.raises(ValueError):bound(required,measured,1000.,[.1,.1])
