"""Complete and censored landing candidates share one fixed reference clock."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.landing_audit import candidates


def test_same_reference_minimum_remains_censored_when_measurement_ends_early():
    t=np.linspace(0,1,251);h=(t-.6)**2;force=np.tile([100.,100.],(251,1));force[25:75]=0
    complete,_=candidates(t,h,t,force,20.)
    censored,_=candidates(t,h,t[:126],force[:126],20.)
    a,b=complete[0],censored[0]
    assert a['COM_minimum_candidate_time_s']==b['COM_minimum_candidate_time_s']
    assert a['status']=='candidate_within_measurement_window'
    assert b['status']=='measurement_window_censored'
    assert a['formal_complete'] is None and b['formal_complete'] is None


def test_flight_until_boundary_cannot_create_a_landing():
    t=np.linspace(0,1,251);rows,_=candidates(t,(t-.6)**2,t,np.zeros((251,2)),20.)
    assert rows[0]['status']=='touchdown_not_observed'
    assert rows[0]['flight_left_censored']
    assert 'touchdown_time_s' not in rows[0]


def test_no_minimum_before_renewed_flight_does_not_use_later_rebound():
    t=np.linspace(0,1,251);force=np.tile([100.,100.],(251,1));force[25:75]=0;force[100:175]=0
    rows,_=candidates(t,(t-.6)**2,t,force,20.)
    assert rows[0]['status']=='no_COM_minimum_candidate'


def test_missing_measured_channel_cannot_be_silently_zeroed():
    t=np.linspace(0,1,251);force=np.ones((251,2));force[5,1]=np.nan
    with pytest.raises(ValueError):candidates(t,t,t,force,20.)
