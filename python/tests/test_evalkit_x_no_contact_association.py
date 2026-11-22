"""Known absence may disambiguate a plate, unknown never becomes zero GT."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.han_no_contact import associations_with_air,native_body_layer
from motiogen.evalkit.x.wrench import WrenchSeries


def test_one_clear_air_foot_and_one_measured_foot_on_same_projected_plate_is_not_force_splitting():
    contained=np.zeros((1,2,3),bool);contained[0,:,0]=True
    activity=np.array([[True,False,False]])
    hints=dict(foot_l=[1],foot_r=[1])
    result,old,conflict=associations_with_air(contained,activity,hints,np.array([[True,False]]))
    np.testing.assert_array_equal(old,[[-1,-1]]);np.testing.assert_array_equal(result,[[-2,0]]);assert not conflict.any()
    result,_,_=associations_with_air(contained,activity,hints,np.zeros((1,2),bool))
    np.testing.assert_array_equal(result,[[-1,-1]])


def test_unknown_off_plate_foot_is_not_zero_and_unexplained_sensor_activity_is_retained():
    contained=np.zeros((1,2,3),bool);contained[0,1,1]=True;hints=dict(foot_l=[1],foot_r=[2])
    result,_,_=associations_with_air(contained,np.array([[False,True,False]]),hints,np.zeros((1,2),bool))
    np.testing.assert_array_equal(result,[[-1,-1]])
    result,_,conflict=associations_with_air(contained,np.array([[False,True,True]]),hints,np.array([[True,False]]))
    np.testing.assert_array_equal(result,[[-1,-1]]);assert conflict.all()


def test_existing_independent_measurements_are_never_replaced_by_zero_and_optical_conflict_is_visible():
    contained=np.zeros((1,2,2),bool);contained[0,0,0]=True;contained[0,1,1]=True
    result,old,conflict=associations_with_air(contained,np.ones((1,2),bool),dict(foot_l=[1],foot_r=[2]),np.ones((1,2),bool))
    np.testing.assert_array_equal(result,old);np.testing.assert_array_equal(result,[[0,1]]);assert conflict.all()


def native_fixture():
    t=np.arange(40)/2000;f=np.zeros((40,2,3));f[:,1,1]=300.;p=np.zeros_like(f);p[:,1,0]=.2
    contacts=[dict(id=str(i),body='unassigned',kind='unassigned_plate',support='floor',assignment_evidence='analytical fixture')for i in range(2)]
    raw=WrenchSeries(t,f,np.zeros_like(f),p,np.ones((40,2),bool),np.ones((40,2),bool),contacts,dict(source_sha256='fixture')).validate()
    return raw,t[::8]


def test_native_measured_moment_transport_and_zero_provenance_are_distinct_from_unknown():
    raw,t=native_fixture();codes=np.tile([-2,1],(len(t),1));absence=np.tile([True,False],(len(t),1))
    w,provenance,windows=native_body_layer(raw,t,codes,absence)
    np.testing.assert_array_equal(w.force[:33,0],0.);np.testing.assert_array_equal(w.moment[:33,1,2],60.)
    np.testing.assert_array_equal(provenance['source_code'][:33,0],-2);assert w.force_valid[:33].all()
    assert not w.force_valid[33:].any() and len(windows)==1
    # A genuinely unknown foot remains invalid even when its raw sensor is zero.
    absence[:]=False;codes[:,0]=-1;w,_,_=native_body_layer(raw,t,codes,absence)
    assert not w.force_valid[:,0].any() and np.isnan(w.force[:,0]).all()


def test_zero_survives_other_foot_unknown_but_sensor_missing_masks_never_become_measurements():
    raw,t=native_fixture();codes=np.full((len(t),2),-1);absence=np.tile([True,False],(len(t),1))
    w,_,_=native_body_layer(raw,t,codes,absence);assert w.force_valid[:33,0].all() and not w.force_valid[:,1].any()
    raw.force_valid[:,0]=False;codes=np.tile([0,1],(len(t),1));absence[:]=False
    w,_,_=native_body_layer(raw,t,codes,absence);assert not w.force_valid[:,0].any()
