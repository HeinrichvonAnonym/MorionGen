"""Optical root CV: rigid-frame invariance, holdout isolation and honest limits."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.root_trajectory import rigid_fit,correlation_time,smooth_points,fit_optical,CONFIG
from motiogen.evalkit.x.temporal_optics import rigid_rotations


def fixture(coherent=False):
    rng=np.random.default_rng(51);local=rng.normal(size=(6,3))*.1
    times=np.arange(101)*.004;st=np.arange(100)*.004
    r=Rotation.from_rotvec(np.c_[.2*np.sin(times*3),times*.1,np.zeros(len(times))]).as_matrix()
    p=np.c_[.1*np.sin(4*times),np.ones(len(times)),np.zeros(len(times))]
    if coherent:p[:,1]+=.005*np.sin(2*np.pi*45*times)
    observed=np.einsum('tij,mj->tmi',r,local)+p[:,None]
    if not coherent:observed+=rng.normal(scale=.0004,size=observed.shape)
    static=np.tile(local,(len(st),1,1))+rng.normal(scale=.0001,size=(len(st),len(local),3))
    cfg=json.loads(CONFIG.read_text());cfg['tau_correlation_multipliers']=[0.,.25,1.,2.]
    return local,observed,times,static,st,cfg


def test_batch_rigid_fit_matches_existing_kabsch_and_recovers_translation():
    local,observed,times,_,_,_=fixture()
    r,p,pred=rigid_fit(local,observed);old,valid,_=rigid_rotations(local,observed)
    assert valid.all();np.testing.assert_allclose(r,old,atol=1e-13)
    np.testing.assert_allclose(pred,np.einsum('tij,mj->tmi',r,local)+p[:,None],atol=1e-15)
    assert np.all(np.linalg.det(r)>1-1e-12)


def test_spline_operator_is_rigid_world_frame_equivariant_and_tau_zero_is_exact():
    _,points,times,_,_,_=fixture();r=Rotation.from_rotvec([.5,-.6,.2]).as_matrix();shift=np.array([2.,-3.,4.])
    a=smooth_points(times,points,.02);b=smooth_points(times,points@r.T+shift,.02)
    np.testing.assert_allclose(b,a@r.T+shift,atol=2e-10)
    assert np.array_equal(smooth_points(times,points,0.),points)


def test_spline_uses_physical_quadrature_and_preserves_timestamp_origin():
    def signal(t):return np.c_[.1*np.sin(4*t)+.002*np.sin(40*t),.03*np.cos(3*t),.02*t][:,None]
    coarse=np.linspace(0,1,201);fine=np.linspace(0,1,401)
    a=smooth_points(coarse,signal(coarse),.025);b=smooth_points(fine,signal(fine),.025)[::2]
    np.testing.assert_allclose(a,b,atol=3e-5,rtol=0)
    shifted=smooth_points(coarse+100,signal(coarse),.025)
    np.testing.assert_allclose(shifted,a,atol=1e-9,rtol=0)


def test_whole_marker_holdout_cannot_use_that_markers_dynamic_values_for_fit_budget():
    local,points,times,static,st,cfg=fixture();a,_=fit_optical(local,points,times,static,st,cfg)
    altered=points.copy();altered[:,0]+=.03*np.c_[np.sin(times*30),np.cos(times*20),np.sin(times*10)]
    b,_=fit_optical(local,altered,times,static,st,cfg)
    for x,y in zip(a['candidates'],b['candidates']):
        first,other=x['folds'][0],y['folds'][0]
        assert first['training_discrepancy_coordinate_rms_m']==pytest.approx(other['training_discrepancy_coordinate_rms_m'],abs=1e-14)
        assert first['root_marker_change_coordinate_rms_m']==pytest.approx(other['root_marker_change_coordinate_rms_m'],abs=1e-14)
        assert first['held_vector_rmse_m']!=pytest.approx(other['held_vector_rmse_m'])


def test_optical_CV_and_budget_are_invariant_to_fixed_lab_frame():
    local,points,times,static,st,cfg=fixture();r=Rotation.from_rotvec([.3,.2,-.7]).as_matrix();shift=np.array([2.,1.,-1.])
    a,aa=fit_optical(local,points,times,static,st,cfg);b,bb=fit_optical(local,points@r.T+shift,times,static@r.T+shift,st,cfg)
    assert a['selected_tau_s']==pytest.approx(b['selected_tau_s'],abs=1e-12)
    np.testing.assert_allclose(bb['origins'],aa['origins']@r.T+shift,atol=2e-10)
    np.testing.assert_allclose(bb['rotations'],r@aa['rotations'],atol=2e-10)


def test_coherent_rigid_artifact_cannot_be_identified_by_spatial_holdout():
    local,points,times,static,st,cfg=fixture(coherent=True)
    report,arrays=fit_optical(local,points,times,static,st,cfg)
    assert report['selected_tau_s']==0. and not report['coherent_error_identifiable']
    assert report['selected_held_marker_vector_rmse_m']<1e-12
    assert np.array_equal(arrays['smoothed_points'],points)


def test_missing_and_degenerate_root_evidence_do_not_get_filled_or_silently_fit():
    local,points,times,static,st,cfg=fixture();points[10,0]=np.nan
    with pytest.raises(ValueError,match='observed'):fit_optical(local,points,times,static,st,cfg)
    with pytest.raises(ValueError,match='Unobservable'):rigid_fit(np.c_[np.arange(5),np.zeros((5,2))],np.tile(np.c_[np.arange(5),np.zeros((5,2))],(10,1,1)))
    with pytest.raises(ValueError,match='variation'):correlation_time(np.zeros((100,6,3)),st)
