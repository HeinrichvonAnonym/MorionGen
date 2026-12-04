"""Small source-only policy/measurement tests; never open an actor payload."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from osim_s6_outlier_forensics import source_edges,source_cut_reasons,segmented_derivatives,scoped,distribution


def record(n=5):
    return dict(time=np.arange(n)*.01,frames=np.broadcast_to(np.eye(4),(n,15,4,4)).copy(),
        position_valid=np.ones((n,15),bool),rotation_valid=np.ones((n,15),bool))


@pytest.mark.parametrize('actor',['bvh/Television_AssemblyPackaging/S01','andy/541','andy/5535','andy/9266','andy/9875','andy/5124','andy/909','andy/2193','andy/8524','unknown'])
def test_scope_rejects_before_path_or_payload(actor):
    with pytest.raises(PermissionError):scoped(actor)


def test_signed_euler_wrap_is_not_a_physical_rotation_jump():
    s=record();s['frames'][:,0,:3,:3]=Rotation.from_euler('y',np.array([179,-179,-177,-175,-173])[:,None],degrees=True).as_matrix()
    e=source_edges(s);np.testing.assert_allclose(e['body_step_deg'][:,0],2);assert not source_cut_reasons(e)['cut'].any()


def test_missing_endpoint_never_becomes_zero_velocity_or_a_fake_root_teleport():
    s=record();s['position_valid'][1:3,0]=False;s['rotation_valid'][1:3,0]=False;s['frames'][1:3,0,:3,3]=1e6
    e=source_edges(s);r=source_cut_reasons(e);assert np.isnan(e['root_speed_m_s'][:3]).all()
    assert not r['large_root_step'].any();assert r['mask_change'].tolist()==[True,False,True,False]


def test_large_step_requires_absolute_and_rate_conditions():
    s=record();s['frames'][1:,0,0,3]=1.;assert source_cut_reasons(source_edges(s))['large_root_step'][0]
    s['time']=np.arange(5);assert not source_cut_reasons(source_edges(s))['large_root_step'].any()


def test_fast_single_limb_is_not_a_coherent_whole_body_reset():
    s=record();s['frames'][1:,4,:3,:3]=Rotation.from_euler('x',120,degrees=True).as_matrix()
    assert not source_cut_reasons(source_edges(s))['cut'].any()
    s['frames'][1:,5:7,:3,:3]=s['frames'][1:,4:5,:3,:3]
    assert source_cut_reasons(source_edges(s))['coherent_large_body_step'][0]


def test_draft_is_causal_and_has_no_output_residual_input():
    s=record();old=source_cut_reasons(source_edges(s))['cut'];s['frames'][3:,:3,:3,3]=1000
    new=source_cut_reasons(source_edges(s))['cut'];np.testing.assert_array_equal(old[:2],new[:2])


@pytest.mark.parametrize('times',[[0,0,.1],[0,-.1,.2],[0,float('nan'),.2]])
def test_bad_clock_rejected(times):
    s=record(3);s['time']=np.array(times)
    with pytest.raises(ValueError):source_edges(s)


def test_segment_derivatives_preserve_rows_and_never_cross_a_cut():
    t=np.arange(8)*.01;q=t[:,None].copy();q[4:]+=1000;cut=np.zeros(7,bool);cut[3]=True
    d,dd,labels=segmented_derivatives(q,t,cut,np.ones(8,bool))
    assert len(d)==8;np.testing.assert_allclose(d,1,atol=1e-10);np.testing.assert_allclose(dd,0,atol=1e-8)
    assert labels.tolist()==[0,0,0,0,1,1,1,1]


def test_short_or_unobserved_segments_are_undefined_not_zero():
    s=record(6);q=np.ones((6,2));obs=np.array([True,True,False,True,True,True]);cut=np.zeros(5,bool)
    d,dd,_=segmented_derivatives(q,s['time'],cut,obs);assert np.isnan(d[:3]).all() and np.isnan(dd[:3]).all()
    assert np.isfinite(dd[3:]).all();assert distribution([np.nan])['n']==0
