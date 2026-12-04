"""Interior cone invariance, unchanged objectives, safety and fixed scoring."""
import numpy as np
import pytest
from test_s8_core2a_v2 import fixture
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import (
    GRID, key, solve, predict_arrays, offset_base, base_ray_coefficients, contact_cone)
from motiogen.evalkit.alignment.core.s8_core2a_v2_predict import predict_arrays as predict_v2
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score, rank_records


@pytest.mark.parametrize('family,weight',GRID)
@pytest.mark.parametrize('single',[False,True])
def test_every_configuration_preserves_one_BW_static_balance(family,weight,single):
    z,m,h=fixture(12,single=single);w=predict_arrays(z,m,h,[(family,weight)])[0][key(family,weight)]
    vertical=w[:,:,1].sum(1)/(m*9.80665)
    assert np.all((vertical>=.985)&(vertical<=1.015))
    assert np.max(np.linalg.norm(w[:,:,:3].sum(1)-z['required'][:,:3],axis=1))/(m*9.80665)<.015
    assert audit(w,z['polygons'],z['optical_contact'],z['evaluation_support'])['numerical_zero_at_1e_9']
    assert np.all(w[:,:,1][z['optical_contact']]>=.005*m*9.80665-1e-12)


@pytest.mark.parametrize('family,weight',GRID)
@pytest.mark.parametrize('condition',['no_contact','zero_vertical','negative_vertical'])
def test_airborne_and_nonpositive_demand_have_exact_zero_total_output(family,weight,condition):
    z,m,h=fixture(4);z['required'][:,[0,2,3,4,5]]=100
    if condition=='no_contact':z['optical_contact'][:]=False
    else:z['required'][:,1]=0 if condition=='zero_vertical' else -100
    out,diag=predict_arrays(z,m,h,[(family,weight)])
    np.testing.assert_array_equal(out[key(family,weight)],np.zeros((4,2,6)))
    assert diag['failure_counts'][key(family,weight)]==0


@pytest.mark.parametrize('rays',[4,8])
@pytest.mark.parametrize('single',[False,True])
@pytest.mark.parametrize('floor',[.001,.005,.01])
def test_affine_offset_of_nonnegative_rays_remains_in_original_cone(rays,single,floor):
    rng=np.random.default_rng(20261130);z,m,h=fixture(single=single)
    poly=z['polygons'][0]+np.array([.14,.2,-.23]);active=z['optical_contact'][0]
    # Include non-hull samples: the arithmetic mean is not the hull mean.
    poly=np.concatenate((poly,np.repeat(poly.mean(1)[:,None]+[.01,0,.01],3,axis=1)),axis=1)
    base=offset_base(z['required'][0],poly,active,m,floor)
    C=contact_cone(poly,active,h,.8,rays);scale=np.r_[np.full(3,m*9.80665),np.full(3,m*9.80665*h)]
    cbase=base_ray_coefficients(base,poly,active,m,.8,rays)
    assert np.all(cbase>=0)
    np.testing.assert_allclose((C@cbase).reshape(2,6)*scale,base,atol=1e-12,rtol=1e-12)
    w=np.stack([base+(C@rng.exponential(.01,C.shape[1])).reshape(2,6)*scale for _ in range(25)])
    check=audit(w,np.tile(poly,(len(w),1,1,1)),np.tile(active,(len(w),1)),np.ones(len(w),bool))
    assert check['numerical_zero_at_1e_9']


def test_base_uses_capped_demand_and_world_origin_cross_product():
    z,m,h=fixture();poly=z['polygons'][0]+[.2,.4,-.3]
    req=z['required'][0].copy();req[1]=1.
    b=offset_base(req,poly,z['optical_contact'][0],m)
    np.testing.assert_array_equal(b[:,1],[.125,.125])
    np.testing.assert_allclose(b[:,3:],np.cross(poly.mean(1)*[1,0,1],b[:,:3]))
    assert np.all(b[:,[0,2,4]]==0)


@pytest.mark.parametrize('family,weight',GRID)
def test_zero_floor_recovers_v2_on_positive_demand(family,weight):
    z,m,h=fixture(31);z['required'][:,1]*=1+.05*np.sin(np.arange(31)*.04)
    a=predict_arrays(z,m,h,[(family,weight)],f_floor=0)[0][key(family,weight)]
    b=predict_v2(z,m,h,[(family,weight)])[0][key(family,weight)]
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-12)


@pytest.mark.parametrize('family',['minimum_contact_wrench','minimum_contact_wrench_temporal'])
def test_prior_and_temporal_rhs_act_on_total_wrench(family):
    z,m,h=fixture(single=True);bw=m*9.80665;previous=np.zeros((2,6));previous[0,1]=.9*bw
    w,_=solve(z['required'][0],z['COM'][0],z['polygons'][0],z['optical_contact'][0],
        z['joint_moments'][0],z['joint_points'][0],z['foot_subtree'],m,h,family,.01,
        previous=previous,dt=.004,f_floor=.01)
    temporal=.25 if family.endswith('_temporal') else 0.
    expected=(1+temporal*.9)/(1+.01+temporal)
    assert abs(w[:,1].sum()/bw-expected)<1e-10


def test_feasible_dynamic_total_balance_is_preserved():
    z,m,h=fixture(251);bw=m*9.80665;t=z['time'];z['required'][:,1]*=1+.1*np.sin(2*np.pi*t)
    z['required'][:,0]=.02*bw*np.sin(2*np.pi*t)
    z['required'][:,3:]=np.cross(np.tile([.01,0,.01],(len(t),1)),z['required'][:,:3])
    w=predict_arrays(z,m,h,[('physics',0.)])[0]['physics_0']
    np.testing.assert_allclose(w.sum(1),z['required'],atol=1e-8,rtol=1e-11)
    assert audit(w,z['polygons'],z['optical_contact'],z['evaluation_support'])['numerical_zero_at_1e_9']


def test_missing_COP_infinite_penalty_and_strict_event_rule_are_unchanged():
    z,m,h=fixture(31);bw=m*9.80665
    gold=np.zeros((31,2,6));gold[:,:,1]=.5*bw
    bad=gold.copy();bad[:,0]=0
    missing=score(bad,gold,z['time'],z['evaluation_support'],m,h,[])
    assert missing['normalized_error'] is None and not missing['record_pass']
    w=predict_arrays(z,m,h,[('minimum_contact_wrench',.0001)])[0]['minimum_contact_wrench_0.0001']
    finite=score(w,gold,z['time'],z['evaluation_support'],m,h,[])
    assert finite['normalized_error'] is not None and not finite['record_pass']
    records=[dict(actor_id='han/s001',original_group='synthetic',family='static',score=missing)]
    assert rank_records(records)['normalized_error'] is None


def test_unknown_gap_remains_missing_and_does_not_carry_previous():
    z,m,h=fixture(21);z['evaluation_support'][7:12]=False;z['required'][12:,1]*=1.2
    out=predict_arrays(z,m,h,[('minimum_contact_wrench_temporal',.01)])[0]['minimum_contact_wrench_temporal_0.01']
    assert np.isnan(out[7:12]).all()
    single={k:(v[12:13] if getattr(v,'shape',())[0:1]==(21,) else v) for k,v in z.items()}
    fresh=predict_arrays(single,m,h,[('minimum_contact_wrench_temporal',.01)])[0]['minimum_contact_wrench_temporal_0.01']
    np.testing.assert_allclose(out[12],fresh[0],atol=1e-12)
