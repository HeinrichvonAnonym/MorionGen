"""V2 analytic gravity, rate normalization, pre-cone filtering and access gates."""
import os,subprocess,sys
import numpy as np
import pytest
from motiogen.evalkit.alignment.core.s8_core2a_v2_predict import GRID,solve,temporal_factor,predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass


def fixture(n=1,dt=.004,single=False):
    mass=70.;height=1.7;bw=mass*9.80665
    poly=np.array([[[-.1,0,-.05],[.1,0,-.05],[.1,0,.05],[-.1,0,.05]],
                   [[-.1,0,-.05],[.1,0,-.05],[.1,0,.05],[-.1,0,.05]]])
    z=dict(time=np.arange(n)*dt,required=np.tile([0,bw,0,0,0,0],(n,1)),COM=np.tile([0,1,0],(n,1)),
        polygons=np.tile(poly,(n,1,1,1)),optical_contact=np.tile([True,not single],(n,1)),
        optical_valid=np.ones(n,bool),evaluation_support=np.ones(n,bool),
        joint_moments=np.zeros((n,3,3)),joint_points=np.tile([[0,.9,0],[0,.5,0],[0,.1,0]],(n,1,1)),
        foot_subtree=np.ones((3,2),bool))
    return z,mass,height


@pytest.mark.parametrize('family,weight',GRID)
@pytest.mark.parametrize('single',[False,True])
def test_every_configuration_preserves_one_BW_static_balance(family,weight,single):
    z,m,h=fixture(12,single=single);out,diag=predict_arrays(z,m,h,[(family,weight)]);w=out[key(family,weight)]
    vertical=w[:,:,1].sum(1)/(m*9.80665);residual=np.linalg.norm(w[:,:,:3].sum(1)-z['required'][:,:3],axis=1)/(m*9.80665)
    assert np.all((vertical>=.985)&(vertical<=1.015))
    assert residual.max()<.015
    assert audit(w,z['polygons'],z['optical_contact'],z['evaluation_support'])['numerical_zero_at_1e_9']
    assert diag['failure_counts'][key(family,weight)]==0 and diag['output_filter_passes']==0


@pytest.mark.parametrize('weight',[1e-4,1e-3,1e-2])
def test_temporal_physical_derivative_penalty_is_sampling_step_independent(weight):
    velocity=np.array([.1,-.2,.3]);values=[np.linalg.norm(temporal_factor(weight,dt)*velocity*dt)**2 for dt in (.002,.004,.008,.02)]
    np.testing.assert_allclose(values,weight*.02**2*(velocity@velocity),rtol=1e-14)
    assert temporal_factor(weight,.004)**2<=.25+1e-15


@pytest.mark.parametrize('family',['minimum_contact_wrench_temporal','minimum_joint_moment_temporal'])
def test_causal_solver_rate_comparison_has_no_previous_lock(family):
    outputs=[]
    for dt in (.004,.008):
        z,m,h=fixture(round(1/dt)+1,dt);z['required'][:,1]*=1+.05*np.sin(2*np.pi*z['time'])
        out,_=predict_arrays(z,m,h,[(family,.01)])
        f=out[key(family,.01)][:,:,1].sum(1)/(m*9.80665)
        assert np.ptp(f)>.095
        outputs.append((z['time'],f))
    np.testing.assert_allclose(outputs[0][1][::2],outputs[1][1],atol=.001,rtol=0)


def test_required_and_joint_demand_share_operator_without_unknown_bridge():
    z,m,h=fixture(121);z['eligible']=np.ones(121,bool);z['eligible'][50:70]=False
    z['required'][:,0]=np.sin(np.arange(121)*1.3);z['joint_moments'][:,:,0]=z['required'][:,0,None]
    z['required_lp10']=lowpass(z['required'],z['eligible'],10)[0]
    before=inputs(z);z['required'][70:]*=100;z['joint_moments'][70:]*=100
    z['required_lp10']=lowpass(z['required'],z['eligible'],10)[0];after=inputs(z)
    np.testing.assert_allclose(before['required'][:50],after['required'][:50])
    np.testing.assert_allclose(before['joint_moments'][:50,:,0],before['required'][:50,0,None]*np.ones((1,3)))
    assert np.isnan(after['joint_moments'][50:70]).all()


def test_no_rectification_bias_or_postfilter_constraint_violation():
    z,m,h=fixture(501);bw=m*9.80665
    z['required'][:,1]=bw*(1+2*np.sin(2*np.pi*70*z['time']))
    z['eligible']=z.pop('evaluation_support');z['required_lp10']=lowpass(z['required'],z['eligible'],10)[0]
    out,diag=predict_arrays(inputs(z),m,h,[('physics',0.)]);w=out['physics_0']
    assert abs(w[50:-50,:,1].sum(1).mean()/bw-1)<.001
    assert audit(w,z['polygons'],z['optical_contact'],z['eligible'])['numerical_zero_at_1e_9']
    assert diag['output_filter_passes']==0


def test_prediction_rejects_gold_and_large_unregistered_prior():
    z,m,h=fixture();z['gold_lp10']=z['required']
    with pytest.raises(ValueError,match='nonwhitelisted'):predict_arrays(z,m,h)
    z.pop('gold_lp10')
    with pytest.raises(ValueError,match='unregistered'):
        solve(z['required'][0],z['COM'][0],z['polygons'][0],z['optical_contact'][0],z['joint_moments'][0],z['joint_points'][0],z['foot_subtree'],m,h,'minimum_contact_wrench',1.)


@pytest.mark.parametrize('path',['/synthetic/s003/x','/synthetic/s005/x','/synthetic/s007/x','/synthetic/andy/541/x',
    '/synthetic/Television_AssemblyPackaging/S01/x','/synthetic/opencap/x','/synthetic/grouvel/x','/synthetic/laas/x',
    '/synthetic/grand_challenge/x','/synthetic/orthoload/x'])
def test_v2_runtime_rejects_external_and_sealed_before_probe(path):
    code='''
import os
from motiogen.evalkit.alignment.s8_core2a_v2_access import install_guard
install_guard()
for fn in (open,os.stat,os.listdir,os.scandir,os.readlink):
 try:fn(%r)
 except PermissionError:pass
 else:raise AssertionError('not denied')
''' % path
    r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert r.returncode==0,r.stderr


def test_v2_vertical_transform_preserves_com_wrench_and_original_inputs():
    from s8_core2a_v2_propagation import transform
    z,m,h=fixture(3);z['required'][:,0]=10.;z['required'][:,3:]=[2.,3.,4.]
    old={k:v.copy() for k,v in z.items()};heights=np.array([[.01,.04],[.02,.03],[.03,.04]])
    moved=transform(z,heights,.02)
    np.testing.assert_array_equal(moved['required'][:,:3],z['required'][:,:3])
    np.testing.assert_allclose(moved['required'][:,3:]-np.cross(moved['COM'],moved['required'][:,:3]),
        z['required'][:,3:]-np.cross(z['COM'],z['required'][:,:3]),atol=1e-12)
    assert not moved['optical_contact'].any()
    for k in old:np.testing.assert_array_equal(z[k],old[k])


def test_cached_demand_projection_keeps_native_breaks_and_unknown_gaps():
    from s8_core2a_v2_propagation import projected
    z=dict(time=np.arange(7)*.05,source_break=np.array([False,False,True,False,False,False,False]))
    values=np.arange(7.)[:,None];values[4]=np.nan
    t=np.arange(13)*.025;r=projected(z,values,t)
    assert np.isnan(r[3]).all()  # Explicit source break, not extrapolated.
    assert np.isnan(r[7:10]).all()  # Unknown sample and both neighbouring intervals.
    np.testing.assert_allclose(r[[0,1,2],0],[0,.5,1])
