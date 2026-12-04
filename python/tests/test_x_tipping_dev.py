"""X-Tip native-domain, invariance and independent physical counterexamples."""
import json
from html.parser import HTMLParser
import numpy as np
import pytest
from x_tipping_access import ROOT, OUT, read, arrays, sealed, require_actor
from x_tipping_injection import inject, signed_distance, residuals
from x_tipping_review import render
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from test_s8_core2a_v2 import fixture

@pytest.fixture(scope='module')
def model():
    reg=read(OUT/'registration.json');m=reg['models'][0];r=reg['routes'][1]
    fk=TargetFK(m['model'],read(reg['contract']));z=arrays(r['actor_id'],r['q'])
    return fk,NativeDemand(m['model']['path'],m['names']),z['q'][::25]

@pytest.mark.parametrize('kind,value',[('ankle_forward',10),('ankle_forward',15),('ankle_forward',20),('ankle_lateral',10),('ankle_lateral',15)])
def test_closed_chain_native_feet_and_XML_domain(model,kind,value):
    fk,engine,q=model;new,diag=inject(fk,q,kind,value);ids=[fk.index[n] for n in fk.free]
    assert np.all(new[:,ids]>=fk.lo) and np.all(new[:,ids]<=fk.hi)
    assert diag['actual_deg']>0 and diag['actual_deg_min']<=value+.05
    assert diag['target_reached'] or diag['reason']=='legal_foot_priority_reachable_COM_axis_tilt'
    for a,b in zip(q,new):
        poses=[]
        for state in (a,b):
            engine.state_at(state,np.zeros(len(state)),0.)
            poses.append(np.array([engine.vec3(engine.bodies[n].getTransformInGround(engine.state).p()) for n in ('calcn_l','calcn_r','toes_l','toes_r')]))
        assert np.linalg.norm(poses[1]-poses[0],axis=1).max()<.001
    for n,c in fk.contract['coordinates'].items():
        if c['locked']:np.testing.assert_array_equal(new[:,fk.index[n]],c['default_value'])

@pytest.mark.parametrize('kind,value',[('lumbar_forward',20),('lumbar_forward',35),('lumbar_forward',45),('lumbar_lateral',15),('lumbar_lateral',25),('lumbar_lateral',35),('compression',1.5),('compression',2.)])
def test_zero_leg_displacement_and_single_coordinate_scope(model,kind,value):
    fk,engine,q=model;new,diag=inject(fk,q,kind,value);ids=[fk.index[n] for n in fk.free]
    np.testing.assert_array_equal(q[:,:22],new[:,:22]);assert np.all(new[:,ids]>=fk.lo) and np.all(new[:,ids]<=fk.hi)
    if kind=='compression':np.testing.assert_array_equal(q,new)
    else:assert np.count_nonzero(np.any(q!=new,axis=0))==1

@pytest.mark.parametrize('family,weight',[('legacy',0.),('minimum_joint_moment_temporal',.0001)])
def test_static_tipping_moment_and_COM_outside_monotonic_with_zero_constraint_violation(family,weight):
    # Analytic static counterexample, NOT a monotonicity assumption on motion data.
    scores=[];dist=[]
    for degrees in (10,15,20):
        z,m,h=fixture(8);z['COM']=z['COM'].astype(float);x=.2+np.sin(np.deg2rad(degrees));z['COM'][:]=[x,1.,0.]
        z['required'][:,3:]=np.cross(z['COM'],z['required'][:,:3])
        w=predict_arrays(z,m,h,[(family,weight)])[0][key(family,weight)]
        a=audit(w,z['polygons'],z['optical_contact'],z['evaluation_support'])
        assert a['numerical_zero_at_1e_9']
        scores.append(residuals(z['required'],w,z['COM'],m,h)['moment_com'].mean())
        dist.append(signed_distance(z['polygons'][0][:,:,[0,2]].reshape(-1,2),np.array([x,0.])))
    assert np.all(np.diff(scores)>0) and np.all(np.diff(dist)>0) and min(dist)>0

def test_world_and_COM_moment_transport_is_translation_invariant():
    req=np.array([[0.,100.,0.,0.,0.,20.]]);w=np.zeros((1,2,6));w[0,0]=[0,80,0,0,0,2];com=np.array([[.2,1.,0.]])
    a=residuals(req,w,com,70,1.7);delta=np.array([20.,5.,3.]);r=req.copy();r[:,3:]+=np.cross(delta,r[:,:3]);v=w.copy();v[:,:,3:]+=np.cross(delta,v[:,:,:3]);b=residuals(r,v,com+delta,70,1.7)
    np.testing.assert_allclose(a['moment_com'],b['moment_com'],atol=1e-14);assert a['moment_world']!=b['moment_world']

def test_offline_HTML_is_parseable_no_external_asset_no_NaN():
    html=render([dict(actor='synthetic',missing=np.nan,array=np.array([1.,np.inf]))]);p=HTMLParser();p.feed(html)
    payload=html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
    assert json.loads(payload)[0]['missing'] is None
    assert 'NaN' not in html and 'Infinity' not in html and 'src="http' not in html and 'fetch(' not in html
    assert 'getContext' in html and 'requestAnimationFrame' in html

@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007','andy/541','bvh/Television_AssemblyPackaging/Packaging/S01'])
def test_dev_actor_rejection_precedes_any_path(actor):
    with pytest.raises(PermissionError):require_actor(actor)
    assert sealed('/synthetic/'+actor+'/payload.npz')

def test_main_tree_and_all_blind_products_remain_sealed():
    assert sealed('/home/heinrich/MorionGen/config/any.json')
    assert sealed('/synthetic/20261130_kx2b_han_kxtest_blind/result.json')
    assert sealed('/synthetic/20261130_kx2a_k_heldout_blind/result.json')

@pytest.mark.parametrize('factor',[1.5,2.])
def test_compressed_time_acceleration_scales_without_spatial_change(factor):
    from motiogen.evalkit.alignment.core.s8_core2a_propagation import legal_derivatives
    t=np.arange(51)*.004;q=np.column_stack((t*t,t*t*t));valid=np.ones(len(t),bool);br=np.zeros(len(t),bool)
    d,dd,_=legal_derivatives(q,t,valid,br);v,a,_=legal_derivatives(q,t/factor,valid,br)
    np.testing.assert_allclose(v,d*factor,atol=1e-11);np.testing.assert_allclose(a,dd*factor**2,atol=1e-9)

def test_compressed_demand_antialias_preserves_DC_and_unknown_gap():
    from x_tipping_run import demand_grid
    t=np.arange(1001)/500.;valid=np.ones(len(t),bool);valid[450:550]=False;br=np.zeros(len(t),bool)
    y=10+np.sin(2*np.pi*180*t);grid=np.arange(501)/250.;v=demand_grid(t,y,valid,br,grid)
    assert np.isnan(v[225:275]).all();assert np.max(abs(v[30:180]-10))<.005

def test_actor_thresholds_never_use_injected_scores():
    from x_tipping_analyze import discriminate
    from x_tipping_access import ACTORS
    rows=[dict(actor=a,clean=float(i),defect=float(i+1)) for i,a in enumerate(ACTORS)]
    first=discriminate(rows)
    for row in rows:row['defect']+=1000
    second=discriminate(rows)
    assert first['threshold']==second['threshold']
    assert [f['threshold'] for f in first['folds']]==[f['threshold'] for f in second['folds']]
    assert first['folds'][-1]['threshold']==2. and first['folds'][-1]['fp']==1.

def test_identical_geometry_is_tied_not_perfect_discrimination():
    from x_tipping_analyze import discriminate
    from x_tipping_access import ACTORS
    r=discriminate([dict(actor=a,clean=0.,defect=0.) for a in ACTORS])
    assert r['auc']==.5 and r['fp']==r['loo_fp']==0. and r['fn']==r['loo_fn']==1.

def test_historical_fixture_permission_cannot_weaken_permanent_seals(monkeypatch):
    from x_tipping_access import sealed
    permanent=['/synthetic/han/s003/payload.npz','/synthetic/andy/541/payload.npz','/synthetic/Television_AssemblyPackaging/S01/payload.bvh','/synthetic/Benchmark/heldout/row.json','/synthetic/grouvel/a.npz','/synthetic/laas/a.npz','/home/heinrich/MorionGen/config/any.json']
    for mode in ('0','1'):
        monkeypatch.setenv('X_TIP_HISTORICAL_REGRESSION',mode)
        assert all(sealed(p) for p in permanent)
        assert sealed('/synthetic/opencap/subject3/old.npz')==(mode=='0')
