"""Independent analytic identities, native FK, solver feasibility and support clocks."""
import json
from html.parser import HTMLParser
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from x_tipping_v2_inputs import *
from x_tipping_v2_geometry import CASES,ROOT_NAMES,inject,signed_distance,residuals,continuous_euler
from x_tipping_v2_run import matched_predict
from x_tipping_v2_review import render
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from test_s8_core2a_v2 import fixture

@pytest.fixture(scope='module',params=ACTORS)
def actor_source(request):
    reg=read(OUT/'registration.json');i=next(i for i,r in enumerate(reg['routes']) if r['actor_id']==request.param and r['label']=='ardy' and r['family']=='low_dynamic')
    r,m,fk,z,local=source_route(reg,i)
    z={k:(v[:101] if isinstance(v,np.ndarray) else v) for k,v in z.items()}
    return fk,NativeDemand(m['model']['path'],m['names']),z,local

@pytest.mark.parametrize('kind,degrees',[(a,d) for a in ('forward','lateral') for d in (10,20,30)])
def test_exact_whole_body_angle_native_pose_and_unmodified_internals(actor_source,kind,degrees):
    fk,engine,z,local=actor_source;q=z['q'];new,diag,geo=inject(fk,q,z['time'],z['valid'],z['source_break'],local,kind,degrees,'exact_global_min')
    assert diag['angle_error_deg']<1e-10 and diag['relative_rotation_jump_deg']<1e-10
    assert diag['internal_change_max']==0 and diag['XML_excess']==0
    assert diag['global_min_height_error_m']<1e-12
    ids=[fk.index[n] for n in ROOT_NAMES];internal=[i for i in range(q.shape[1]) if i not in ids]
    np.testing.assert_array_equal(q[:,internal],new[:,internal])
    for i in (0,len(q)//2,len(q)-1):
        positions=[]
        for row in (q[i],new[i]):
            engine.state_at(row,np.zeros(len(row)),0.)
            positions.append({n:engine.vec3(engine.bodies[n].getTransformInGround(engine.state).p()) for n in engine.body_names})
        before,after=positions
        for n in engine.body_names:
            expected=after['pelvis']+geo['delta'][i]@(before[n]-before['pelvis'])
            np.testing.assert_allclose(after[n],expected,atol=1e-12,rtol=0.)

@pytest.mark.parametrize('kind,value',[('control',0.),('compression',1.5),('compression',2.)])
def test_nonrigid_cases_leave_every_spatial_coordinate_bit_identical(actor_source,kind,value):
    fk,_,z,local=actor_source
    new,diag,_=inject(fk,z['q'],z['time'],z['valid'],z['source_break'],local,kind,value,'exact_global_min')
    np.testing.assert_array_equal(new,z['q'])

def test_euler_wrap_is_continuous_without_changing_native_rotation():
    n=101;source=np.column_stack((np.zeros(n),np.zeros(n),np.linspace(3.,3.4,n)));R=Rotation.from_euler('ZXY',source).as_matrix();delta=Rotation.from_rotvec([0,0,-.2]).as_matrix()
    valid=np.ones(n,bool);br=np.zeros(n,bool);new=continuous_euler(delta@R,source,valid,br)
    assert np.max(abs(np.diff(new,axis=0)))<.01
    np.testing.assert_allclose(Rotation.from_euler('ZXY',new).as_matrix(),delta@R,atol=1e-14)

@pytest.mark.parametrize('family,weight',[('legacy',0.),('minimum_joint_moment_temporal',.0001)])
@pytest.mark.parametrize('direction',['forward','lateral'])
def test_rigid_static_COM_and_moment_increase_and_five_cone_violations_are_zero(family,weight,direction):
    ds=[];scores=[]
    for angle in (10,20,30):
        z,m,h=fixture(20);pol=z['polygons'].copy();axis=np.array([0.,0.,-1.]) if direction=='forward' else np.array([1.,0.,0.]);d=np.cross(axis,[0.,1,0]);allp=pol[0].reshape(-1,3);extent=allp@d;pivot=allp[extent>=extent.max()-1e-10].mean(0);pivot[1]=0
        R=Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix();rot=pivot+np.einsum('ij,nfvj->nfvi',R,pol-pivot);shift=pol[:,:,:,1].min((1,2))-rot[:,:,:,1].min((1,2));rot[:,:,:,1]+=shift[:,None,None]
        c=pivot+np.einsum('ij,nj->ni',R,np.tile([0.,1.,0.],(len(pol),1))-pivot);c[:,1]+=shift
        z['COM']=c;z['polygons']=rot;z['optical_contact']=rot[:,:,:,1].min(2)<=.02
        z['required'][:,3:]=np.cross(c,z['required'][:,:3]);w=predict_arrays(z,m,h,[(family,weight)])[0][key(family,weight)]
        result=audit(w,rot,z['optical_contact'],z['evaluation_support'])
        assert all(result[k]==0 for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max'))
        pts=rot[0,z['optical_contact'][0]][:,:,[0,2]].reshape(-1,2)
        ds.append(signed_distance(pts,c[0,[0,2]]));scores.append(residuals(z['required'],w,c,m,h)['moment_com'].mean())
    assert np.all(np.diff(ds)>0) and np.all(np.diff(scores)>0)

def test_full_kinematic_grid_and_segment_reset_do_not_use_force_platform_mask():
    z,m,h=fixture(64);z['time']=np.arange(64)*.004
    # All frames remain usable, including derivative/filter edges; source break
    # resets the frozen temporal predictor without dropping either adjacent frame.
    sid=np.r_[np.zeros(32,int),np.ones(32,int)];out,edge,diag=matched_predict(z,sid,ACTORS[0])
    assert all(np.isfinite(w).all() for w in out.values())
    assert len(diag)==2 and edge.any()
    assert all(d['prediction_frames']==32 and d['output_filter_passes']==0 for d in diag)

def test_unknown_gap_never_enters_prediction_or_filter_context():
    z,m,h=fixture(64);z['time']=np.arange(64)*.004;z['evaluation_support'][25:35]=False;z['required'][25:35]=np.nan
    sid=np.r_[np.zeros(25,int),np.full(10,-1),np.ones(29,int)];out,_,diag=matched_predict(z,sid,ACTORS[0])
    for w in out.values():assert np.isnan(w[25:35]).all() and np.isfinite(w[:25]).all() and np.isfinite(w[35:]).all()

def test_offline_paired_curve_template_is_parseable_and_finite():
    html=render([dict(actor='synthetic',a=np.nan)]);HTMLParser().feed(html)
    payload=html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]
    assert json.loads(payload)[0]['a'] is None
    assert 'NaN' not in html and 'Infinity' not in html and 'https://' not in html and 'fetch(' not in html
    assert "clip.control_m" in html and "clip.control_f" in html and "setLineDash(dashed?[6,4]:[])" in html
    assert "$('case').value='rigid_forward_20'" in html and 'id="speed"' in html

def test_production_manifest_never_registers_force_observation_masks():
    reg=read(OUT/'registration.json');assert len(reg['routes'])==108
    assert len({r['window_id'] for r in reg['routes']})==12
    for r in reg['routes']:
        require_actor(r['actor_id']);assert set(r)=={'actor_id','window_id','motion_id','label','family','q','bounds_s'}
    assert {tuple(c) for c in read(OUT/'protocol.json')['kernels']}=={('legacy',0.),('minimum_joint_moment_temporal',.0001)}

@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007','andy/541','bvh/Television_AssemblyPackaging/Packaging/S01'])
def test_identity_rejection_precedes_path_resolution(actor):
    with pytest.raises(PermissionError):arrays(actor,{'path':'/synthetic/never_probe.npz','sha256':'0'*64})
