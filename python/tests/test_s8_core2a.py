"""X4.1 tests use synthetic evidence and the four authorized frozen models."""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.s8_core2a_access import ROOT,X3,OUT,read,require_actor
from motiogen.evalkit.alignment.s8_core2a_source import nonflat,prediction_geometry
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass,antialias,differentiate,wrench_components,auc
from motiogen.evalkit.alignment.core.s8_core2a_predict import solve,contact_cone,active_precision,constraint_metrics,GRID


@pytest.mark.parametrize('action,expected',[('step',True),('chair',True),('dog',True),('walk',False),('balletsmalljump',False)])
def test_nonflat_prop_classification(action,expected):assert nonflat(action)==expected


@pytest.mark.parametrize('n',[1,2,3,24,46,100])
def test_short_filter_keeps_denominator_and_cannot_modify_q(n):
    q=np.zeros((n,3));x=np.column_stack((np.ones(n),np.arange(n)))
    out,edge=lowpass(x,np.ones(n,bool),10)
    assert out.shape==x.shape and np.isfinite(out).all()
    np.testing.assert_allclose(out[:,0],1.,atol=1e-12)
    assert np.array_equal(q,np.zeros_like(q))


def test_matching_filter_linear_and_unknown_gap_isolation():
    rng=np.random.default_rng(17);a=rng.normal(size=(120,6));b=rng.normal(size=(120,6))
    valid=np.ones(120,bool);valid[45:62]=False
    lhs,_=lowpass(a-b,valid);fa,_=lowpass(a,valid);fb,_=lowpass(b,valid)
    np.testing.assert_allclose(lhs[valid],(fa-fb)[valid],atol=1e-12)
    altered=a.copy();altered[62:]*=1e6;new,_=lowpass(altered,valid)
    np.testing.assert_array_equal(new[:45],fa[:45]);assert np.isnan(new[45:62]).all()


def test_antialias_preserves_short_walk_and_does_not_bridge():
    valid=np.r_[np.ones(24,bool),np.zeros(4,bool),np.ones(46,bool)]
    x=np.ones((len(valid)*8,2,6));x[28*8:]=7
    out,edge=antialias(x,valid)
    np.testing.assert_allclose(out[:24],1.);np.testing.assert_allclose(out[28:],7.)
    assert np.isnan(out[24:28]).all() and np.isfinite(out[valid]).all()


def test_physical_time_derivative_polynomial_and_gap():
    t=np.arange(100)*.004;q=np.column_stack((t**4,t**3))
    valid=np.ones(100,bool);valid[40:45]=False
    d,dd,edge=differentiate(q,t,valid)
    np.testing.assert_allclose(d[valid,0],4*t[valid]**3,atol=1e-10)
    np.testing.assert_allclose(dd[valid,0],12*t[valid]**2,atol=1e-8)
    assert np.isnan(dd[~valid]).all()


def polygons():
    base=np.array([[-.12,0,-.05],[.12,0,-.05],[.12,0,.05],[-.12,0,.05]])
    return np.stack((base+[0,0,.15],base-[0,0,.15]))


def test_vectorized_cone_preserves_registered_ray_order_exactly():
    from scipy.spatial import ConvexHull
    poly=polygons();columns=[];angles=np.arange(8)*2*np.pi/8
    directions=np.column_stack((.8*np.cos(angles),np.ones(8),.8*np.sin(angles)))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    for foot in range(2):
        for i in ConvexHull(poly[foot][:,[0,2]]).vertices:
            for f in directions:
                col=np.zeros(12);col[6*foot:6*foot+6]=np.r_[f,np.cross(poly[foot,i],f)/1.7];columns.append(col)
    np.testing.assert_array_equal(contact_cone(poly,[True,True],1.7),np.array(columns).T)


@pytest.mark.parametrize('active',[[True,False],[False,True],[True,True],[False,False]])
def test_physics_cones_equilibrium_and_no_inactive_bias(active):
    poly=polygons();com=np.array([0.,1.,.15 if active[0] and not active[1] else -.15 if active[1] and not active[0] else 0.])
    f=np.array([0.,70*9.80665,0.]);req=np.r_[f,np.cross(com,f)]
    w,r=solve(req,com,poly,active,np.zeros((1,3)),np.zeros((1,3)),np.array([[True,True]]),70,1.7)
    if any(active):np.testing.assert_allclose(w.sum(0),req,atol=1e-8)
    else:assert not np.any(w)
    for row in constraint_metrics(w,poly,active,.8):assert max(row.values())<1e-8


@pytest.mark.parametrize('family,weight',GRID)
def test_every_candidate_finite_and_physically_constrained(family,weight):
    poly=polygons();w,r=solve(np.array([20.,700.,-10.,0.,4.,0.]),np.array([0.,1.,0.]),poly,[True,True],
        np.array([[3.,1.,-7.]]),np.array([[0.,.5,0.]]),np.array([[True,False]]),70,1.7,family,weight,
        previous=np.array([[0,350,0,0,0,0],[0,350,0,0,0,0.]]),dt=.004)
    assert np.isfinite(w).all() and r['kkt']<1e-6
    for row in constraint_metrics(w,poly,[True,True],.8):assert max(row.values())<1e-7


def test_single_support_prior_marginalizes_before_inverting():
    cov=np.array([[2.,1.2],[1.2,3.]])
    assert active_precision(cov,[True,False])[0,0]==.5
    assert not np.isclose(np.linalg.inv(cov)[0,0],.5)


def test_legacy_objective_matches_independent_dimensional_nnls():
    from scipy.optimize import nnls
    p=polygons();com=np.array([.03,.94,.01]);force=np.array([30.,680.,-20.]);moment=np.array([8.,2.,-6.])
    directions=np.array([[.8,1.,0],[-.8,1.,0],[0,1.,.8],[0,1.,-.8]])
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    columns=[];owners=[]
    for foot in range(2):
        for point in p[foot]:
            for f in directions:
                columns.append(np.r_[f,10*np.cross(point-com,f)]);owners.append((foot,point,f))
    A=np.array(columns).T;lam,_=nnls(np.vstack((A,.01*np.eye(len(owners)))),np.r_[force,10*moment,np.zeros(len(owners))])
    expected=np.zeros((2,6))
    for (foot,point,f),v in zip(owners,lam):expected[foot]+=v*np.r_[f,np.cross(point,f)]
    result,_=solve(np.r_[force,moment+np.cross(com,force)],com,p,[True,True],np.zeros((1,3)),np.zeros((1,3)),np.ones((1,2),bool),70.,1.7,'legacy')
    np.testing.assert_allclose(result,expected,rtol=1e-8,atol=1e-7)


@pytest.mark.parametrize('path',['/synthetic/s003/raw.c3d','/synthetic/s005/raw.c3d','/synthetic/s007/raw.c3d',
    '/synthetic/andy/541/raw.csv','/synthetic/Television_AssemblyPackaging/S01/raw.bvh',
    '/synthetic/opencap/raw.trc','/synthetic/grouvel/raw.c3d','/synthetic/laas/raw.c3d',
    '/synthetic/grand_challenge/raw.mot','/synthetic/orthoload/raw.csv',
    '/synthetic/s003/disguised.py','/synthetic/opencap/config/payload.json'])
def test_external_lock_rejects_before_resolution_or_probe(path):
    code='''
import os
from motiogen.evalkit.alignment.s8_core2a_access import install_guard
old=os.lstat
def spy(p,*a,**kw):
 if str(p).startswith('/synthetic'):raise AssertionError('probed before denial')
 return old(p,*a,**kw)
os.lstat=spy
install_guard()
for fn in (open,os.stat,os.listdir,os.scandir,os.readlink):
 try:fn(%r)
 except PermissionError:pass
 else:raise AssertionError('not denied')
''' % path
    p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert p.returncode==0,p.stderr


def test_native_subtree_demand_agrees_with_root_inverse_dynamics():
    from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
    m=read(read(X3/'model_registry.json')['actors'][0]);e=NativeDemand(m['model']['path'],m['coordinate_names'])
    q=np.array([c.getValue(e.state) for c in e.coords]);qd=np.zeros(len(q));qdd=qd.copy()
    qdd[e.names.index('pelvis_tx')]=1.25;qd[e.names.index('pelvis_rotation')]=.3
    r=e.demand(q,qd,qdd,check_id=True)
    assert r['native_balance_identity_error']<1e-8
    assert len(e.joints)==21 and r['joint_moments'].shape==(21,3)
    assert abs(r['required'][0]-sum(e.mass)*1.25)<2.


def test_constant_vertical_defect_is_not_acceleration_label_leak():
    t=np.arange(101)*.01;q=np.column_stack((np.sin(t),np.ones(101)))
    _,a,_=differentiate(q,t,np.ones(101,bool));shift=q.copy();shift[:,1]-=.05
    _,b,_=differentiate(shift,t,np.ones(101,bool))
    np.testing.assert_allclose(a,b,atol=1e-8)
    assert auc([1,1],[1,1])==.5 and auc([0,0],[1,1])==1.


def test_subtree_native_translation_covariance_without_q_filter():
    from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
    from motiogen.evalkit.alignment.core.s8_core2a_propagation import translate_inputs
    m=read(read(X3/'model_registry.json')['actors'][0]);e=NativeDemand(m['model']['path'],m['coordinate_names'])
    q=np.array([c.getValue(e.state) for c in e.coords]);d=np.zeros(len(q));dd=d.copy();dd[e.names.index('pelvis_tx')]=.7
    a=e.demand(q,d,dd);shift=np.array([0.,-.03,0.]);qb=q.copy();qb[e.names.index('pelvis_ty')]-=.03;b=e.demand(qb,d,dd)
    np.testing.assert_allclose(b['required'][:3],a['required'][:3],atol=1e-9)
    np.testing.assert_allclose(b['required'][3:],a['required'][3:]+np.cross(shift,a['required'][:3]),atol=1e-9)
    np.testing.assert_allclose(b['joint_moments'],a['joint_moments'],atol=1e-9)


def test_cv_weight_choice_never_sees_test_actor_scores():
    sys.path.insert(0,str(ROOT/'python/scripts'))
    from s8_core2a_cv import select_weight
    family='minimum_contact_wrench';rows=[]
    for actor in ('han/s001','han/s002','han/s004','han/s006'):
        scores={family+'_'+format(w,'g'):{'lp10':{'all':dict(record_pass=True,normalized_error=w)}} for w in (.01,.1,1.)}
        rows.append(dict(actor_id=actor,original_group=actor,family='walk',scores=scores))
    train=['han/s001','han/s002','han/s004'];before=select_weight(rows,family,train)
    rows[-1]['scores']={}
    assert select_weight(rows,family,train)==before


def test_censored_event_is_not_a_zero_impulse_or_automatic_pass():
    from motiogen.evalkit.alignment.core.s8_core2a_metrics import score
    n=30;t=np.arange(n)/250.;w=np.zeros((n,2,6));w[:,:,1]=350.
    result=score(w,w,t,np.ones(n,bool),70,1.7,[])
    assert result['values']['foot_vertical_peak_error_bw'] is None
    assert result['values']['foot_impulse_error_per_bw_duration'] is None
    assert not result['record_pass'] and result['values']['foot_force_vector_rmse_bw']==0.


def test_prediction_rejects_gold_values_in_input_contract():
    sys.path.insert(0,str(ROOT/'python/scripts'))
    from s8_core2a_predict import predict_arrays
    with pytest.raises(ValueError,match='nonwhitelisted'):
        predict_arrays({'gold_force':np.ones((3,2,3))},70,1.7)


def test_one_complete_foot_event_cannot_certify_both_feet():
    from motiogen.evalkit.alignment.core.s8_core2a_metrics import score
    n=30;t=np.arange(n)/250.;w=np.zeros((n,2,6));w[:,:,1]=350.
    ev=[dict(foot=0,start=0,end=n,complete=True)]
    s=score(w,w,t,np.ones(n,bool),70,1.7,ev)
    assert s['values']['foot_vertical_peak_error_bw']==0.
    assert not s['event_coverage_complete'] and not s['record_pass']


def test_source_breaks_are_not_interpolated_or_differentiated_across():
    from motiogen.evalkit.alignment.core.s8_core2a_propagation import legal_derivatives,resample
    t=np.arange(20)*.05;v=np.ones((20,1));v[10:]=1000.;br=np.zeros(20,bool);br[10]=True
    d,dd,edge=legal_derivatives(v,t,np.ones(20,bool),br)
    np.testing.assert_allclose(d,0.,atol=1e-9);np.testing.assert_allclose(dd,0.,atol=1e-8)
    out=resample(t,v,np.ones(20,bool),br,np.array([.45,.475,.5]))
    assert out[0,0]==1 and np.isnan(out[1,0]) and out[2,0]==1000


def test_trace_audit_resolves_relative_probes_without_accessing_targets(tmp_path):
    sys.path.insert(0,str(ROOT/'python/scripts'))
    from s8_core2a_access_audit import audit_trace
    p=tmp_path/'trace.txt'
    p.write_text('31 openat(AT_FDCWD</fixture/opencap>, "raw.trc", O_RDONLY) = -1 ENOENT (No such file or directory)\n'
                 '31 chdir("/fixture/andy/541") = 0\n'
                 '31 stat("raw.csv", 0x123) = -1 ENOENT (No such file or directory)\n')
    r=audit_trace(p)
    assert any(v['path']=='/fixture/opencap/raw.trc' and v['reason']=='external locked payload probed' for v in r['violations'])
    assert any(v['path']=='/fixture/andy/541/raw.csv' and v['reason']=='sealed path probed' for v in r['violations'])


@pytest.mark.parametrize('operation,denied',[('openat',True),('getdents64',True),('lstat',False)])
def test_han_index_ancestor_metadata_exception_never_allows_parent_payload(operation,denied):
    sys.path.insert(0,str(ROOT/'python/scripts'))
    from s8_core2a_access_audit import classify_path
    # Text-only classification. No path resolution, stat or open of this name.
    name=str(ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen')
    reasons,_=classify_path(operation,name,False)
    assert ('external locked payload probed' in reasons)==denied


@pytest.mark.parametrize('program,operation,result,argument,allowed',[
    ('git','newfstatat','-1 ENOENT (No such file or directory)','a'*40+':config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_protocol_v1.json',True),
    ('git','newfstatat','0','a'*40+':config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_protocol_v1.json',False),
    ('git','openat','3','a'*40+':config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_protocol_v1.json',False),
    ('python','newfstatat','-1 ENOENT (No such file or directory)','a'*40+':config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_protocol_v1.json',False),
    ('git','newfstatat','-1 ENOENT (No such file or directory)','a'*40+':datasets/grand_challenge/data.json',False),
    ('git','newfstatat','-1 ENOENT (No such file or directory)','grand_challenge/payload.json',False),
])
def test_git_config_disambiguation_requires_process_argument_and_enoent(tmp_path,program,operation,result,argument,allowed):
    import importlib.util
    spec=importlib.util.spec_from_file_location('x4_audit_git_fixture',ROOT/'python/scripts/s8_core2a_access_audit.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    p=tmp_path/'git_fixture.trace'
    p.write_text(f'10 execve("/usr/bin/{program}", ["{program}", "show", "{argument}"], []) = 0\n'
        f'10 {operation}(AT_FDCWD<{ROOT}>, "{argument}", O_RDONLY) = {result}\n')
    row=module.audit_trace(p)
    assert bool(row['git_revision_disambiguations'])==allowed
    assert bool(row['violations'])!=allowed
