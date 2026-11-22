"""Physics and adversarial acceptance tests for the independent X bridge."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.wrench import WrenchSeries, required_wrench, shift_moment, rigid_transform, foot_components
from motiogen.evalkit.x.scoring import score_record, aggregate
from motiogen.evalkit.x.solver import Contact, solve
from motiogen.evalkit.x.common import require_frozen


def source_pair():
    t = np.linspace(0, 1, 101); n = len(t)
    force = np.zeros((n, 2, 3)); force[:, 0, 1] = 500.; force[:, 1, 1] = 200.
    point = np.tile([[-.15, 0, 0], [.15, 0, 0]], (n, 1, 1)); moment = np.zeros_like(force)
    contacts = [dict(id=side, body=side, kind='foot', support='floor', assignment_evidence='synthetic known fixture',
        plane_normal=[0,1,0], plane_point_m=[0,0,0]) for side in ('left', 'right')]
    valid = np.ones((n,2), bool)
    ref = WrenchSeries(t, force, moment, point, valid.copy(), valid.copy(), contacts,
                      {}, point.copy(), moment.copy(), valid.copy(), valid.copy()).validate()
    spec = dict(window=np.ones(n,bool), contact=valid.copy(), loaded=valid.copy(),
                events=[dict(contact=side, id=side+'_squat', start=0, end=n-1, complete=True, kind='squat_repetition') for side in ('left','right')])
    return ref, spec


def test_wrench_transform_and_cop_roundtrip(tmp_path):
    f = np.array([[2., 600., -7.]])
    cop = np.array([[.13, .07, -.08]]); free = np.array([[0., 3., 0.]])
    origin = np.zeros_like(cop); m = shift_moment(f, free, cop, origin)
    computed, torque, valid = foot_components(f, m, origin, np.array([0.,.07,0.]), np.array([0.,1.,0.]), [True], 20.)
    assert valid.all(); np.testing.assert_allclose(computed, cop); np.testing.assert_allclose(torque, free, atol=1e-13)
    r = Rotation.from_euler('xyz',[.3,-.7,.1]).as_matrix(); translation = np.array([2.,3.,4.])
    tf, tm, tp = rigid_transform(f, m, origin, r, translation)
    new_reference = np.array([[.7,.1,-.2]])
    expected = shift_moment(f,m,origin,new_reference) @ r.T
    np.testing.assert_allclose(shift_moment(tf,tm,tp,new_reference@r.T+translation), expected, atol=1e-12)
    with pytest.raises(ValueError): rigid_transform(f,m,origin,np.diag([1,1,-1]),translation)
    ref,_ = source_pair(); path=tmp_path/'loads.npz'; ref.save(path)
    restored=WrenchSeries.load(path);np.testing.assert_array_equal(restored.force,ref.force)
    assert restored.contacts==ref.contacts


@pytest.mark.parametrize('acceleration', [[0.,0.,0.], [1.3,-.7,.4], [0.,-9.80665,0.]])
def test_static_acceleration_and_flight(acceleration):
    t=np.linspace(0,1,101); a=np.array(acceleration); g=np.array([0.,-9.80665,0.])
    c=.5*t[:,None,None]**2*a[None,None,:]+np.array([[[.2,2.,-.1]]])
    r=np.tile(np.eye(3),(len(t),1,1,1))
    f,m,_=required_wrench(t,c,r,[10.],np.eye(3)[None],g)
    np.testing.assert_allclose(f,np.tile(10*(a-g),(len(t),1)),atol=1e-8)
    np.testing.assert_allclose(m,0,atol=1e-9)


def test_known_rotation_and_derivative_convergence():
    errors=[]
    for n in (101,201):
        t=np.linspace(0,1,n);theta=.5*1.7*t*t
        r=Rotation.from_rotvec(theta[:,None]*np.array([[0.,0.,1.]])).as_matrix()[:,None]
        c=np.zeros((n,1,3));c[:,0,0]=np.sin(2*t)
        f,m,_=required_wrench(t,c,r,[2.],np.diag([1.,2.,3.])[None],[0,0,0])
        errors.append(np.max(np.abs(f[4:-4,0]+8*np.sin(2*t[4:-4]))))
        np.testing.assert_allclose(m[4:-4,2],5.1,rtol=.002)
    assert errors[1]<errors[0]/3.8


@pytest.mark.parametrize('fault', ['swap','cop','units','axis','missing','missing_cop','missing_event','peak','impulse','free_moment'])
def test_per_contact_errors_cannot_hide_behind_total_balance(fault):
    ref,spec=source_pair();p=copy.deepcopy(ref)
    if fault=='swap':
        for name in ('force','moment','reference','cop','free_moment','force_valid','moment_valid','cop_valid','free_valid'):
            setattr(p,name,getattr(p,name)[:,::-1].copy())
        np.testing.assert_allclose(p.force.sum(1),ref.force.sum(1))
        np.testing.assert_allclose(p.about(np.zeros_like(p.reference)).sum(1),ref.about(np.zeros_like(ref.reference)).sum(1))
    elif fault=='cop': p.cop[:,:,0]+=.03
    elif fault=='units': p.force*=1000.
    elif fault=='axis': p.force=p.force[:,:,[1,0,2]]
    elif fault=='missing': p.force_valid[30,0]=False;p.force[30,0]=np.nan
    elif fault=='missing_cop': p.cop_valid[:,0]=False;p.cop[:,0]=np.nan
    elif fault=='missing_event': spec['events']=[]
    elif fault=='peak': p.force[50,0,1]+=140. # RMSE passes; complete-event peak must fail.
    elif fault=='impulse':p.force[:,0,1]+=50. # Force RMSE and peak pass, event impulse fails.
    elif fault=='free_moment':p.free_moment[:,0,1]+=3.
    result=score_record(ref,p,spec,700.,1.7)
    assert not result['pass_numerical']
    if fault=='peak': assert any('vertical_peak' in s for s in result['failures'])
    if fault=='impulse':assert any('impulse_per_bw_duration' in s for s in result['failures'])


def test_identical_data_pass_numbers_but_require_visual():
    ref,spec=source_pair();r=score_record(ref,copy.deepcopy(ref),spec,700.,1.7)
    assert r['pass_numerical'] and r['acceptance_status']=='pending_visual'


def test_force_only_missing_point_is_not_fake_cop():
    ref,_=source_pair();ref.reference[:]=np.nan;ref.moment_valid[:]=False;ref.moment[:]=np.nan
    ref.cop=None;ref.cop_valid=None;ref.free_moment=None;ref.free_valid=None
    ref.validate();assert ref.force_valid.all() and not ref.cop_valid.any()


def test_hand_moments_at_fixed_reference_without_cop():
    ref,spec=source_pair()
    for d in ref.contacts:d['kind']='hand';d['support']='bar'
    ref.cop=None;ref.cop_valid=None;ref.free_moment=None;ref.free_valid=None;ref.validate();spec['events']=[]
    p=copy.deepcopy(ref);p.reference[:,:,0]+=.1
    p.moment=shift_moment(ref.force,ref.moment,ref.reference,p.reference)
    assert score_record(ref,p,spec,700.,1.7)['pass_numerical']
    p.moment[:]=0.
    assert not score_record(ref,p,spec,700.,1.7)['pass_numerical']


def test_source_metadata_nan_does_not_become_zero_or_disappear(tmp_path):
    import struct
    from motiogen.evalkit.x.b3d_metadata import header_class,audit
    h=header_class()();h.version=4
    p=h.passes.add();p.type=0;p.model='<OpenSimDocument><Model><BodySet><objects><Body name="body"><mass>1</mass><inertia>1 1 1 0 0 0</inertia><mass_center>0 0 0</mass_center></Body></objects></BodySet></Model></OpenSimDocument>'
    t=h.trials.add();t.name='fixture';t.trial_length=5;t.trial_timestep=.01
    p=t.passes.add();p.type=2;p.lowpass_cutoff_frequency=float('nan');p.lowpass_filter_order=1770028490
    raw=h.SerializeToString();path=tmp_path/'fixture.b3d';path.write_bytes(struct.pack('<q',len(raw))+raw)
    r=audit(path,tmp_path/'audit.json');p=r['trials'][0]['passes'][0]
    assert p['lowpass_cutoff_frequency'] is None
    assert set(p['invalid_or_nonfinite_source_fields'])=={'lowpass_cutoff_frequency','lowpass_filter_order'}


def test_reference_loaded_mask_cannot_be_reduced():
    ref,spec=source_pair();spec['loaded'][:,0]=False
    with pytest.raises(ValueError,match='Loaded scoring mask'):score_record(ref,ref,spec,700,1.7)


def test_external_prediction_lock(tmp_path):
    assert require_frozen(tmp_path,'han') is None
    with pytest.raises(ValueError,match='locked'):require_frozen(tmp_path,'laas')
    with pytest.raises(ValueError,match='Unregistered'):require_frozen(tmp_path,'invented')


def test_common_operator_physical_clock_and_no_prediction_crop():
    from motiogen.evalkit.x.bandwidth import common_pair
    ref,_=source_pair();pred=copy.deepcopy(ref)
    rule=dict(id='analytic_fixture',analysis_rate_hz=200.,cutoff_hz=10.,order=2,
              evidence='synthetic known signal; not a dataset bandwidth choice',registered_before_scores=True,
              resampling_window=['kaiser',5.0],resampling_padtype='line',cop_min_normal_force_bw=.05)
    times=np.linspace(0,1,201);r,p=common_pair(ref,pred,rule,700,times)
    np.testing.assert_allclose(r.force,p.force,atol=1e-10)
    pred.times=pred.times[1:]
    for name in ('force','moment','reference','force_valid','moment_valid','cop','free_moment','cop_valid','free_valid'):
        setattr(pred,name,getattr(pred,name)[1:])
    with pytest.raises(ValueError,match='Missing prediction interval'):common_pair(ref,pred,rule,700,times)


def test_physical_prior_is_soft_and_time_continuity_has_seconds():
    t=np.linspace(0,.1,5);n=len(t);zero=np.zeros((n,3))
    hand=Contact(dict(id='hand',body='hand',kind='hand',contact_type='grasp',support='bar',assignment_evidence='analytic'),
                 np.ones(n,bool),zero.copy(),np.tile(np.eye(3),(n,1,1)))
    target=np.tile([100.,200.,50.],(n,1))
    p,rf,_=solve(t,target,zero,zero,[hand],500,1.7,'minimum_contact_wrench',.1)
    np.testing.assert_allclose(p.force[:,0],target/1.1,atol=.01)
    assert np.linalg.norm(rf)>1 # Residual is allowed; the independent physics solve is different.
    q,_,_=solve(t,target,zero,zero,[hand],500,1.7,'minimum_contact_wrench_temporal',.1)
    np.testing.assert_allclose(q.force,p.force,atol=.01)


def test_predicted_COP_is_scored_on_reference_load_mask_below_5percent_BW():
    from motiogen.evalkit.x.bandwidth import common_pair
    ref,_=source_pair();pred=copy.deepcopy(ref);bw=700.
    ref.force[:]=[0.,.06*bw,0.];ref.reference[:]=[0.,0.,0.];ref.moment[:]=[0.,0.,.01*.06*bw]
    pred.force[:]=[0.,.04*bw,0.];pred.reference[:]=0.;pred.moment[:]=[0.,0.,.01*.04*bw]
    rule=dict(id='reference_mask_regression',analysis_rate_hz=100.,cutoff_hz=10.,order=2,
              evidence='analytic regression, not dataset tuning',registered_before_scores=True,
              resampling_window=['kaiser',5.0],resampling_padtype='line',cop_min_normal_force_bw=.05)
    r,p=common_pair(ref,pred,rule,bw,ref.times)
    assert r.cop_valid.all() and p.cop_valid.all()
    np.testing.assert_allclose(p.cop,r.cop,atol=1e-12)
    spec=dict(window=np.ones(len(r.times),bool),contact=np.ones(r.force_valid.shape,bool),loaded=np.ones(r.force_valid.shape,bool),events=[])
    report=score_record(r,p,spec,bw,1.8)
    assert all(m['status']=='passed' for m in report['metrics'] if m['name']=='cop_planar_m')
    pred.force[:]=0.;pred.moment[:]=0.
    r,p=common_pair(ref,pred,rule,bw,ref.times)
    assert not p.cop_valid.any() and r.cop_valid.all()
    report=score_record(r,p,spec,bw,1.8)
    assert all(m['status']=='failed' for m in report['metrics'] if m['name']=='cop_planar_m')


def test_identifiability_uses_physical_wrenches_not_vertex_count():
    from motiogen.evalkit.x.identifiability import balance_spans
    n=3;vertices=np.tile([[-.2,0,-.1],[-.2,0,.1],[.2,0,.1],[.2,0,-.1]],(n,1,1))
    c=Contact(dict(id='foot',kind='foot',contact_type='unilateral_region'),np.ones(n,bool),np.zeros((n,3)),np.tile(np.eye(3),(n,1,1)),vertices)
    one=balance_spans([c],np.tile([0,1.,0],(n,1)),1.7)
    assert one['physical_contact_wrench_nullity']==[0]*n # No fake extra DOFs from four vertices.
    two=balance_spans([c,c],np.tile([0,1.,0],(n,1)),1.7)
    assert two['physical_contact_wrench_nullity']==[6]*n


def test_physical_wrench_prior_does_not_depend_on_duplicate_discrete_vertices():
    n=5;t=np.linspace(0,.1,n);vertices=np.tile([[-.2,0,-.1],[-.2,0,.1],[.2,0,.1],[.2,0,-.1]],(n,1,1))
    description=dict(id='foot',body='foot',support='ground',kind='foot',contact_type='unilateral_region',assignment_evidence='analytic known source')
    c=Contact(description,np.ones(n,bool),np.zeros((n,3)),np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(n,1,1)),vertices)
    required=np.tile([20.,700.,-15.],(n,1));moment=np.tile([1.,2.,3.],(n,1));com=np.tile([0.,1.,0.],(n,1))
    first,_,_=solve(t,required,moment,com,[c],700.,1.7,'minimum_contact_wrench',.1)
    c.vertices=np.repeat(c.vertices,2,axis=1)
    second,_,_=solve(t,required,moment,com,[c],700.,1.7,'minimum_contact_wrench',.1)
    np.testing.assert_allclose(first.force,second.force,atol=2e-5)
    np.testing.assert_allclose(first.moment,second.moment,atol=2e-5)


def test_ID_continuous_root_chart_crosses_source_pi_clamp_without_physical_change(tmp_path,monkeypatch):
    import opensim as o
    from motiogen.evalkit.x.opensim_io import export_loads,inverse_dynamics
    from motiogen.evalkit.x.storage import write_motion
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink()
    model=o.Model();mass=10.;radius=.5
    body=o.Body('body',mass,o.Vec3(radius,0,0),o.Inertia(1,2,3))
    joint=o.FreeJoint('root',model.getGround(),o.Vec3(0),o.Vec3(0),body,o.Vec3(0),o.Vec3(0));model.addBody(body);model.addJoint(joint)
    labels=['rx','ry','rz','tx','ty','tz']
    for i,name in enumerate(labels):joint.upd_coordinates(i).setName(name)
    yaw=joint.upd_coordinates(2);yaw.setRangeMin(-np.pi);yaw.setRangeMax(np.pi);yaw.setDefaultClamped(True)
    model.finalizeConnections();model.initSystem();model.printToXML(str(tmp_path/'source.osim'))
    t=np.linspace(0,1,101);omega=.1;angle=3.1+omega*t;q=np.zeros((len(t),6));q[:,2]=angle
    write_motion(tmp_path/'motion.mot',t,labels,q)
    point=np.stack([radius*np.cos(angle),radius*np.sin(angle),np.zeros(len(t))],axis=1)
    gravity=np.array([model.getGravity()[i] for i in range(3)])
    force=mass*(-omega**2*point-gravity)
    desc=dict(id='known_external_wrench',body='body',kind='hand',support='analytic_applied_wrench',assignment_evidence='known rigid-body centripetal force at COM; no torque about COM')
    valid=np.ones((len(t),1),bool)
    w=WrenchSeries(t,force[:,None],np.zeros((len(t),1,3)),point[:,None],valid,valid,[desc]).validate()
    _,xml=export_loads(w,tmp_path/'loads');_,_,values=inverse_dynamics(tmp_path/'source.osim',tmp_path/'motion.mot',xml,tmp_path/'id',[t[0],t[-1]])
    assert np.max(np.abs(values))<1e-4


def test_sparse_wrench_maps_with_rotating_frames_and_moving_reference():
    from motiogen.evalkit.x.solver import vertex_wrench_maps
    rng=np.random.default_rng(12);t=7;v=4
    vertices=rng.normal(size=(t,v,3));reference=rng.normal(size=(t,3))
    basis=Rotation.from_rotvec(rng.normal(size=(t,3))).as_matrix();local=rng.normal(size=(t,v,3))
    world=np.einsum('tij,tvj->tvi',basis,local)
    f,m=vertex_wrench_maps(vertices,reference,basis)
    np.testing.assert_allclose((f@local.ravel()).reshape(t,3),world.sum(axis=1),atol=1e-12)
    np.testing.assert_allclose((m@local.ravel()).reshape(t,3),np.cross(vertices-reference[:,None],world).sum(axis=1),atol=1e-12)


def test_sensor_assignment_sums_plates_but_never_splits_combined_support():
    from motiogen.evalkit.x.assignment import assign
    ref,_=source_pair();t=len(ref.times)
    a=assign(ref,np.tile([0,0],(t,1)),[ref.contacts[0]],np.ones((t,1),bool),np.ones(t,bool),np.zeros((t,1,3)),700.,'known same-foot crossing two plates')
    np.testing.assert_allclose(a.force[:,0],ref.force.sum(axis=1))
    np.testing.assert_allclose(a.moment[:,0],ref.about(np.zeros_like(ref.reference)).sum(axis=1))
    ambiguous=assign(ref,np.full((t,2),-2),ref.contacts,np.ones((t,2),bool),np.ones(t,bool),np.zeros((t,2,3)),700.,'two feet on unresolved combined sensors')
    assert not ambiguous.force_valid.any() and np.isnan(ambiguous.force).all()


def test_original_denominator_keeps_solver_failures():
    inventory=[dict(dataset='han', action='squat',condition='standard',original_id=str(i),segment_id=str(i),eligibility='eligible') for i in range(20)]
    inventory.append(dict(inventory[0],segment_id='alias'))
    results={str(i):dict(pass_numerical=True) for i in range(19)}
    results['alias']=dict(pass_numerical=True)
    group=aggregate(inventory,results)['groups'][0]
    assert group['eligible_original_records']==20 and group['passed_original_records']==19
    assert group['numerical_group_pass'] and group['fraction']==.95
    del results['18']
    assert not aggregate(inventory,results)['groups'][0]['numerical_group_pass']


def test_foot_balance_and_flight_and_hand_grasp():
    times=np.linspace(0,.1,5);n=len(times)
    description=dict(id='foot',body='foot',support='floor',kind='foot',contact_type='unilateral_region',assignment_evidence='synthetic fixture')
    vertices=np.tile([[-.2,0,-.1],[-.2,0,.1],[.2,0,.1],[.2,0,-.1]],(n,1,1))
    # Local z -> ground y, a proper rotation.
    basis=np.tile(np.array([[1.,0,0],[0,0,1],[0,-1,0]]),(n,1,1))
    contact=Contact(description,np.array([True,True,True,False,False]),np.zeros((n,3)),basis,vertices)
    target=np.zeros((n,3));target[:3,1]=500.;com=np.tile([.05,1.,0.],(n,1))
    prediction,rf,rm=solve(times,target,np.zeros_like(target),com,[contact],500.,1.7)
    np.testing.assert_allclose(rf,0,atol=.03);np.testing.assert_allclose(rm,0,atol=.03)
    np.testing.assert_allclose(prediction.force[3:],0,atol=1e-6)
    hand=Contact(dict(description,id='hand',kind='hand',contact_type='grasp'),np.ones(n,bool),np.zeros((n,3)),np.tile(np.eye(3),(n,1,1)))
    target[:]=[0,-100,0]
    p,rf,rm=solve(times,target,np.zeros_like(target),np.zeros_like(target),[hand],500,1.7)
    np.testing.assert_allclose(rf,0,atol=.001)
    assert p.metadata['unbounded_grasps']==['hand'] and not p.metadata['grasp_capacity_verified']


@pytest.mark.parametrize('case',['static','tilted','angular_acceleration'])
def test_opensim_id_applies_explicit_wrench_once(tmp_path, monkeypatch, case):
    import opensim as osim
    from motiogen.evalkit.x.opensim_io import export_loads, inverse_dynamics, reference_kinematics
    monkeypatch.chdir(tmp_path)
    osim.Logger.removeFileSink()
    model=osim.Model();model.setName('known_free_body');model.setGravity(osim.Vec3(0,-10,0))
    body=osim.Body('body',20.,osim.Vec3(0),osim.Inertia(1.,2.,3.,0.,0.,0.))
    joint=osim.FreeJoint('free',model.getGround(),osim.Vec3(0),osim.Vec3(0),body,osim.Vec3(0),osim.Vec3(0))
    model.addBody(body);model.addJoint(joint)
    for i,name in enumerate(['rx','ry','rz','tx','ty','tz']):joint.upd_coordinates(i).setName(name)
    # A real pre-existing 200 N force must be removed to avoid double counting.
    duplicate=osim.PrescribedForce();duplicate.setName('source_force');duplicate.setBodyName('/bodyset/body')
    duplicate.setForceIsInGlobalFrame(True)
    duplicate.setForceFunctions(osim.Constant(0.),osim.Constant(200.),osim.Constant(0.))
    duplicate.setPointFunctions(osim.Constant(0.),osim.Constant(0.),osim.Constant(0.))
    duplicate.setTorqueFunctions(osim.Constant(0.),osim.Constant(0.),osim.Constant(0.));model.addForce(duplicate)
    model.finalizeConnections();model.initSystem();model.printToXML(str(tmp_path/'source.osim'))
    times=np.linspace(0,.1,11);table=osim.TimeSeriesTable();table.setColumnLabels(['rx','ry','rz','tx','ty','tz'])
    for t in times:
        angles=[0.,.3,-.5] if case=='tilted' else [0.,0.,.5*1.7*t*t] if case=='angular_acceleration' else [0.,0.,0.]
        table.appendRow(float(t),osim.RowVector([*angles,.3,1.,.2]))
    table.addTableMetaDataString('inDegrees','no');osim.STOFileAdapter.write(table,str(tmp_path/'q.mot'))
    k=reference_kinematics(tmp_path/'source.osim',tmp_path/'q.mot')
    np.testing.assert_allclose(k['masses'],[20.]);np.testing.assert_allclose(k['centers'][:,0],np.tile([.3,1.,.2],(len(times),1)))
    valid=np.ones((len(times),1),bool)
    moment=np.zeros((len(times),1,3))
    if case=='angular_acceleration':moment[:,:,2]=3.*1.7
    p=WrenchSeries(times,np.tile([[[0.,200.,0.]]],(len(times),1,1)),moment,
        np.tile([[[.3,1.,.2]]],(len(times),1,1)),valid,valid,
        [dict(id='known',body='body',kind='hand',support='test',assignment_evidence='analytical')])
    _,xml=export_loads(p,tmp_path/'loads')
    _,labels,data=inverse_dynamics(tmp_path/'source.osim',tmp_path/'q.mot',xml,tmp_path/'id',(0.,.1))
    np.testing.assert_allclose(data,0,atol=1e-6)
    receipt=json.loads((tmp_path/'id/id.receipt.json').read_text())
    assert receipt['removed_original_forces'][0]['name']=='source_force'
