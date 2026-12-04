"""X5 semantics, access boundaries, and native reaction sanity checks."""
from pathlib import Path
import copy,json,hashlib
import numpy as np
import pytest
from motiogen.evalkit.alignment.core.s9_load_metrics import (numeric_csv,knee_channels,LBF_N,INLB_NM,relaxed_baseline,same_day_baseline,orthoload_identity,joint_reaction,support_reasons,require_gc,paired_metrics,wording)
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,read,verify,sealed


def test_protocol_registered_and_sha_locked_before_real_results():
    ref=read(OUT/'protocol/preregistration.json');verify(ref);p=read(ref)
    assert p['registered_before_any_real_JRF_or_L5_result']
    assert p['frozen']['J']['weight']==.0001 and p['frozen']['knee_max_degrees']==140
    assert not p['flags']['force_eligible'] and not p['flags']['X_qualified']
    assert p['engineering_bounds']['knee']['minimum_subjects']==4


def test_sha_lock_detects_content_change(tmp_path):
    p=tmp_path/'protocol.json';p.write_text('{"v":1}');ref=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest());verify(ref);p.write_text('{"v":2}')
    with pytest.raises(ValueError):verify(ref)


@pytest.mark.parametrize('ending',['\n','\r','\r\n'])
def test_csv_preserves_nonzero_clock_and_trailing_delimiters(ending):
    n,v=numeric_csv(ending.join(['Time(sec),Fx,Fy,Fz,Tx,Ty,Tz','2.3,1,2,3,4,5,6,','2.4,2,3,4,5,6,7,']).encode())
    x=knee_channels(n,v,representation='etibia_six_axis',units='lbf')
    np.testing.assert_array_equal(x['time'],[2.3,2.4]);np.testing.assert_allclose(x['axial'],np.array([3,4])*LBF_N)
    np.testing.assert_allclose(x['norm'],np.linalg.norm(v[:,1:4],axis=1)*LBF_N);np.testing.assert_allclose(x['moment'],v[:,4:7]*INLB_NM)


@pytest.mark.parametrize('labels',[['Sensor1','Sensor2','Sensor3','Sensor4'],['PM','AM','AL','PL']])
def test_four_cells_are_axial_only_not_vector_norm(labels):
    x=knee_channels(['time']+labels,np.array([[2,1,2,3,4],[3,2,3,4,5.]]),representation='four_axial_cells',units='lbf')
    assert x['force'] is None and x['norm'] is None
    np.testing.assert_allclose(x['medial'],[3*LBF_N,5*LBF_N]);np.testing.assert_allclose(x['axial'],[10*LBF_N,14*LBF_N])


@pytest.mark.parametrize('unit',['BW','kg','guess'])
def test_knee_unit_cannot_be_guessed(unit):
    with pytest.raises(ValueError):knee_channels([],np.zeros((2,1)),representation='etibia_six_axis',units=unit)


@pytest.mark.parametrize('trial',['jw_wpgait_10','sc_loadlegext1','dm_chairrise1','jw_staticsit1'])
def test_unmeasured_support_never_physical_zero(trial):
    assert support_reasons(trial,grf_present=True,has_complete_foot_assignment=True)


def test_gc_identity_before_any_path_resolution():
    for c,t in [('2','dm_ngait1'),('3','quarantined'),('9','jw_ngait1')]:
        with pytest.raises(PermissionError):require_gc(c,t,{'3':['sc_ngait1']})
    assert require_gc('3','sc_ngait1',{'3':['sc_ngait1']})=='SC'


@pytest.mark.parametrize('comment',['breathing deeply','stomach pulled in','back supported by a bench','moving head; looking up'])
def test_relaxed_title_does_not_override_documented_task(comment):
    assert not relaxed_baseline(['Standing relaxed'],[comment])[0]


def test_same_day_baseline_never_cross_day_or_patient_or_minimum():
    r=dict(patient='wp1',day='2010-05-29');base=dict(trial_id='b',patient='wp1',day='2010-05-29',baseline_qualified=True)
    assert same_day_baseline(r,[base])==[base]
    for other in [dict(base,patient='wp2'),dict(base,day='2010-05-28'),dict(base,baseline_qualified=False)]:
        with pytest.raises(ValueError):same_day_baseline(r,[other])
    assert orthoload_identity('wp1_290510_3_24')==('wp1','2010-05-29')
    with pytest.raises(PermissionError):orthoload_identity('agl_081298_3_10')


def test_joint_reaction_requires_joint_body_and_frame():
    labels=['knee_on_tibia_in_tibia_'+s for s in ('fx','fy','fz')];v=np.array([[0.,-100,0],[3,-4,0.]])
    r=joint_reaction(labels,v,'knee','tibia');np.testing.assert_allclose(r['compression'],[100,4]);np.testing.assert_allclose(r['norm'],[100,5])
    for wrong in ['hip','ground']:
        with pytest.raises(ValueError):joint_reaction(labels,v,wrong,'tibia')


def test_missing_or_constant_correlation_never_qualifies():
    b=read(ROOT/'config/evalkit_osim_alignment_v1/s9_load_protocol_v1.json')['engineering_bounds']['knee']
    m=paired_metrics(np.ones(20),np.ones(20),100.)
    assert m['pearson_r'] is None
    assert wording(m,b,eligible=True,coverage_complete=True)=='仅为 evalkit 测得量'


@pytest.mark.parametrize('path',['/synthetic/han/s003/payload','/synthetic/han/s005/x','/synthetic/han/s007/x','/synthetic/andy/541/data','/synthetic/Participant_5535/x','/synthetic/Benchmark/heldout/rows','/synthetic/grouvel/x','/synthetic/laas/x'])
def test_sealed_paths_rejected_lexically_without_probe(path):
    assert sealed(path)


def test_no_plate_footprint_is_only_conditional():
    from motiogen.evalkit.alignment.s9_load_observation import observe
    t=np.arange(5)*.01;foot=np.tile(np.array([[[-.2,0,-.1],[-.1,0,-.1],[-.2,0,.1],[-.1,0,.1]],[[.1,0,-.1],[.2,0,-.1],[.1,0,.1],[.2,0,.1]]]),(5,1,1,1))
    p=np.zeros((5,2,6));p[:,:,1]=100;cop=np.tile([[-.15,0,0],[.15,0,0]],(5,1,1))
    z=observe(t,foot,np.zeros((2,4)),p,cop)
    assert z['complete'].all() and not z['strict_complete'].any()


def test_native_joint_reaction_static_gravity(tmp_path):
    import opensim as osim
    from motiogen.evalkit.alignment.s9_load_native import storage,read_storage
    osim.Logger.removeFileSink();model=osim.Model();model.setName('synthetic_reaction');model.setGravity(osim.Vec3(0,-9.80665,0));body=osim.Body('shank',10.,osim.Vec3(0,-.1,0),osim.Inertia(.1,.1,.1));joint=osim.PinJoint('hinge',model.getGround(),osim.Vec3(0),osim.Vec3(0),body,osim.Vec3(0),osim.Vec3(0));joint.updCoordinate().setName('angle');model.addBody(body);model.addJoint(joint);model.finalizeConnections();model.printToXML(str(tmp_path/'model.osim'))
    t=np.arange(11)*.01;storage(tmp_path/'q.mot',t,['angle'],np.zeros((len(t),1)))
    jr=osim.JointReaction();jr.setName('jrf');arr=osim.ArrayStr();arr.append('child');jr.setInFrame(arr);jr.setOnBody(arr)
    tool=osim.AnalyzeTool();tool.setName('test');tool.setModelFilename(str(tmp_path/'model.osim'));tool.setCoordinatesFileName(str(tmp_path/'q.mot'));tool.setInitialTime(0);tool.setFinalTime(.1);tool.setLowpassCutoffFrequency(-1);tool.setResultsDir(str(tmp_path));tool.getAnalysisSet().cloneAndAppend(jr);tool.printToXML(str(tmp_path/'setup.xml'));assert osim.AnalyzeTool(str(tmp_path/'setup.xml')).run()
    p=next(tmp_path.glob('*ReactionLoads.sto'));tt,n,v=read_storage(p);r=joint_reaction(n,v,'hinge','shank');np.testing.assert_allclose(r['force'],np.tile([0,98.0665,0],(len(tt),1)),atol=1e-8)


def test_native_SO_failures_deduplicate_timestamps_not_warnings():
    from motiogen.evalkit.alignment.core.s9_load_metrics import so_failed_times
    text='OPTIMIZATION FAILED\nThe optimizer could not find a solution at time = 1.2.\nThe optimizer could not find a solution at time = 1.2.\n'
    np.testing.assert_array_equal(so_failed_times(text),[1.2])


def test_EMG_clock_bandwidth_and_timing_only():
    from motiogen.evalkit.alignment.core.s9_load_metrics import emg_envelope,timing_description
    t=np.arange(2400)/1200;x=np.sin(2*np.pi*100*t)*(1+.5*np.sin(2*np.pi*t));e=emg_envelope(t,x)
    assert e.shape==x.shape and np.isfinite(e).all()
    d=timing_description(t,e,e);assert d['pearson_r']>1-1e-12 and d['peak_difference_s']==0
    with pytest.raises(ValueError):emg_envelope(np.arange(200)/100,np.ones(200))


def test_missing_knee_metric_never_qualifies():
    b=read(ROOT/'config/evalkit_osim_alignment_v1/s9_load_protocol_v1.json')['engineering_bounds']['knee']
    assert wording(dict(rmse_bw=0,peak_error_bw=0,peak_relative_error=None),b,eligible=True,coverage_complete=True)=='仅为 evalkit 测得量'


def test_independent_swing_observation_resolves_single_loaded_plate_without_footprint():
    from motiogen.evalkit.alignment.s9_load_observation import observe
    t=np.arange(6)*.01;shape=np.array([[[-.2,0,-.1],[-.1,0,-.1],[-.2,0,.1],[-.1,0,.1]],[[.1,.1,-.1],[.2,.1,-.1],[.1,.1,.1],[.2,.1,.1]]]);foot=np.tile(shape,(6,1,1,1))
    plate=np.zeros((6,1,6));plate[:,:,1]=100;cop=np.zeros((6,1,3))
    z=observe(t,foot,np.zeros((2,4)),plate,cop)
    assert z['strict_complete'].all() and np.all(z['contact_code']==[1,0])
    assert np.all(z['gold'][:,1]==0)
    foot[:,1,:,1]=0;z=observe(t,foot,np.zeros((2,4)),plate,cop)
    assert not z['strict_complete'].any()


def test_all_derived_models_preserve_muscle_physiology_and_registered_domain(tmp_path):
    import xml.etree.ElementTree as ET
    from motiogen.evalkit.alignment.core.handoff_contract import verify_model
    for m in read(OUT/'models_gauge_v2/registry.json'):
        proof=read(m['provenance']);verify(proof['source']);verify(m['model']);base=ET.parse(proof['source']['path']).getroot();new=ET.parse(m['model']['path']).getroot()
        import opensim as osim
        osim.Logger.removeFileSink()
        def physiology(path):
            native=osim.Model(str(path));ms=native.getMuscles()
            getters=('getMaxIsometricForce','getOptimalFiberLength','getTendonSlackLength','getPennationAngleAtOptimalFiberLength','getMaxContractionVelocity')
            return {ms.get(i).getName():[getattr(ms.get(i),k)() for k in getters] for i in range(ms.getSize())}
        copy_path=tmp_path/'source.osim';copy_path.write_bytes(Path(proof['source']['path']).read_bytes());verify(dict(path=str(copy_path),sha256=proof['source']['sha256']))
        assert physiology(copy_path)==physiology(m['model']['path'])
        assert not verify_model(m['model']['path'],read(m['model_contract']))
        assert abs(sum(float(x.findtext('mass')) for x in new.iter('Body'))-m['mass'])<1e-6
        for R in proof['surface_to_native_minimum_rotations'].values():
            R=np.asarray(R);np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12);assert np.linalg.det(R)>1-1e-12


def test_derived_geometry_FK_matches_native_OpenSim():
    from motiogen.evalkit.alignment.core.target_kinematics import TargetFK,NativeTarget
    for m in read(OUT/'models_gauge_v2/registry.json'):
        fk=TargetFK(m['model'],read(m['model_contract']));x=np.tile([fk.defaults[fk.index[n]] for n in fk.free],(2,1));x[1,fk.fi['knee_angle_l']]=.7;x[1,fk.fi['hip_flexion_r']]=.2
        rr,pp=fk.forward(x);names=[n for n in rr if n!="ground"];native=NativeTarget(m['model'],fk.names);T=native.evaluate(fk.full_coordinates(x),names)
        for j,n in enumerate(names):
            np.testing.assert_allclose(T[:,j,:3,3],pp[n],atol=1e-12,rtol=0)
            np.testing.assert_allclose(T[:,j,:3,:3],rr[n],atol=1e-12,rtol=0)


def test_native_JRF_external_force_response_in_ground_frame(tmp_path):
    import opensim as osim
    from motiogen.evalkit.alignment.s9_load_native import storage,read_storage,external_loads
    osim.Logger.removeFileSink();model=osim.Model();model.setGravity(osim.Vec3(0,-9.80665,0))
    for side in ('l','r'):
        b=osim.Body('calcn_'+side,10.,osim.Vec3(0,-.1,0),osim.Inertia(.1,.1,.1));j=osim.PinJoint('hinge_'+side,model.getGround(),osim.Vec3(0),osim.Vec3(0),b,osim.Vec3(0),osim.Vec3(0));j.updCoordinate().setName('q_'+side);model.addBody(b);model.addJoint(j)
    model.finalizeConnections();model.printToXML(str(tmp_path/'model.osim'));t=np.arange(11)*.01;storage(tmp_path/'q.mot',t,['q_l','q_r'],np.zeros((11,2)));w=np.zeros((11,2,6));w[:,:,1]=98.0665;w[:,0,0]=12;w[:,1,0]=-3;external_loads(tmp_path,t,w)
    jr=osim.JointReaction();jr.setName('jrf');a=osim.ArrayStr();a.append('child');jr.setInFrame(a);jr.setOnBody(a)
    tool=osim.AnalyzeTool();tool.setName('response');tool.setModelFilename(str(tmp_path/'model.osim'));tool.setCoordinatesFileName(str(tmp_path/'q.mot'));tool.setExternalLoadsFileName(str(tmp_path/'grf.xml'));tool.setInitialTime(0);tool.setFinalTime(.1);tool.setLowpassCutoffFrequency(-1);tool.setResultsDir(str(tmp_path));tool.getAnalysisSet().cloneAndAppend(jr);tool.printToXML(str(tmp_path/'setup.xml'));assert osim.AnalyzeTool(str(tmp_path/'setup.xml')).run()
    tt,n,v=read_storage(tmp_path/'response_jrf_ReactionLoads.sto')
    for side,fx in [('l',-12),('r',3)]:np.testing.assert_allclose(joint_reaction(n,v,'hinge_'+side,'calcn_'+side)['force'],np.tile([fx,0,0],(len(tt),1)),atol=1e-8)


def test_native_JRF_uses_force_file_as_newtons_not_controls(tmp_path):
    import opensim as osim
    from motiogen.evalkit.alignment.s9_load_native import storage,read_storage
    osim.Logger.removeFileSink();model=osim.Model();model.setGravity(osim.Vec3(0,-9.80665,0));b=osim.Body('shank',10.,osim.Vec3(0,-.1,0),osim.Inertia(.1,.1,.1));j=osim.PinJoint('hinge',model.getGround(),osim.Vec3(0),osim.Vec3(0),b,osim.Vec3(0),osim.Vec3(0));j.updCoordinate().setName('q');model.addBody(b);model.addJoint(j)
    pull=osim.PathActuator();pull.setName('pull');pull.setOptimalForce(7.);pull.addNewPathPoint('origin',model.getGround(),osim.Vec3(0,1,0));pull.addNewPathPoint('insertion',b,osim.Vec3(0,-.1,0));model.addForce(pull);model.finalizeConnections();model.printToXML(str(tmp_path/'model.osim'))
    t=np.arange(11)*.01;storage(tmp_path/'q.mot',t,['q'],np.zeros((11,1)));storage(tmp_path/'force.sto',t,['pull'],np.full((11,1),30.))
    jr=osim.JointReaction();jr.setName('jrf');jr.setForcesFileName(str(tmp_path/'force.sto'));a=osim.ArrayStr();a.append('child');jr.setInFrame(a);jr.setOnBody(a)
    tool=osim.AnalyzeTool();tool.setName('forcefile');tool.setModelFilename(str(tmp_path/'model.osim'));tool.setCoordinatesFileName(str(tmp_path/'q.mot'));tool.setInitialTime(0);tool.setFinalTime(.1);tool.setLowpassCutoffFrequency(-1);tool.setResultsDir(str(tmp_path));tool.getAnalysisSet().cloneAndAppend(jr);tool.printToXML(str(tmp_path/'setup.xml'));assert osim.AnalyzeTool(str(tmp_path/'setup.xml')).run()
    tt,n,v=read_storage(tmp_path/'forcefile_jrf_ReactionLoads.sto');np.testing.assert_allclose(joint_reaction(n,v,'hinge','shank')['force'],np.tile([0,68.0665,0],(len(tt),1)),atol=1e-8)


def test_native_JRF_nonzero_input_coordinates_are_radians(tmp_path):
    import opensim as osim
    from motiogen.evalkit.alignment.s9_load_native import storage,read_storage
    osim.Logger.removeFileSink();model=osim.Model();model.setGravity(osim.Vec3(0,-9.80665,0))
    # COM at the pin leaves zero gravity moment at every angle. The reaction
    # is exactly body weight in ground; a pi/2 rotation changes its child axes.
    body=osim.Body('shank',10.,osim.Vec3(0),osim.Inertia(.1,.1,.1))
    joint=osim.PinJoint('hinge',model.getGround(),osim.Vec3(0),osim.Vec3(0),body,osim.Vec3(0),osim.Vec3(0));joint.updCoordinate().setName('q');model.addBody(body);model.addJoint(joint);model.finalizeConnections();model.printToXML(str(tmp_path/'model.osim'))
    t=np.arange(11)*.01;storage(tmp_path/'q.mot',t,['q'],np.full((11,1),np.pi/2),degrees=False)
    jr=osim.JointReaction();jr.setName('jrf');a=osim.ArrayStr();a.append('child');jr.setInFrame(a);jr.setOnBody(a)
    tool=osim.AnalyzeTool();tool.setName('radians');tool.setModelFilename(str(tmp_path/'model.osim'));tool.setCoordinatesFileName(str(tmp_path/'q.mot'));tool.setInitialTime(0);tool.setFinalTime(.1);tool.setLowpassCutoffFrequency(-1);tool.setResultsDir(str(tmp_path));tool.getAnalysisSet().cloneAndAppend(jr);tool.printToXML(str(tmp_path/'setup.xml'));assert osim.AnalyzeTool(str(tmp_path/'setup.xml')).run()
    tt,n,v=read_storage(tmp_path/'radians_jrf_ReactionLoads.sto');np.testing.assert_allclose(joint_reaction(n,v,'hinge','shank')['force'],np.tile([98.0665,0,0],(len(tt),1)),atol=1e-8)


def test_bypassing_launcher_rejects_before_file_IO(monkeypatch):
    from motiogen.evalkit.alignment import s9_load_access as a
    monkeypatch.setenv('X4_TRACED','0')
    monkeypatch.setattr(Path,'read_text',lambda *args,**kwargs:pytest.fail('unexpected path access'))
    with pytest.raises(RuntimeError,match='traced_guarded'):a.read('/synthetic/unauthorized.json')


def test_installed_guard_rejects_open_metadata_and_enumeration_before_IO():
    import os
    target=Path('/synthetic/han/s003/payload')
    for operation in (target.read_bytes,target.stat,lambda:os.scandir(target)):
        with pytest.raises(PermissionError,match='sealed_path_before_resolution'):operation()


def test_syscall_audit_counts_native_append_and_never_probes_logged_target(tmp_path,monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'python/scripts'))
    from s9_load_access_audit import audit_trace
    target='/opt/test-only-install/opensim.log'
    trace=tmp_path/'synthetic.trace'
    trace.write_text('42 openat(3</opt/test-only-install>, "opensim.log", O_WRONLY|O_CREAT|O_APPEND, 0666 <unfinished ...>\n'
                     '42 <... openat resumed>) = 9</opt/test-only-install/opensim.log>\n'
                     '42 openat(AT_FDCWD, "/opt/test-only-install/failed.log", O_WRONLY|O_CREAT, 0666) = -1 EACCES (Permission denied)\n')
    original=Path.open
    def only_trace(path,*args,**kwargs):
        assert path==trace,'audit must only read its receipt, never a logged path'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',only_trace)
    row=audit_trace(trace)
    assert row['violations']==[dict(syscall='openat',path=target,reason='write outside task output')]
    assert row['unresolved_calls']==0 and row['reconstructed_unfinished_calls']==1


@pytest.mark.parametrize('rate',[1000,1200])
def test_native_antialias_preserves_clock_DC_air_and_rejects_folded_noise(rate):
    from motiogen.evalkit.alignment.core.s9_load_resampling import native_wrench_to_grid
    t=2.137+np.arange(2*rate+1)/rate;w=np.zeros((len(t),2,6))
    w[:,0,1]=700+20*np.sin(2*np.pi*242*(t-t[0]));w[:,0,0]=30*np.sin(2*np.pi*3*(t-t[0]))
    grid=np.arange(np.ceil(t[0]*250),np.floor(t[-1]*250)+1)/250
    out,edge,receipt=native_wrench_to_grid(np.round(t,6),w,(t[0]+.1,t[-1]-.1),grid,rate)
    good=np.isfinite(out).all((1,2))&~edge
    assert np.std(out[good,0,1]-700)<.1 and abs(np.mean(out[good,0,1])-700)<.1
    assert np.sqrt(np.mean((out[good,0,0]-30*np.sin(2*np.pi*3*(grid[good]-t[0])))**2))<.05
    np.testing.assert_array_equal(out[good,1],np.zeros((good.sum(),6)))
    assert receipt['source_first_s']>2 and not receipt['clock_shift_fitted']
    aliased=np.interp(grid[good],t,w[:,0,1])-700
    assert np.std(aliased)>10


def test_native_antialias_never_crosses_unknown_interval():
    from motiogen.evalkit.alignment.core.s9_load_resampling import native_wrench_to_grid
    t=np.arange(1001)/1000;w=np.full((len(t),6),np.nan);w[(t>=.2)&(t<=.8)]=500;grid=np.arange(251)/250
    out,_,_=native_wrench_to_grid(t,w,(.2,.8),grid,1000)
    assert np.isnan(out[(grid<.2)|(grid>.8)]).all()
    np.testing.assert_allclose(out[(grid>=.2)&(grid<=.8)],500,atol=1e-8)
    with pytest.raises(ValueError,match='outside_observed_clock'):native_wrench_to_grid(t,w,(-.1,.8),grid,1000)
    w[500]=np.nan
    with pytest.raises(ValueError,match='unknown_native'):native_wrench_to_grid(t,w,(.2,.8),grid,1000)


def test_antialias_common_context_preserves_gaps_and_short_windows():
    from motiogen.evalkit.alignment.core.s9_load_resampling import comparison_context
    mask=np.ones(200,bool);mask[100:102]=False;edge=np.zeros(200,bool);edge[50]=True
    context=comparison_context(mask,edge)
    assert context.sum()==81 and not context[50] and not context[100:102].any()
    assert not comparison_context(np.ones(58,bool),np.zeros(58,bool)).any()
