"""X3 source/dynamics contracts, including actual no-open rejection probes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from motiogen.evalkit.alignment.s8_core1_access import ROOT, OUT, PRIOR, ACTORS, require_actor, read, source_root
from motiogen.evalkit.alignment.s8_core1_c3d import BASIS, calibrate_analog, plate_frame, decode
from motiogen.evalkit.alignment.s8_core1_models import derive_xml, geometry_xml
from motiogen.evalkit.alignment.core.s8_core1_math import (shift_moment, runs, matched, derivatives,
    antialias_native, band_energy, G)


@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007',
    'andy/541','andy/5535','andy/9266','andy/9875',
    *['bvh/Television_AssemblyPackaging/S0'+str(i) for i in range(1,6)]])
def test_sealed_actor_rejected_before_source_path(actor,monkeypatch):
    def fail(*args,**kwargs): raise AssertionError('path was touched')
    monkeypatch.setattr(Path,'resolve',fail);monkeypatch.setattr(Path,'stat',fail)
    with pytest.raises(PermissionError): source_root(actor)


@pytest.mark.parametrize('operation', ['open','stat','lstat','listdir','scandir','readlink'])
def test_runtime_seal_no_syscall_to_real_heldout(operation):
    code="""
import os
from motiogen.evalkit.alignment.s8_core1_access import install_guard
install_guard()
operation=%r
fn=open if operation=='open' else getattr(os,operation)
try: fn('/raw/s003/never_probe_this.c3d')
except PermissionError: print('denied_before_IO')
else: raise AssertionError('seal bypass')
""" % operation
    r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert r.returncode==0 and r.stdout.strip()=='denied_before_IO',r.stderr


def test_sealed_symlink_and_external_write(tmp_path):
    alias=tmp_path/'alias'
    code="""
from pathlib import Path
from motiogen.evalkit.alignment.s8_core1_access import install_guard
import os
original_lstat=os.lstat
def checked_lstat(p,*a,**kw):
 if str(p).startswith('/synthetic'):raise AssertionError('symlink target was probed')
 return original_lstat(p,*a,**kw)
os.lstat=checked_lstat
install_guard()
for p in [%r,'/synthetic/forbidden_output/should_never_exist']:
 try: open(p,'rb' if 'alias' in p else 'w')
 except PermissionError: pass
 else: raise AssertionError('boundary bypass')
""" % str(alias)
    # The outer child creates/removes a dangling synthetic symlink without
    # probing its target. The inner child installs the production guard.
    outer="import os,subprocess,sys; os.symlink('/synthetic/s005/sealed.c3d',%r); r=subprocess.run([sys.executable,'-B','-c',%r]); os.unlink(%r); sys.exit(r.returncode)" % (str(alias),code,str(alias))
    r=subprocess.run([sys.executable,'-B','-c',outer],capture_output=True,text=True)
    assert r.returncode==0,r.stderr


def test_type4_crosstalk_scaling_and_noncontiguous_channels():
    raw=np.arange(16,dtype=float).reshape(2,8)
    offset=np.arange(8)*.2;scale=np.arange(8)+1.
    channels=np.array([[7,1,3,0,5,6]])
    cal=np.eye(6)[None];cal[0,0,1]=.4;cal[0,4,2]=-.2
    analog,wrench=calibrate_analog(raw,offset,scale,.5,channels,cal)
    for t in range(2):
        expected=np.array([(raw[t,j]-offset[j])*scale[j]*.5 for j in channels[0]])
        np.testing.assert_allclose(wrench[t,0],cal[0]@expected,atol=1e-12)
    with pytest.raises(ValueError):calibrate_analog(raw,offset,scale,1.,np.array([[0]*6]),cal)


def test_plate_axes_units_and_wrench_transport():
    corners=np.array([[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0.]])
    np.testing.assert_allclose(plate_frame(corners),np.eye(3))
    np.testing.assert_allclose(BASIS@np.array([0,0,100.]),[0,100,0])
    F=np.array([12.,500.,-8.]);old=np.array([.4,.1,-.3]);new=np.array([-.2,.05,.7]);M=np.array([2.,3.,4.])
    moved=shift_moment(F,M,old,new)
    np.testing.assert_allclose(shift_moment(F,moved,new,old),M,atol=1e-12)
    # Independent virtual power: v_old=v_new+omega x (old-new).
    omega=np.array([.2,-.4,.7]);v=np.array([.1,.3,-.2])
    assert np.isclose(F@(v+np.cross(omega,old-new))+M@omega,F@v+moved@omega)


@pytest.mark.parametrize('sid',['s001','s002','s004','s006'])
def test_original_c3d_clock_and_frozen_R_K_exact_match(sid):
    reg=read(OUT/'registration.json');r=next(x for x in reg['records'] if x['actor_id']=='han/'+sid and x['states'])
    d=decode(r['source']['path'])
    with np.load(r['states']['path'],allow_pickle=False) as z:np.testing.assert_array_equal(d['time'],z['time'])
    assert len(d['native_time'])==8*len(d['time'])
    np.testing.assert_allclose(d['native_time'][::8],d['time'],atol=1e-13,rtol=0)
    np.testing.assert_allclose(shift_moment(d['force_N'],d['moment_origin_Nm'],np.zeros(3),d['cop_m']),d['free_moment_Nm'],equal_nan=True)


def test_original_denominators_and_aliases_retained():
    reg=read(OUT/'registration.json')
    assert len(reg['records'])==253 and len({r['motion_id'] for r in reg['records']})==253
    assert sum(r['states'] is not None for r in reg['records'])==245
    assert sum(r['expected_frames'] or 0 for r in reg['records'])==936416
    assert sum(r['k_disposition']=='quarantined' for r in reg['records'])==7
    assert sum(r['k_disposition']=='unscored_nonisomorphic' for r in reg['records'])==1


@pytest.mark.parametrize('actor',ACTORS)
def test_mass_inertia_and_geometry_derivation(actor):
    reg=read(OUT/'registration.json');a=next(r for r in reg['actors'] if r['actor_id']==actor)
    scales={'femur_l':1.2,'femur_r':.8}
    t,rows,m=derive_xml(a['model']['path'],a['mass_kg'],scales)
    assert abs(sum(r['mass_after_kg'] for r in rows)-a['mass_kg'])<1e-6
    assert geometry_xml(ET.parse(a['model']['path']))==geometry_xml(t)
    for r in rows:
        np.testing.assert_allclose(r['COM_after_m'],np.array(r['COM_before_m'])*r['scale'])
        np.testing.assert_allclose(r['inertia_after_kgm2'],np.array(r['inertia_before_kgm2'])*(a['mass_kg']/m)*r['scale']**2)


@pytest.mark.parametrize('cutoff',[None,6.,10.,15.])
def test_matched_operator_and_unknown_gap_isolation(cutoff):
    t=np.arange(1000)/250.;q=np.c_[np.sin(t),np.cos(t)];x=np.stack([q,q],1)
    valid=np.ones(1000,bool);valid[400:500]=False
    a,b,m=matched(q,x,valid,cutoff)
    np.testing.assert_allclose(a,b[:,0],equal_nan=True)
    q[500:]+=99999;x[500:]+=99999
    c,d,n=matched(q,x,valid,cutoff)
    np.testing.assert_array_equal(a[:400],c[:400]);np.testing.assert_array_equal(b[:400],d[:400])
    assert not m[400:500].any() and np.isnan(a[400:500]).all()
    short=np.ones(30,bool);assert not matched(q[:30],x[:30],short,cutoff)[2].any()


def test_antialias_gap_isolation_and_native_extent():
    v=np.ones((8000,2,6));ok=np.ones(1000,bool);ok[450:550]=False
    a,m=antialias_native(v,ok);v[4400:]*=100
    b,n=antialias_native(v,ok)
    np.testing.assert_array_equal(a[:450],b[:450]);assert not m[440:560].any()
    np.testing.assert_allclose(a[m],1.,atol=1e-12)
    with pytest.raises(ValueError):antialias_native(v[:-1],ok)


def test_segment_derivative_never_crosses_gap():
    t=np.arange(100)/250.;q=t[:,None]**2;mask=np.ones(100,bool);mask[40:60]=False
    v,a=derivatives(q,t,mask);q[60:]+=10000
    vv,aa=derivatives(q,t,mask)
    np.testing.assert_array_equal(a[:40],aa[:40]);assert np.isnan(a[40:60]).all()
    np.testing.assert_allclose(a[2:38],2.,atol=1e-10)


def test_parseval_dc_and_three_bands():
    t=np.arange(1000)/250.;x=np.c_[np.ones(1000)*2,np.sin(2*np.pi*8*t),np.sin(2*np.pi*20*t)]
    d=band_energy(x,np.ones(1000,bool))
    np.testing.assert_allclose(d['band_sum_squares'],[4000,500,500],atol=1e-8)
    assert np.isclose(d['dc_sum_squares'],4000)
    assert np.isclose(d['fluctuation_sum_squares'],1000)


def test_native_external_force_and_virtual_power_root_mapping():
    from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
    reg=read(OUT/'registration.json');a=reg['actors'][0]
    row=next(r for r in reg['records'] if r['actor_id']==a['actor_id'] and r['states'])
    with np.load(row['states']['path'],allow_pickle=False) as z:names=z['coordinate_names'].tolist();q=z['q'][0].copy()
    engine=NativeClosure(a['model']['path'],names);zero=np.zeros(len(q))
    for v in ([0.,0.,0.],[.2,.3,.5]):
        for n,x in zip(('pelvis_tilt','pelvis_list','pelvis_rotation'),v):q[names.index(n)]=x
        com,_=engine.geometry(q)
        mass=sum(engine.bodies[n].getMass() for n in engine.bodies)
        F=np.array([0.,mass*G,0.]);w=np.tile(np.r_[F/2,np.cross(com,F/2)],(2,1))
        _,f,m=engine.solve(q,zero,zero,w)
        np.testing.assert_allclose(f,0.,atol=1e-7);np.testing.assert_allclose(m,0.,atol=1e-7)
        w[0,3:]+=[3.,4.,5.]
        _,f,mm=engine.solve(q,zero,zero,w)
        np.testing.assert_allclose(f,0.,atol=1e-7);np.testing.assert_allclose(mm,[-3.,-4.,-5.],atol=1e-7)
    with pytest.raises(ValueError,match='unknown_wrench'):engine.solve(q,zero,zero,np.full((2,6),np.nan))


def test_protocol_does_not_promote_qualification():
    d=read(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_protocol_v1.json')
    assert d['timing']['full_estimate_limit_seconds']==7200
    assert d['actors']==list(ACTORS)
    assert not d['force_eligible'] and not d['X_qualified'] and not d['X_pred']


def contact_fixture():
    from motiogen.evalkit.alignment.s8_core1_source import FOOT
    n=400;angles=np.arange(8)*np.pi/4
    sites=np.c_[.1*np.cos(angles),np.ones(8)*.05,.15*np.sin(angles)]
    points=np.broadcast_to(np.concatenate([sites,sites+[1,0,0]]),(n,16,3)).copy()
    corners=np.array([[[-.3,0,-.3],[.3,0,-.3],[.3,0,.3],[-.3,0,.3]]])+np.arange(5)[:,None,None]*np.array([1,0,0])
    f=np.zeros((n*8,5,3));f[:,:2,1]=300
    return dict(time=np.arange(n)/250,points=points,names=np.array([s+'_'+k for s in ('l','r') for k in FOOT]),
        corners_m=corners,force_N=f,moment_origin_Nm=np.zeros_like(f))


def test_single_feet_assigned_and_native_last_cell_unknown():
    from motiogen.evalkit.alignment.s8_core1_source import association
    d=contact_fixture();e=association(d,None,'squat')
    assert np.all(e['native_contact_code'][:-8]==2)
    assert np.all(e['native_contact_code'][-8:]==0)
    assert np.isnan(e['native_foot_wrench'][-8:]).all()
    np.testing.assert_allclose(e['native_foot_wrench'][:-8,:,1],300)


@pytest.mark.parametrize('problem',['shared','chair','dog','nonfinite','offboard'])
def test_unknown_support_is_never_zero(problem):
    from motiogen.evalkit.alignment.s8_core1_source import association
    d=contact_fixture();action=problem if problem in ('chair','dog') else 'squat'
    if problem=='shared':d['points'][:,8:,0]-=1
    if problem=='offboard':d['points'][:,8:,0]+=10
    if problem=='nonfinite':d['force_N'][:]=np.nan
    e=association(d,None,action)
    assert not e['complete_cell'].any() and np.isnan(e['native_foot_wrench']).all()
    if problem=='shared':assert e['shared_board'].all()


def test_optical_air_and_force_conflict_are_separate():
    from motiogen.evalkit.alignment.s8_core1_source import association,optical_air
    d=contact_fixture();base=d['points'][0,:8].copy();sites=base-base.mean(0)
    vertices=sites.copy();vertices[:,1]=-.05
    foot=dict(sites_m=sites.tolist(),vertices_m=vertices.tolist(),static_noise_m=0.)
    d['points'][:,:,1]+=.3
    a=optical_air(d['points'][:,:8],foot);assert a['air'].all()
    e=association(d,dict(feet={'l':foot,'r':foot}),'jumpingjack')
    assert e['hard_conflict'].all() and not e['complete_cell'].any()
    d['force_N'][:]=0
    e=association(d,dict(feet={'l':foot,'r':foot}),'jumpingjack')
    assert (e['native_contact_code'][:-8]==1).all()
    assert (e['native_foot_wrench'][:-8]==0).all()


def test_cop_distance_is_euclidean_not_infinite_halfplane():
    from motiogen.evalkit.alignment.s8_core1_source import polygon_distance
    square=np.array([[0,0],[1,0],[1,1],[0,1.]])
    assert polygon_distance(square,[.2,.3])==0
    assert np.isclose(polygon_distance(square,[2,2]),np.sqrt(2))


@pytest.mark.parametrize('actor',ACTORS)
def test_derived_native_FK_receipt_all_bodies_and_mass(actor):
    receipts=[read(r) for r in read(OUT/'model_registry.json')['actors']]
    r=next(r for r in receipts if r['actor_id']==actor)
    assert r['native_FK_max_m']<1e-12 and r['native_FK_bodies']==22
    assert abs(r['derived_mass_kg']-r['target_mass_kg'])<1e-6
    assert r['knee_max_deg']==140 and r['subtalar_locked']
    assert not r['inertia_verified'] and not r['force_eligible']


def test_interval_ledger_covers_unknown_gaps_and_multiple_reasons():
    from motiogen.evalkit.alignment.s8_core1_source import association
    from motiogen.evalkit.alignment.s8_core1_interface import interval_ledger
    d=contact_fixture(); e=association(d,None,'chair'); n=len(d['time'])
    z=d|e|dict(native_time=np.arange(n*8)/2000,q_valid=np.ones(n,bool),eligible=np.zeros(n,bool))
    r=interval_ledger({},z)
    assert len(r['interval_ids'])==n
    assert sum(v['optical_end_exclusive']-v['optical_start'] for v in r['intervals'])==n
    assert r['reason_frames']['unmeasured_nonfoot_support_possible']==n
    assert r['bucket_flags']==[2,3,4]
    assert all(not v['source_eligible'] for v in r['intervals'])


def test_export_native_external_loads_world_origin_roundtrip(tmp_path):
    import importlib.util
    import opensim as o
    spec=importlib.util.spec_from_file_location('x3_closure_entry',ROOT/'python/scripts/s8_core1_closure.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    t=3.2+np.arange(80)/250.;q=np.zeros((80,2));w=np.zeros((80,2,6))
    w[:]=np.array([[2.,300.,4.,5.,6.,7.],[-3.,200.,-8.,9.,-10.,11.]])
    valid=np.ones(80,bool);valid[30:50]=False
    refs=module.export_segments(tmp_path,t,q,w,valid,['a','b'])
    assert len(refs)==2
    for ref in refs:
        loads=o.ExternalLoads(ref['external_loads']['path'],True)
        data=o.Storage(ref['wrenches']['path'])
        loads.setDataFileName(ref['wrenches']['path'])
        model=o.Model(read(OUT/'registration.json')['actors'][0]['model']['path'])
        model.addModelComponent(loads);model.initSystem()
        assert loads.getSize()==2
        for foot in range(2):
            force=loads.get(foot);force.setDataSource(data)
            time=float(t[ref['first_frame']+5])
            actual=np.r_[[force.getForceAtTime(time).get(i) for i in range(3)],
                         [force.getTorqueAtTime(time).get(i) for i in range(3)]]
            np.testing.assert_allclose(actual,w[0,foot],atol=1e-12)
            np.testing.assert_allclose([force.getPointAtTime(time).get(i) for i in range(3)],0,atol=1e-12)


def test_native_dynamic_root_force_matches_independent_COM_acceleration():
    from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
    reg=read(OUT/'registration.json');a=reg['actors'][0]
    row=next(r for r in reg['records'] if r['actor_id']==a['actor_id'] and r['states'])
    with np.load(row['states']['path'],allow_pickle=False) as z:names=z['coordinate_names'].tolist();q=z['q'][0].copy()
    engine=NativeClosure(a['model']['path'],names);qd=np.zeros(len(q));qdd=qd.copy()
    ids=engine.root_indices
    q[ids[:3]]=[.2,.3,.5];qd[ids]=[.5,-.4,.2,.1,-.2,.3];qdd[ids]=[.4,.5,-.3,.7,-.6,.2]
    dt=1e-4
    p=engine.geometry(q+qd*dt+.5*qdd*dt**2)[0]
    m=engine.geometry(q-qd*dt+.5*qdd*dt**2)[0]
    center=engine.geometry(q)[0];acc=(p+m-2*center)/dt**2
    mass=sum(b.getMass() for b in engine.bodies.values())
    _,force,_=engine.solve(q,qd,qdd,np.zeros((2,6)))
    np.testing.assert_allclose(force,mass*(acc+np.array([0,G,0])),atol=1e-4,rtol=1e-6)


def test_matched_filter_overshoot_is_retained_not_clipped():
    q=np.zeros((500,1));q[150:350]=1
    a,_,valid=matched(q,np.repeat(q[:,None],2,axis=1),np.ones(500,bool),6.)
    assert a[valid].max()>1 and a[valid].min()<0


def test_disposable_output_symlink_removal_preserves_frozen_target(tmp_path):
    from motiogen.evalkit.alignment.s8_core1_access import asset
    target=read(OUT/'registration.json')['actors'][0]['model']['path']
    before=asset(target);alias=tmp_path/'disposable_alias.osim'
    alias.symlink_to(target);alias.unlink()
    assert asset(target)==before and not alias.exists()


def test_syscall_audit_reconstructs_child_calls_and_distinguishes_link_source(tmp_path):
    import importlib.util
    spec=importlib.util.spec_from_file_location('x3_access_entry',ROOT/'python/scripts/s8_core1_access_audit.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    p=tmp_path/'fixture.trace'
    p.write_text('10 openat(AT_FDCWD<'+str(OUT)+'>, "/usr/lib/libc.so", O_RDONLY <unfinished ...>\n'
        '10 <... openat resumed>) = 3</usr/lib/libc.so>\n'
        '11 link("/previous/model.osim", "'+str(tmp_path/'alias.osim')+'") = 0\n'
        '11 readlink("'+str(tmp_path/'alias.osim')+'", "/synthetic/s005/sealed.c3d", 4096) = 26\n'
        '12 openat(AT_FDCWD<'+str(OUT)+'>, "/dev/fd/63", O_WRONLY) = 1<pipe:[1234]>\n'
        '12 openat(AT_FDCWD<'+str(OUT)+'>, "/dev/null", O_RDWR) = 3</dev/null<char 1:3>>\n')
    result=module.audit_trace(p)
    assert not result['violations'] and not result['synthetic_fixture_probes']
    assert result['reconstructed_unfinished_calls']==1 and result['unresolved_calls']==0
    with p.open('a') as f:f.write('12 openat(AT_FDCWD<'+str(OUT)+'>, "/dev/fd/63", O_WRONLY) = 1</forbidden/real_file>\n')
    assert module.audit_trace(p)['violations']==[dict(syscall='openat',path='/forbidden/real_file',reason='write outside task output')]
