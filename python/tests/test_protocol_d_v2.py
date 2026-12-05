"""Synthetic and native-template tests; no actor payloads or historical runners."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.artifacts import asset, write_new
from motiogen.evalkit.alignment.core._io import read
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK, NativeTarget
from motiogen.evalkit.alignment.protocol_d_v2 import VERSION
from motiogen.evalkit.alignment.protocol_d_v2.access import forbidden, validate_calibration, require_actor
from motiogen.evalkit.alignment.protocol_d_v2.calibration import (
    anatomical_rulers, positive_ratio, initial_readouts, rigid_readout, osim, save_model, derive_mx, AnatomicalProjector)
from motiogen.evalkit.k.actor_prior.contract import apply, verify_model

TEMPLATE='/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/models/RajagopalModel/RajagopalLaiUhlrich2023.osim'
CONTRACT='/home/heinrich/MorionGen-k5-actor-prior/config/evalkit_actor_prior_v1/contracts/rajagopal_base.json'


@pytest.mark.parametrize('num,den',[(0,1),(-1,1),(1,0),(float('nan'),1),(1,-1)])
def test_invalid_ruler_ratios_are_not_clipped(num,den):
    with pytest.raises((ValueError,ZeroDivisionError)):positive_ratio(num,den,'synthetic')


def test_source_thorax_gauge_does_not_move_physical_geometry():
    physical=np.array([[0,0,0],[.3,0,0],[0,.4,0],[0,0,.2]])
    G=np.eye(4);G[:3,:3]=Rotation.from_euler('XYZ',[.3,-.2,.5]).as_matrix();G[:3,3]=[.2,-.1,.08]
    source=(physical-G[:3,3])@G[:3,:3]
    L,_=rigid_readout(source,physical)
    np.testing.assert_allclose(L,G,atol=1e-13)
    np.testing.assert_allclose(source@L[:3,:3].T+L[:3,3],physical,atol=1e-13)


def test_sparse_hand_readout_inherits_unobservable_rotation():
    source=np.array([[0.,0,0]])
    physical=np.array([[.01,-.02,.03]])
    L,diag=rigid_readout(source,physical,rotation_observable=False)
    np.testing.assert_array_equal(L[:3,:3],np.eye(3))
    np.testing.assert_allclose(L[:3,3],physical[0])
    assert diag['status']=='source_rotation_unobservable_declared_chart_inherited'


def test_height_not_a_calibration_interface_input():
    import inspect
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import calibrate
    parameters=set(inspect.signature(calibrate).parameters)
    assert parameters=={'source','records','output','protocol_ref'}


@pytest.mark.parametrize('actor,count',[('han/s006',3),('andy/2274',2),('bvh/AirplaneRiveting/S01',2)])
def test_validation_rejected_even_when_motion_names_match(actor,count):
    expected=[str(i) for i in range(count)]
    rows=[dict(actor_id=actor,motion_id=m,role='calibration') for m in expected]
    validate_calibration(actor,rows,expected)
    rows[-1]['role']='validation'
    with pytest.raises(PermissionError):validate_calibration(actor,rows,expected)


@pytest.mark.parametrize('path',[
    '/synthetic/han/s003/payload.npz','/synthetic/andy/541/model.osim',
    '/synthetic/Television_AssemblyPackaging/S01/a.bvh','/synthetic/Grouvel/payload',
    '/synthetic/LAAS/payload','/synthetic/m2_forbidden.py','/synthetic/m3_forbidden.json',
    '/synthetic/benchmark/heldout/rows.json','/home/heinrich/MorionGen/config/no_read.json'])
def test_denied_path_detected_without_io(path):assert forbidden(path)


def test_actor_refused_before_path_resolution(monkeypatch):
    monkeypatch.setattr(Path,'resolve',lambda *a,**k: (_ for _ in ()).throw(AssertionError('IO')))
    with pytest.raises(PermissionError):require_actor('han/s003')


def test_process_guard_denies_before_syscall_and_output_escape(tmp_path):
    code='''
import os
from motiogen.evalkit.alignment.protocol_d_v2.access import install_guard
install_guard(os.environ['PROBE_LOG'])
for path in ['/synthetic/Grouvel/secret','/synthetic/m2_secret.json','/synthetic/han/s003/a']:
    for op in [open,os.stat,os.lstat,os.listdir,os.scandir,os.readlink]:
        try: op(path)
        except PermissionError: pass
        else: raise AssertionError('not denied')
try: open('/tmp/protocol_d_v2_forbidden_write','w')
except PermissionError: pass
else: raise AssertionError('write permitted')
print('denied_before_IO')
'''
    env=dict(os.environ,PROBE_LOG=str(tmp_path/'guard.jsonl'))
    r=subprocess.run([sys.executable,'-B','-c',code],env=env,capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    assert 'denied_before_IO' in r.stdout


@pytest.fixture(scope='module')
def scaled(tmp_path_factory):
    dest=tmp_path_factory.mktemp('native_scaling');o=osim()
    contract=json.loads(Path(CONTRACT).read_text());m=o.Model(TEMPLATE);apply(m,contract)
    original=save_model(m,dest/'base.osim');s=m.initSystem();scales=o.ScaleSet()
    for i in range(m.getBodySet().getSize()):
        entry=o.Scale();entry.setSegmentName(m.getBodySet().get(i).getName());entry.setScaleFactors(o.Vec3(.9));entry.setApply(True);scales.cloneAndAppend(entry)
    assert m.scale(s,scales,True,-1.)
    model=save_model(m,dest/'scaled.osim')
    provenance=write_new(dest/'parameters.json',dict(geometry_scale_applications=1))
    frozen=write_new(dest/'freeze.json',dict(version=VERSION,actor_id='han/s006',model=model,provenance=provenance))
    return dest,contract,original,model,frozen


def test_native_scaling_all_bodies_meshes_paths_and_wraps(scaled):
    _,domain,original,model,_=scaled
    assert verify_model(model['path'],domain)==[]
    a,b=[ET.parse(r['path']) for r in (original,model)]
    old=a.findall('.//BodySet/objects/Body');new=b.findall('.//BodySet/objects/Body')
    assert len(old)==len(new)==22
    for x,y in zip(old,new):
        assert float(x.findtext('mass'))==float(y.findtext('mass'))
        np.testing.assert_allclose(np.fromstring(y.findtext('mass_center'),sep=' '),.9*np.fromstring(x.findtext('mass_center'),sep=' '),atol=1e-13)
        np.testing.assert_allclose(np.fromstring(y.findtext('inertia'),sep=' '),.81*np.fromstring(x.findtext('inertia'),sep=' '),atol=1e-13)
    for x,y in zip(a.findall('.//Mesh'),b.findall('.//Mesh')):
        np.testing.assert_allclose(np.fromstring(y.findtext('scale_factors'),sep=' '),.9*np.fromstring(x.findtext('scale_factors'),sep=' '),atol=1e-13)
    pairs=list(zip(a.findall('.//PathPoint'),b.findall('.//PathPoint')))
    assert len(pairs)>100
    for x,y in pairs:np.testing.assert_allclose(np.fromstring(y.findtext('location'),sep=' '),.9*np.fromstring(x.findtext('location'),sep=' '),atol=1e-13)
    wraps=list(zip(a.findall('.//WrapObjectSet/objects/*'),b.findall('.//WrapObjectSet/objects/*')))
    assert len(wraps)>0
    for x,y in wraps:
        np.testing.assert_allclose(np.fromstring(y.findtext('translation'),sep=' '),.9*np.fromstring(x.findtext('translation'),sep=' '),atol=1e-13)
        for tag in ('radius','length','dimensions'):
            if x.find(tag) is not None:
                np.testing.assert_allclose(np.fromstring(y.findtext(tag),sep=' '),.9*np.fromstring(x.findtext(tag),sep=' '),atol=1e-13)


def test_mx_mass_only_no_double_scaling_and_all_body_native_fk(scaled):
    dest,domain,_,model,frozen=scaled
    receipt=read(derive_mx(frozen,dest/'mx',48.99));mx=receipt['model']
    assert abs(sum(b['mass_kg'] for b in receipt['bodies'])-48.99)<1e-6
    a,b=[ET.parse(r['path']) for r in (model,mx)]
    for x,y in zip(a.findall('.//Body'),b.findall('.//Body')):assert x.findtext('mass_center')==y.findtext('mass_center')
    fk=TargetFK(model,domain);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    q=fk.full_coordinates(x);n=NativeTarget(model,fk.names);after=NativeTarget(mx,fk.names)
    bodies=list(n.bodies);assert len(bodies)==22
    np.testing.assert_allclose(n.evaluate(q,bodies),after.evaluate(q,bodies),atol=1e-12,rtol=0)
    with pytest.raises(FileExistsError):derive_mx(frozen,dest/'mx',48.99)


def test_nonzero_local_frame_jacobian_and_multiplier_fk(scaled):
    _,domain,_,model,_=scaled
    fk=TargetFK(model,domain);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    x[0,fk.fi['lumbar_extension']]=.1
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('XYZ',[.1,.2,-.3]).as_matrix();T[:3,3]=[.1,.2,.05]
    segments={'Thorax':dict(body='torso',local_frame=T)}
    r,p,w,j=fk.canonical(x,segments,True)
    for k in range(len(fk.free)):
        a=x.copy();b=x.copy();a[0,k]+=1e-6;b[0,k]-=1e-6
        numerical=(fk.canonical(a,segments)[1]-fk.canonical(b,segments)[1])/2e-6
        np.testing.assert_allclose(numerical,j[:,:,k],atol=2e-9,rtol=1e-7)
    rs,ps=fk.forward(x);native=NativeTarget(model,fk.names).evaluate(fk.full_coordinates(x),fk.bodies)
    for i,body in enumerate(fk.bodies):
        np.testing.assert_allclose(native[:,i,:3,:3],rs[body],atol=1e-10,rtol=0)
        np.testing.assert_allclose(native[:,i,:3,3],ps[body],atol=1e-10,rtol=0)


def test_anisotropic_native_model_and_static_gravity_demand(tmp_path):
    from motiogen.evalkit.alignment.protocol_d_v2.anatomy import inspect_model,native_agreement
    from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
    o=osim();domain=json.loads(Path(CONTRACT).read_text());m=o.Model(TEMPLATE);apply(m,domain)
    state=m.initSystem();ss=o.ScaleSet()
    for i in range(m.getBodySet().getSize()):
        b=m.getBodySet().get(i);s=o.Scale();s.setSegmentName(b.getName());s.setScaleFactors(o.Vec3(.9,.85,1.1));s.setApply(True);ss.cloneAndAppend(s)
    assert m.scale(state,ss,True,-1.)
    ref=save_model(m,tmp_path/'anisotropic.osim');audit=inspect_model(ref,domain)
    assert all(b['inertia_valid'] for b in audit['bodies'])
    assert audit['torso_COM_minus_shoulder_m']<0 and not audit['contract_issues']
    assert native_agreement(ref,ref,domain)['passed']
    fk=TargetFK(ref,domain);q=fk.full_coordinates(np.array([[fk.defaults[fk.index[n]] for n in fk.free]]))[0]
    engine=NativeClosure(ref['path'],fk.names)
    _,F,M=engine.solve(q,np.zeros_like(q),np.zeros_like(q),np.zeros((2,6)))
    np.testing.assert_allclose(F,[0,audit['total_mass_kg']*9.80665,0],atol=1e-8)


def test_v2_cache_rejects_old_version_and_each_mutated_hash(scaled,tmp_path):
    from motiogen.evalkit.alignment.protocol_d_v2.capability import publish,load
    from motiogen.evalkit.alignment.protocol_d_v2.access import ROOT
    from motiogen.evalkit.alignment.core.handoff_contract import HandoffRejected,CACHE_FIELDS
    _,domain,_,model,_=scaled
    protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/protocol_d_v2.json')
    solver=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    source=write_new(tmp_path/'source.json',dict(actors=[dict(actor_id='bvh/AirplaneRiveting/S01',certificate=model,model=model)],model_contract=asset(CONTRACT)))
    f=write_new(tmp_path/'freeze.json',dict(version=VERSION,actor_id='bvh/AirplaneRiveting/S01',protocol=protocol,frozen=True,
        model=model,mapping=model,attachment=model,immutable_assets=[model]))
    kwargs=dict(actor='bvh/AirplaneRiveting/S01',freeze=f,protocol=protocol,source_registration=source)
    cap=publish(tmp_path/'cap.json',**kwargs,solver=solver,windows=['synthetic'])
    assert load(cap,**kwargs,method='ardy',window='synthetic').actor_id==kwargs['actor']
    for field in CACHE_FIELDS:
        bad=read(cap);bad['cache_fields'][field]='0'*64
        ref=write_new(tmp_path/(field+'.json'),bad)
        with pytest.raises(HandoffRejected):load(ref,**kwargs,method='ardy',window='synthetic')
    bad=read(cap);bad['version']='v3';ref=write_new(tmp_path/'old_version.json',bad)
    with pytest.raises(HandoffRejected):load(ref,**kwargs,method='ardy',window='synthetic')


def test_head_composition_jacobian_and_physical_root_initializer(scaled,tmp_path):
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    _,domain,_,model,_=scaled
    pairs={'Pelvis':'pelvis','Thorax':'torso','Head':'attachment:head'}
    for side,label in [('l','L'),('r','R')]:
        for canonical,body in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]:pairs[label+canonical]=body+'_'+side
    segments={n:dict(body=pairs[n],local_frame=np.eye(4).tolist()) for n in CANONICAL_BODIES}
    for name in ('Pelvis','Thorax'):
        L=np.eye(4);L[:3,:3]=Rotation.from_euler('XYZ',[.1,-.2,.08]).as_matrix();L[:3,3]=[.03,.14,-.02]
        segments[name]['local_frame']=L.tolist()
    neck=np.eye(4);neck[:3,3]=[.02,.2,.01];head=np.eye(4);head[:3,3]=[0,.1,.02]
    mapping=write_new(tmp_path/'mapping.json',dict(segments=segments))
    attachment=write_new(tmp_path/'head.json',dict(parameters=dict(thorax_to_neck=neck.tolist(),neck_to_head=head.tolist())))
    frozen=write_new(tmp_path/'head_freeze.json',dict(model=model,mapping=mapping,attachment=attachment))
    p=AnatomicalProjector(frozen,dict(model_contract=asset(CONTRACT)))
    x=np.array([[p.fk.defaults[p.fk.index[n]] for n in p.fk.free]])
    x[0,p.fk.fi['pelvis_tx']]=.25;x[0,p.fk.fi['lumbar_extension']]=.12
    Rhead=Rotation.from_euler('XYZ',[.2,.1,-.1]).as_matrix()[None]
    r,v,w,j=p.canonical(x,Rhead,True)
    expected=v[:,1]+np.einsum('nij,j->ni',r[:,1],neck[:3,3])+np.einsum('nij,j->ni',Rhead,head[:3,3])
    np.testing.assert_allclose(v[:,2],expected,atol=1e-13)
    for k in (p.fk.fi['lumbar_extension'],p.fk.fi['pelvis_tilt'],p.fk.fi['pelvis_tx']):
        a=x.copy();b=x.copy();a[0,k]+=1e-6;b[0,k]-=1e-6
        numerical=(p.canonical(a,Rhead)[1][:,2]-p.canonical(b,Rhead)[1][:,2])/2e-6
        np.testing.assert_allclose(numerical,j[:,2,k],atol=2e-9)
    T=np.broadcast_to(np.eye(4),(1,15,4,4)).copy();T[...,:3,:3]=r;T[...,:3,3]=v
    visible=np.ones(T.shape[:2],dtype=bool)
    seed=p.initialize(dict(frames=T,position_valid=visible,rotation_valid=visible))
    for n in ('pelvis_tx','pelvis_ty','pelvis_tz','pelvis_tilt','pelvis_list','pelvis_rotation','lumbar_extension'):
        np.testing.assert_allclose(seed[:,p.fk.fi[n]],x[:,p.fk.fi[n]],atol=1e-12)


def test_symlink_target_refused_without_target_metadata(tmp_path):
    alias=tmp_path/'alias';alias.symlink_to('/synthetic/han/s003/payload')
    code='''
import os
from motiogen.evalkit.alignment.protocol_d_v2.access import install_guard
install_guard(os.environ['PROBE_LOG'])
try: open(os.environ['PROBE_ALIAS'])
except PermissionError: print('denied')
else: raise AssertionError('symlink bypass')
'''
    r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,
        env=dict(os.environ,PROBE_LOG=str(tmp_path/'probe.jsonl'),PROBE_ALIAS=str(alias)))
    assert r.returncode==0 and 'denied' in r.stdout,r.stderr


def test_kernel_write_boundary_covers_native_calls_and_children(tmp_path):
    code=r'''
import ctypes,errno,os,subprocess,sys
from pathlib import Path
from motiogen.evalkit.alignment.protocol_d_v2.sandbox import install_write_sandbox
from motiogen.evalkit.alignment.protocol_d_v2.access import OUT
result=install_write_sandbox(OUT)
libc=ctypes.CDLL(None,use_errno=True)
path=('/tmp/protocol_d_v2_native_denial_'+str(os.getpid())).encode()
fd=libc.open(path,os.O_WRONLY|os.O_CREAT,0o600)
assert fd==-1 and ctypes.get_errno()==errno.EACCES
Path(os.environ['PROBE_ALLOWED']).write_text('allowed')
child='import os,errno; p="/tmp/protocol_d_v2_child_denial_"+str(os.getpid());\ntry: os.open(p,os.O_WRONLY|os.O_CREAT,0o600)\nexcept PermissionError: print("child_denied")\nelse: raise AssertionError("escaped")'
r=subprocess.run([sys.executable,'-B','-c',child],capture_output=True,text=True)
assert r.returncode==0 and 'child_denied' in r.stdout,r.stderr
print('native_and_child_denied')
'''
    r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,
        env=dict(os.environ,PROBE_ALLOWED=str(tmp_path/'allowed.txt')))
    assert r.returncode==0 and 'native_and_child_denied' in r.stdout,r.stderr


def test_cross_joint_rulers_symmetry_gauge_and_weighting(scaled):
    _,domain,base,_,_=scaled
    fk=TargetFK(base,domain);x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps=fk.forward(x)
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    pairs={'Pelvis':'pelvis','Thorax':'torso','Head':'torso'}
    for side,label in [('l','L'),('r','R')]:
        pairs.update({label+a:b+'_'+side for a,b in [('Thigh','femur'),('Shank','tibia'),('Foot','talus'),('UpperArm','humerus'),('Forearm','ulna'),('Hand','hand')]})
    records=[]
    for count in (2,7):
        T=np.broadcast_to(np.eye(4),(count,15,4,4)).copy()
        for j,n in enumerate(CANONICAL_BODIES):T[:,j,:3,3]=ps[pairs[n]][0]*.9
        records.append(dict(frames=T,position_valid=np.ones((count,15),bool),rotation_valid=np.ones((count,15),bool)))
    a,diag=anatomical_rulers(records,fk,{},'synthetic',base['path'])
    assert len(a)==22
    for name in ('femur','tibia','humerus','radius','calcn','toes','hand','talus'):
        np.testing.assert_allclose(a[name+'_l'],.9,atol=1e-13)
        np.testing.assert_array_equal(a[name+'_l'],a[name+'_r'])
    for rec in records:
        rec['frames'][:,1,:3,3]+=[.2,.3,-.1]
        rec['frames'][:,1,:3,:3]=Rotation.from_euler('XYZ',[.2,.3,.4]).as_matrix()
    b,_=anatomical_rulers(records,fk,{},'synthetic',base['path'])
    for n in a:np.testing.assert_array_equal(a[n],b[n])
    assert diag['prior']==pytest.approx(.9)
    sy=a['pelvis'][1]
    assert sy==a['torso'][1]
    assert a['pelvis'][0]==pytest.approx(np.sqrt(sy*a['pelvis'][2]))
    assert a['torso'][0]==pytest.approx(np.sqrt(sy*a['torso'][2]))
    height=diag['estimates']['torso']['H_obs_m']
    assert sy*diag['estimates']['torso']['template_hip_to_acromial_m']==pytest.approx(height,abs=1e-14)
    # Native scaling must retain the exact shared hip-to-shoulder vertical ruler.
    o=osim();native=o.Model(base['path']);state=native.initSystem();ss=o.ScaleSet()
    for body,value in a.items():
        entry=o.Scale();entry.setSegmentName(body);entry.setScaleFactors(o.Vec3(*value));entry.setApply(True);ss.cloneAndAppend(entry)
    assert native.scale(state,ss,True,-1.)
    state=native.initSystem();native.realizePosition(state)
    y=lambda name:native.getBodySet().get(name).getPositionInGround(state).get(1)
    native_height=(y('humerus_l')+y('humerus_r')-y('femur_l')-y('femur_r'))/2
    assert native_height==pytest.approx(height,abs=1e-13)



def test_streaming_initializer_applies_full_mapping_without_changing_objective(scaled,tmp_path):
    from motiogen.evalkit.alignment.protocol_d_v2.capability import AnatomicalMaskSafeProjector
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    _,domain,_,model,_=scaled
    # Reuse the full nonzero mapping fixture assembled by the head test.
    test_head_composition_jacobian_and_physical_root_initializer(scaled,tmp_path)
    p=AnatomicalProjector(asset(tmp_path/'head_freeze.json'),dict(model_contract=asset(CONTRACT),solver=dict(orientation_lever_m=.1)))
    x=np.array([[p.fk.defaults[p.fk.index[n]] for n in p.fk.free]])
    x[0,p.fk.fi['lumbar_extension']]=.12
    r,v=p.canonical(x,np.eye(3)[None]);T=np.broadcast_to(np.eye(4),(1,15,4,4)).copy();T[...,:3,:3]=r;T[...,:3,3]=v
    rec=dict(frames=T,time=np.array([0.]),position_valid=np.ones((1,15),bool),rotation_valid=np.ones((1,15),bool))
    safe=AnatomicalMaskSafeProjector(p);seed=safe.initialize(rec)
    for n in ('pelvis_tx','pelvis_ty','pelvis_tz','pelvis_tilt','pelvis_list','pelvis_rotation','lumbar_extension'):
        np.testing.assert_allclose(seed[:,p.fk.fi[n]],x[:,p.fk.fi[n]],atol=1e-12)
    np.testing.assert_array_equal(safe.residual(x,rec),p.residual(x,rec))


def test_ruler_equal_motion_not_frame_count_and_masks():
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import measured_ruler, IDS
    records=[]
    for length,count in [(1.,2),(3.,8)]:
        T=np.broadcast_to(np.eye(4),(count,15,4,4)).copy()
        T[:,IDS['RThigh'],0,3]=length
        mask=np.ones((count,15),bool)
        T[-1,IDS['RThigh'],0,3]=1000.;mask[-1,IDS['RThigh']]=False
        records.append(dict(frames=T,position_valid=mask))
    result,detail=measured_ruler(records,['LThigh','RThigh'],lambda P:np.linalg.norm(P[:,1]-P[:,0],axis=-1))
    assert result==2. and detail['valid_frames']==[1,7]


def test_original_v3_wahba_preserves_v1_feet_and_unobservable_hand():
    from motiogen.evalkit.alignment.core.development_projection_v3 import calibrate_nonfoot_frames
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import IDS
    C=Rotation.from_euler('XYZ',[.3,.2,-.1]).as_matrix()
    records=[]
    for i,count in enumerate([2,7]):
        reference=np.broadcast_to(np.eye(4),(count,15,4,4)).copy()
        observed=reference.copy();observed[...,:3,:3]=C
        mask=np.ones((count,15),bool);mask[:,IDS['LHand']]=False
        records.append(dict(motion_id=str(i),role='calibration',v1_target=reference,frames=observed,rotation_valid=mask))
    result=calibrate_nonfoot_frames(records,['0','1'])
    for n in ('LFoot','RFoot','Head','LHand'):np.testing.assert_array_equal(result['segments'][n]['rotation'],np.eye(3))
    for n in ('Pelvis','Thorax','LForearm','RForearm','RHand'):np.testing.assert_allclose(result['segments'][n]['rotation'],C,atol=1e-14)


def test_conditional_gate_requires_all_conditions_and_strict_8_deg():
    import copy
    from motiogen.evalkit.alignment.protocol_d_v2.gate import decide
    criteria=dict(bvh_shared_y_range=[.75,1.15],bvh_pelvis_list_median_delta_deg_strict_max=8.,
        bvh_K_relative_RMS_max=1.2,han_lp10_torque_RMS_reduction_min=.5,
        source_coordinate_exemption_automatic=dict(unexplained_median_delta_abs_max_deg=1.,
        old_readout_reexpressed_delta_abs_strict_max_deg=8.,canonical_pelvis_old_new_RMS_max_deg=5.))
    metric=lambda torque:dict(torque_norm_bwh=dict(rms=torque))
    rows=[dict(actor_id=a,structural_gate_passed=True,motions=[]) for a in ('han/s006','bvh/AirplaneRiveting/S01','andy/2274')]
    h,b,_=rows;h['height_acceptance']=dict(status='PASS')
    h['motions']=[dict(motion_id='synthetic_jumpingjack_3',closure=dict(branches=dict(lp10=dict(
        paired_old=metric(.1),paired_new=metric(.025),old=dict(metrics=metric(.1)),new=dict(metrics=metric(.025))))))]
    b.update(pelvis_scales=[1,.83,1],torso_scales=[1,.83,1])
    b['motions']=[dict(motion_id='AirplaneRiveting/S01/PLNS01P01R04.bvh',
        pelvis_coordinate_audit=dict(actual_delta_deg=7.99,unexplained_delta_deg=9.,new_reexpressed_old_readout_delta_deg=9.,canonical_pelvis_old_new_rotation_RMS_deg=9.),
        old_K=dict(position_m=dict(rms=.015),rotation_deg=dict(rms=12)),new_K=dict(position_m=dict(rms=.017),rotation_deg=dict(rms=12.5)))]
    review=dict(actors=rows,heldout_executed=False)
    assert decide(review,criteria,dict(passed=True),dict(passed=True))['passed']
    assert not decide(review,criteria,dict(passed=False),dict(passed=True))['passed']
    assert not decide(review,criteria,dict(passed=True),dict(passed=False))['passed']
    b['motions'][0]['pelvis_coordinate_audit']['actual_delta_deg']=8.
    assert not decide(review,criteria,dict(passed=True),dict(passed=True))['passed']
    ca=b['motions'][0]['pelvis_coordinate_audit'];ca.update(unexplained_delta_deg=.2,new_reexpressed_old_readout_delta_deg=.3,canonical_pelvis_old_new_rotation_RMS_deg=2.)
    assert decide(review,criteria,dict(passed=True),dict(passed=True))['bvh_frozen_coordinate_explanation_passed']
    h['height_acceptance']['status']='FAIL'
    assert not decide(review,criteria,dict(passed=True),dict(passed=True))['passed']
