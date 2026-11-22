"""Analytical, frame-invariance and independent ID checks of physical joint prior."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.joint_moments import build,descendants
from motiogen.evalkit.x.solver import Contact,solve
from motiogen.evalkit.x.wrench import WrenchSeries,shift_moment,required_wrench


def fixture():
    t=np.linspace(0,1,101); n=len(t)
    k=dict(times=t,centers=np.tile([[0.,1.5,0.],[.5,.5,0.]],(n,1,1)),
        rotations=np.tile(np.eye(3),(n,2,1,1)),masses=np.array([10.,5.]),
        inertias_body=np.array([np.eye(3),np.eye(3)]),gravity=np.array([0.,-10.,0.]),
        body_names=np.array(['root','distal']),body_parents=np.array([-1,0]),
        joint_names=np.array(['ground_root','internal']),
        joint_child_points=np.tile([[0.,0.,0.],[0.,1.,0.]],(n,1,1)))
    c=Contact(dict(id='support',body='distal',support='bar',kind='hand',contact_type='grasp',assignment_evidence='analytical'),
        np.ones(n,bool),np.tile([.8,0.,0.],(n,1)),np.tile(np.eye(3),(n,1,1)))
    w=WrenchSeries(t,np.tile([[[0.,50.,0.]]],(n,1,1)),np.tile([[[0.,0.,2.]]],(n,1,1)),
        c.reference[:,None],np.ones((n,1),bool),np.ones((n,1),bool),[c.description]).validate()
    return k,c,w


def test_physical_time_derivatives_are_exact_for_quartics_on_irregular_clock():
    from motiogen.evalkit.x.derivatives import differentiate
    t=np.array([0.,.03,.08,.12,.19,.22,.31,.37,.42])+4.6;x=t-t[0]
    values=np.stack((x**4,x**3),axis=1)
    np.testing.assert_allclose(differentiate(values,t,1),np.stack((4*x**3,3*x*x),axis=1),atol=1e-12)
    np.testing.assert_allclose(differentiate(values,t,2),np.stack((12*x*x,6*x),axis=1),atol=1e-11)
    errors=[]
    for n in [101,201,401]:
        t=np.linspace(0,1,n);f=np.sin(25*t)
        errors.append(np.max(np.abs(differentiate(f,t,2)[2:-2]+625*f[2:-2])))
    assert errors[1]<errors[0]/12 and errors[2]<errors[1]/12


def test_known_subtree_moment_and_reference_shift():
    k,c,w=fixture();mapping=build(k,[c],150.,1.8)
    assert mapping.joint_names==['internal']
    np.testing.assert_allclose(mapping.evaluate(w),np.tile([[[0.,0.,-17.]]],(len(w.times),1,1)),atol=1e-9)
    changed=copy.deepcopy(w);changed.reference=changed.reference+np.array([.1,.2,-.3])
    changed.moment=shift_moment(w.force,w.moment,w.reference,changed.reference)
    np.testing.assert_allclose(mapping.evaluate(changed),mapping.evaluate(w),atol=1e-11)
    w.moment_valid[3,0]=False
    with pytest.raises(ValueError,match='Missing'):mapping.evaluate(w)


def test_window_joint_prior_preserves_full_record_differentiation():
    from motiogen.evalkit.x.wrench import body_demands
    k,c,w=fixture();t=k['times']
    k['centers'][:,1,0]+=.01*np.sin(19*t)
    demands=body_demands(**{key:k[key] for key in ('times','centers','rotations','masses','inertias_body','gravity')})
    whole=build(k,[c],150.,1.8);selection=slice(23,71)
    sliced={key:value[selection] if key in ('times','centers','rotations','joint_child_points') else value for key,value in k.items()}
    cc=copy.deepcopy(c)
    for key in ('active','reference','basis'):setattr(cc,key,getattr(cc,key)[selection])
    window=build(sliced,[cc],150.,1.8,fixed_body_demands=tuple(v[selection] for v in demands))
    np.testing.assert_allclose(window.offset,whole.offset[selection],atol=1e-13)
    np.testing.assert_allclose(window.mapping,whole.mapping[selection],atol=1e-13)
    with pytest.raises(ValueError,match='Full-record-derived'):
        build(sliced,[cc],150.,1.8,fixed_body_demands=demands)


def test_moment_prior_is_invariant_under_proper_frame_change():
    k,c,w=fixture();original=build(k,[c],150.,1.8).evaluate(w)
    q=Rotation.from_euler('xyz',[.7,-.9,.2]).as_matrix();v=np.array([5.,-2.,3.])
    rotated=copy.deepcopy(k)
    for key in ('centers','joint_child_points'):rotated[key]=k[key]@q.T+v
    rotated['rotations']=q@k['rotations'];rotated['gravity']=k['gravity']@q.T
    rc=copy.deepcopy(c);rc.reference=c.reference@q.T+v;rc.basis=q@c.basis
    rw=copy.deepcopy(w);rw.force=w.force@q.T;rw.moment=w.moment@q.T;rw.reference=w.reference@q.T+v
    actual=build(rotated,[rc],150.,1.8).evaluate(rw)
    np.testing.assert_allclose(actual,original@q.T,atol=1e-8)
    np.testing.assert_allclose(np.sum(actual**2,axis=-1),np.sum(original**2,axis=-1),atol=1e-7)


def test_branches_and_invalid_trees_are_explicit():
    np.testing.assert_array_equal(descendants([-1,0,0]),[[1,1,1],[0,1,0],[0,0,1]])
    for invalid in ([1,0],[-2,0],[3,0]):
        with pytest.raises(ValueError):descendants(invalid)
    k,c,_=fixture();c.description['body']='absent'
    with pytest.raises(ValueError,match='absent'):build(k,[c],150.,1.8)


def test_publisher_same_named_crop_and_full_variants_cannot_overwrite(tmp_path,monkeypatch):
    from motiogen.evalkit.x import han_force
    raw=tmp_path/'raw';(raw/'full').mkdir(parents=True)
    (raw/'trial.npy').write_bytes(b'crop');(raw/'full/trial.npy').write_bytes(b'full')
    code=tmp_path/'code';code.mkdir()
    for name in ['process_force.py','data_processing_utility.py']:(code/name).write_text('source receipt')
    def decoded(path):
        n=2 if path.parent.name=='full' else 1
        return {'GRF':np.full((n,2,3),.1),'CoP':np.ones((n,2,3))}
    monkeypatch.setattr(han_force,'read_publisher',decoded)
    result=han_force.convert(raw,tmp_path/'decoded',code)
    rows=json.loads((tmp_path/'decoded/index.json').read_text())['records']
    assert result['decoded']==2 and len({r['arrays'] for r in rows})==2
    for r in rows:
        with np.load(r['arrays']) as data:
            assert len(data['force_N'])==r['frames']
            np.testing.assert_array_equal(data['force_N'],100.)


def test_joint_candidate_uses_physical_map_with_shared_soft_balance():
    k,c,_=fixture();mp=build(k,[c],150.,1.8)
    f,m,com=required_wrench(**{key:k[key] for key in ('times','centers','rotations','masses','inertias_body','gravity')})
    pred,rf,rm=solve(k['times'],f,m,com,[c],150.,1.8,'minimum_joint_moment',.1,mp.mapping,mp.offset)
    assert np.isfinite(mp.evaluate(pred)).all()
    # For this statically over-constrained reference, soft balance and moment
    # prior trade off; never demand exact closure as a synthetic success rule.
    assert np.linalg.norm(rm)>0
    assert pred.metadata['prior_weight']==.1


def test_production_joint_prediction_and_rejection_of_a_fitted_cache(tmp_path):
    from motiogen.evalkit.x.experiment import predict
    from motiogen.evalkit.x.common import save_json,sha256
    k,c,_=fixture();reference=tmp_path/'reference.npz';contacts=tmp_path/'contacts.npz'
    np.savez_compressed(reference,**k)
    save_json(reference.with_suffix('.json'),dict(qualification='qualified',dataset='han',height_m=1.8,bw_N=150.,
        physical_clock_evidence='analytical sample times',processing_history='no filter, analytic fixture',
        model_sha256='analytic fixture',bw_evidence='known mass 15 kg, gravity 10 m/s2'))
    description=dict(c.description,support_region_evidence='analytical unbounded grasp',state_evidence='known throughout fixture')
    np.savez_compressed(contacts,times=k['times'],active_0=c.active,reference_0=c.reference,basis_0=c.basis)
    save_json(contacts.with_suffix('.json'),dict(contacts=[description]))
    result=predict(reference,contacts,tmp_path/'run','han',1.8,'minimum_joint_moment',.1,tmp_path/'no_freeze')
    assert result['joint_moment_definition']['point']=='child joint socket frame origin'
    p=WrenchSeries.load(tmp_path/'run/prediction.npz')
    with np.load(tmp_path/'run/net_joint_moments.npz') as values:
        np.testing.assert_allclose(values['prediction_Nm'],build(k,[c],150.,1.8).evaluate(p))
    original=tmp_path/'run/physical_joint_map.npz';forged=tmp_path/'fitted_cache.npz'
    with np.load(original) as values:arrays={key:values[key] for key in values}
    arrays['offset']=arrays['offset']+.1;np.savez_compressed(forged,**arrays)
    meta=json.loads(original.with_suffix('.json').read_text());meta['arrays_sha256']=sha256(forged)
    save_json(forged.with_suffix('.json'),meta)
    with pytest.raises(ValueError,match='opaque/fitted'):
        predict(reference,contacts,tmp_path/'bad_run','han',1.8,'minimum_joint_moment',.1,tmp_path/'no_freeze',forged)


@pytest.mark.parametrize('angular_acceleration',[0.,1.7])
def test_physical_pin_moment_matches_independent_opensim_id(tmp_path,monkeypatch,angular_acceleration):
    import opensim as osim
    from motiogen.evalkit.x.opensim_io import reference_kinematics,export_loads,inverse_dynamics
    from motiogen.evalkit.x.storage import write_motion
    monkeypatch.chdir(tmp_path);osim.Logger.removeFileSink()
    model=osim.Model();model.setGravity(osim.Vec3(0,-10,0))
    root=osim.Body('root',10.,osim.Vec3(0),osim.Inertia(1))
    root_joint=osim.FreeJoint('ground_root',model.getGround(),osim.Vec3(0),osim.Vec3(0),root,osim.Vec3(0),osim.Vec3(0))
    model.addBody(root);model.addJoint(root_joint)
    names=['rx','ry','rz','tx','ty','tz']
    for i,name in enumerate(names):root_joint.upd_coordinates(i).setName(name)
    child=osim.Body('distal',5.,osim.Vec3(.5,0,0),osim.Inertia(1.,2.,3.))
    joint=osim.PinJoint('hinge',root,osim.Vec3(0,1,0),osim.Vec3(0),child,osim.Vec3(0),osim.Vec3(0));joint.upd_coordinates(0).setName('angle')
    model.addBody(child);model.addJoint(joint);model.finalizeConnections();model.initSystem();model.printToXML(str(tmp_path/'model.osim'))
    t=np.linspace(0,.2,401);q=np.zeros((len(t),7));q[:,6]=.2+.5*angular_acceleration*t*t
    write_motion(tmp_path/'q.mot',t,names+['angle'],q)
    k=reference_kinematics(tmp_path/'model.osim',tmp_path/'q.mot')
    c=Contact(dict(id='known',body='distal',support='test',kind='hand',contact_type='grasp',assignment_evidence='analytical'),
        np.ones(len(t),bool),np.tile([.8,0.,.1],(len(t),1)),np.tile(np.eye(3),(len(t),1,1)))
    w=WrenchSeries(t,np.tile([[[2.,50.,0.]]],(len(t),1,1)),np.tile([[[.1,0.,2.]]],(len(t),1,1)),
        c.reference[:,None],np.ones((len(t),1),bool),np.ones((len(t),1),bool),[c.description]).validate()
    moments=build(k,[c],150.,1.8).evaluate(w)
    _,xml=export_loads(w,tmp_path/'loads')
    _,labels,result=inverse_dynamics(tmp_path/'model.osim',tmp_path/'q.mot',xml,tmp_path/'id',(t[0],t[-1]))
    assert 'angle_moment' in labels
    # Fixed world z is the pin axis; omit finite-difference edges explicitly.
    np.testing.assert_allclose(moments[3:-3,0,2],result[3:-3,labels.index('angle_moment')],atol=2e-5)
