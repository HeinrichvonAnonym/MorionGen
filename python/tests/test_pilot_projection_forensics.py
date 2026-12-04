"""Analytical controls for the read-only forensic calculations; no actor IO."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

spec=importlib.util.spec_from_file_location('projection_forensics',Path(__file__).parents[1]/'scripts/osim_pilot_projection_forensics.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


@pytest.mark.parametrize('angle',[0,15,90,140,157])
def test_position_only_bend_and_world_invariance(angle):
    a=np.array([[0.,1.,0.]]);b=np.zeros((1,3))
    c=np.array([[np.sin(np.deg2rad(angle)),-np.cos(np.deg2rad(angle)),0.]])
    assert f.bend(a,b,c)[0]==pytest.approx(angle,abs=1e-12)
    G=Rotation.from_rotvec([.6,-.8,.3]).as_matrix();t=np.array([9.,-4.,7.])
    assert f.bend(a@G.T+t,b@G.T+t,c@G.T+t)[0]==pytest.approx(angle,abs=1e-12)


def test_missing_and_degenerate_are_not_zero():
    assert np.isnan(f.bend(np.zeros((1,3)),np.zeros((1,3)),np.ones((1,3)))[0])
    assert f.dist(np.array([np.nan]))['n']==0
    assert f.dist(np.array([np.nan]))['rms'] is None


def test_local_constant_recovery_and_parent_propagation():
    rng=np.random.default_rng(18)
    A=Rotation.random(23*15,random_state=rng).as_matrix().reshape(23,15,3,3)
    C=Rotation.random(15,random_state=rng).as_matrix()
    K=A@C.transpose(0,2,1)
    D=K.transpose(0,1,3,2)@A
    recovered=np.stack([f.mean_rotation(D[:,j],np.full(23,1/23)) for j in range(15)])
    assert np.max(abs(recovered-C))<1e-14
    assert np.max(f.angles(f.relative(A).transpose(0,1,3,2)@f.relative(K@recovered)))<1e-10
    G=Rotation.from_rotvec([.3,.7,-.2]).as_matrix()
    assert np.max(abs((G@K).transpose(0,1,3,2)@(G@A)-D))<1e-14
    # Correcting only the child fails when the parent also has a chart offset.
    wrong=f.relative(K)@recovered
    assert np.max(f.angles(f.relative(A).transpose(0,1,3,2)@wrong))>10


def test_offset_motion_weight_is_not_frame_weight():
    a=Rotation.from_euler('z',10,degrees=True).as_matrix()
    b=Rotation.from_euler('z',30,degrees=True).as_matrix()
    matrices=np.concatenate([np.tile(a,(2,1,1)),np.tile(b,(100,1,1))])
    weights=np.r_[np.full(2,.5/2),np.full(100,.5/100)]
    actual=f.mean_rotation(matrices,weights)
    expected=Rotation.from_euler('z',20,degrees=True).as_matrix()
    assert np.max(abs(actual-expected))<1e-14


def test_positions_do_not_identify_signed_chart():
    T=np.tile(np.eye(4),(1,15,1,1));a,b,c=[f.IDS[n] for n in ['LThigh','LShank','LFoot']]
    T[0,a,:3,3]=[0,1,0];T[0,b,:3,3]=[0,0,0];T[0,c,:3,3]=[-.5,-np.sqrt(.75),0]
    mapping={'features':{'knee_l':dict(kind='signed_hinge',centres=['LThigh','LShank','LFoot'],proximal='LThigh',basis=np.eye(3).tolist(),sign=-1)}}
    original=f.values(T,mapping)['knee_l'][0,0]
    alternative=T.copy();alternative[0,a,:3,:3]=Rotation.from_euler('y',180,degrees=True).as_matrix()
    reversed_sign=f.values(alternative,mapping)['knee_l'][0,0]
    assert np.array_equal(alternative[...,:3,3],T[...,:3,3])
    assert original==pytest.approx(-reversed_sign,abs=1e-10)
    assert abs(original)==pytest.approx(30)


def test_ankle_circle_is_invariant_but_not_endpoint_bound():
    axis=np.array([.2,-.1,.97]);axis/=np.linalg.norm(axis)
    initial=np.array([0.,1.,0.]);angles=np.linspace(-1,1,51)
    directions=Rotation.from_rotvec(angles[:,None]*axis).apply(initial)
    assert np.max(abs(directions@axis-initial@axis))<1e-14
    # Latitude separation gives the shortest unit-vector angular separation
    # from the unrestricted circle, independent of the free rotation angle.
    latitude=np.arcsin(initial@axis);changed_latitude=latitude+.12
    tangent=initial-(initial@axis)*axis;tangent/=np.linalg.norm(tangent)
    observed=np.sin(changed_latitude)*axis+np.cos(changed_latitude)*tangent
    assert abs(np.arcsin(observed@axis)-latitude)==pytest.approx(.12)


def test_output_scope_denies_repository_even_for_small_json():
    with pytest.raises(PermissionError,match='external_output_only'):
        f.save(Path(__file__).parents[2]/'develop_logs/test_runs/forbidden.json',{})


def test_unknown_actor_denied_before_filesystem_access():
    with pytest.raises(PermissionError,match='two_pilot_actors_only'):
        f.context('unknown/actor')
