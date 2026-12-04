"""Current-only state transitions, masked poison and segment denominators."""
import copy
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import (ContinuityProjector,MaskSafeProjector,safe_observation,source_break,segmented_derivatives,audit_history)

ROOT=Path(__file__).resolve().parents[2]
CONFIG=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_1.json')
OLD=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')

@pytest.fixture(scope='module')
def native():
    reg=read(asset(OLD/'registration.json'));freeze=read(asset(OLD/'bvh__AirplaneRiveting__S01/selected_freeze_v3.json'))
    return Projector(freeze,reg)

def record(p,n=5):
    fk=p.fk;x=np.tile([fk.defaults[fk.index[k]] for k in fk.free],(n,1));x[:,fk.fi['knee_angle_l']]=.4;x[:,fk.fi['knee_angle_r']]=.4
    R,P=p.canonical(x,np.tile(np.eye(3),(n,1,1)));T=np.tile(np.eye(4),(n,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    return dict(time=np.arange(n)*.01,frames=T,position_valid=np.ones((n,15),bool),rotation_valid=np.ones((n,15),bool))

def run(p,r):
    s=ContinuityProjector(p,CONFIG);rows=[]
    for i in range(len(r['time'])):rows.append(s.step(['a'],{k:v[i:i+1] for k,v in r.items()}))
    return {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}

def test_full_observed_initializer_is_identical(native):
    r=record(native);np.testing.assert_array_equal(native.initialize(r),MaskSafeProjector(native).initialize(r))

def test_masked_poison_never_seeds_or_enters_objective(native):
    r=record(native);r['position_valid'][:,[0,3,4]]=False;r['rotation_valid'][:,[0,1,2,3,4]]=False
    b=copy.deepcopy(r);b['frames'][...,:3,3][~b['position_valid']]=np.nan;b['frames'][...,:3,:3][~b['rotation_valid']]=np.inf
    np.testing.assert_array_equal(MaskSafeProjector(native).initialize(r),MaskSafeProjector(native).initialize(b))
    a,z=run(native,r),run(native,b)
    for k in a:np.testing.assert_array_equal(a[k],z[k])

def test_no_observation_holds_without_initialization_and_reentry_resets(native):
    r=record(native);r['position_valid'][1:4]=False;r['rotation_valid'][1:4]=False;r['frames'][1:4]=np.nan
    s=run(native,r);assert s['solver_status'][1:4].tolist()==[-1]*3;assert s['initializations'].tolist()==[1,0,0,0,1]
    assert s['source_break'].tolist()==[False,True,False,False,True]
    np.testing.assert_array_equal(s['q'][1:4],np.tile(s['q'][0],(3,1)));assert not s['warm_start'].any()
    assert np.isnan(s['objective'][1:4]).all();assert np.all(s['temporal_objective']==0)
    audit_history(dict(s,time=r['time']))

def test_first_unobserved_uses_model_defaults(native):
    r=record(native,1);r['position_valid'][:]=False;r['rotation_valid'][:]=False;r['frames'][:]=np.nan
    s=run(native,r);assert s['initializations'][0]==0
    x=s['q'][:,[native.fk.index[n] for n in native.fk.free]]
    np.testing.assert_array_equal(x[0],np.clip([native.fk.defaults[native.fk.index[n]] for n in native.fk.free],native.fk.lo,native.fk.hi))

def test_future_mutation_cannot_change_past_and_no_cross_motion_history(native):
    r=record(native);b=copy.deepcopy(r);b['frames'][3:,:,:3,3]+=[1,0,0];a,z=run(native,r),run(native,b)
    for k in a:np.testing.assert_array_equal(a[k][:3],z[k][:3])
    s=ContinuityProjector(native,CONFIG);s.step(['a'],{k:v[:1] for k,v in r.items()});other=s.step(['b'],{k:v[1:2] for k,v in r.items()})
    assert not other['warm_start'][0]
    with pytest.raises(PermissionError,match='Noncausal'):s.step(['a'],{k:v[:1] for k,v in r.items()})

def test_status_zero_is_cold_but_not_source_break(native):
    r=record(native,2);s=ContinuityProjector(native,CONFIG);s.step(['a'],{k:v[:1] for k,v in r.items()});s.base.history['a']['status']=0
    z=s.step(['a'],{k:v[1:] for k,v in r.items()});assert not z['warm_start'][0] and not z['source_break'][0] and z['temporal_objective'][0]==0

@pytest.mark.parametrize('step,dt,cut',[(.5,.01,False),(.501,.1,False),(.501,.01,True),(2,.2,False)])
def test_root_requires_both_strict_thresholds(native,step,dt,cut):
    r=record(native,2);r['time'][1]=dt;r['frames'][1,0,:3,3]+=[step,0,0];rows=[{k:v[i] for k,v in r.items()} for i in range(2)]
    assert bool(source_break(*rows))==cut

@pytest.mark.parametrize('indices,angle,dt,cut',[([0],59.999999,.01,False),([0],61,.1,False),([0],61,.01,True),([3,4],100,.01,False),([3,4,5],100,.01,True),([3,4,5],100,.1,False)])
def test_rotation_endpoint_masks_and_coherent_count(native,indices,angle,dt,cut):
    r=record(native,2);r['time'][1]=dt;r['frames'][1,indices,:3,:3]=r['frames'][0,indices,:3,:3]@Rotation.from_euler('x',angle,degrees=True).as_matrix()
    assert bool(source_break(*[{k:v[i] for k,v in r.items()} for i in range(2)]))==cut
    r['rotation_valid'][:,indices]=False
    assert source_break(*[{k:v[i] for k,v in safe_observation(r).items()} for i in range(2)])==0

def test_segment_derivatives_keep_short_and_unobserved_rows_nan():
    t=np.arange(12)*.01;q=np.column_stack([t*t,3*t]);cut=np.zeros(11,bool);cut[[2,4,8]]=True;obs=np.ones(12,bool);obs[5]=False
    qd,qdd,label=segmented_derivatives(q,t,cut,obs)
    assert np.isnan(qd[3:6]).all();assert np.isnan(qdd[3:6]).all();assert np.isfinite(qdd[[0,1,2,6,7,8,9,10,11]]).all()
    changed=q.copy();changed[9:]+=1000
    a,b,_=segmented_derivatives(changed,t,cut,obs)
    np.testing.assert_array_equal(qd[:9],a[:9]);np.testing.assert_array_equal(qdd[:9],b[:9]);assert len(label)==len(t)

def test_native_roundtrip_and_segmented_dynamics_do_not_bridge_source_cut(native,tmp_path):
    from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
    from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import native_audit_source
    from motiogen.evalkit.alignment.core.continuity_audit_v3_1 import dynamics_audit
    from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
    from motiogen.evalkit.alignment.core.certification import evaluate
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    r=record(native,6);r['frames'][3:,:,:3,3]+=[1,0,0];z=run(native,r)
    z.update(time=r['time'],coordinate_names=np.array(native.fk.names))
    assert z['source_break'].tolist()==[False,False,False,True,False,False]
    r['features']=evaluate(type('Names',(),{'names':CANONICAL_BODIES})(),r['frames'],native.mapping['public_features'])
    a=NativeAudit(native,tmp_path);result=a.record(native_audit_source(r,z),z)
    assert result['audit']['canonical_position_max_m']<=1e-10
    fixture=tmp_path/'old_dynamics.npz';np.savez_compressed(fixture,indices=np.arange(6),raw_ID=np.zeros_like(z['q']))
    probe=NativeDynamicsProbe(native.freeze['model'],native.fk.names);d=dynamics_audit(probe,z,asset(fixture),tmp_path/'dynamics')
    assert d['defined_frames']==6 and d['undefined_frames']==0 and d['finite']
    assert d['new_unsegmented_derivatives_computed'] is False
    with np.load(d['derivatives']['path'],allow_pickle=False) as values:
        assert values['source_derivative_segment'].tolist()==[0,0,0,1,1,1]
        for lo,hi in ((0,3),(3,6)):
            expected=np.gradient(np.gradient(z['q'][lo:hi],r['time'][lo:hi],axis=0),r['time'][lo:hi],axis=0)
            np.testing.assert_array_equal(values['qdd'][lo:hi],expected)

def test_inverse_dynamics_never_called_for_short_or_unobserved_segments(tmp_path):
    from motiogen.evalkit.alignment.core.continuity_audit_v3_1 import dynamics_audit
    class Probe:
        def __init__(self):self.calls=[]
        def inverse_dynamics(self,q,qd,qdd):
            self.calls.append((q.copy(),qd.copy(),qdd.copy()));return qdd.copy()
    t=np.arange(8)*.01;q=np.column_stack((t*t,t));q[3:]+=1000
    cut=np.zeros(8,bool);cut[[3,5,6]]=True;observed=np.ones(8,bool);observed[5]=False
    ledger=dict(time=t,q=q,coordinate_names=np.array(['pelvis_tx','knee_angle_l']),source_break=cut,observed=observed,solver_status=np.where(observed,1,-1))
    old=tmp_path/'old.npz';np.savez_compressed(old,indices=np.arange(8),raw_ID=np.zeros_like(q))
    p=Probe();result=dynamics_audit(p,ledger,asset(old),tmp_path/'strict')
    assert len(p.calls)==3 and result['defined_frames']==3 and result['undefined_frames']==5
    assert result['undefined_requested_samples']==5 and not result['new_unsegmented_derivatives_computed']
    with np.load(result['arrays']['path'],allow_pickle=False) as z:np.testing.assert_array_equal(z['indices'],[0,1,2])
    with np.load(result['derivatives']['path'],allow_pickle=False) as z:
        assert np.isnan(z['qdd'][3:]).all() and np.isnan(z['residual_ID'][3:]).all()
        assert z['ID_status'].tolist()==[1,1,1,-1,-1,-1,-1,-1]
