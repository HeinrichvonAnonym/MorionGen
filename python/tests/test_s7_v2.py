"""S7-v2 observed hubs, D-only spatial seed and segment C1 bounded clocks."""
from pathlib import Path
import dataclasses
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.k2_fixed_actor import FixedActorSolver,load_capability
from motiogen.evalkit.alignment.core.k2_position_initialization import PositionGeometrySeed
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import MaskSafeProjector
from motiogen.evalkit.alignment.core.s7_metrics import interpolate_trajectory
from motiogen.evalkit.alignment.s7_degradation import build_rig,source_rest,retarget
from motiogen.evalkit.alignment.s7_formats import public_names,SEGMENTS
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'
PROTOCOL=asset(CFG/'s7_k2_fixed_actor_v2.json');OUT=Path(read(PROTOCOL)['output_root']);PANEL=read(asset(CFG/'s7_development_panel_v2.json'))
def solver(method='motionlcm'):
    actor='bvh/AirplaneRiveting/S01';c=next(r for r in read(asset(OUT/'capabilities.json'))['entries'] if r['actor_id']==actor and r['arm']=='C')
    w=next(w['window_id'] for w in PANEL['windows'] if w['actor_id']==actor)
    return FixedActorSolver(load_capability(c['capability'],actor_id=actor,window_id=w,method=method,protocol_ref=PROTOCOL),method),w

def synthetic(s,yaw=0,lift=0):
    fk=s.projector.fk;x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    x[0,fk.fi['pelvis_rotation']]=np.deg2rad(yaw)
    for side in ['l','r']:x[0,fk.fi['arm_flex_'+side]]=np.deg2rad(lift)
    R,P=s.projector.canonical(x,np.eye(3)[None]);T=np.tile(np.eye(4),(1,15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
    return x,dict(time=np.array([0.]),frames=T,position_valid=np.ones((1,15),bool),rotation_valid=np.zeros((1,15),bool))

@pytest.mark.parametrize('yaw',[-180,-90,90,180])
@pytest.mark.parametrize('lift',[0,60,85])
def test_position_seed_world_branch_and_lift(yaw,lift):
    s,_=solver();truth,r=synthetic(s,yaw,lift);x=PositionGeometrySeed(s.projector).initialize(r)
    R,P=s.projector.canonical(x,np.eye(3)[None]);expected=r['frames']
    np.testing.assert_allclose(R[:,0],expected[:,0,:3,:3],atol=1e-10,rtol=0)
    for a,b in [(3,5),(4,6),(9,11),(10,12)]:
        u=P[:,b]-P[:,a];v=expected[:,b,:3,3]-expected[:,a,:3,3]
        assert np.all(np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))>.995)
    assert np.all(x>=s.projector.fk.lo) and np.all(x<=s.projector.fk.hi)

def test_position_seed_does_not_use_masked_cached_components():
    s,_=solver();_,r=synthetic(s,90,60);r['position_valid'][:,[1,3,9]]=False
    changed={k:v.copy() for k,v in r.items()};changed['frames'][:,:,:3,:3]=np.nan;changed['frames'][:,[1,3,9],:3,3]=np.nan
    seed=PositionGeometrySeed(s.projector);np.testing.assert_array_equal(seed.initialize(r),seed.initialize(changed))

def test_rotation_initializer_unchanged():
    s,w=solver('ardy');_,r=synthetic(s,90,60);r['rotation_valid'][:]=True
    old=FixedActorSolver(dataclasses.replace(s.capability,position_initialization='legacy_mask_safe'),'ardy')
    for t in [0.,.033,.067]:
        r['time'][:]=t;a=s.step([w],r);b=old.step([w],r)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(PositionGeometrySeed(s.projector).initialize(r),MaskSafeProjector(s.projector).initialize(r))

@pytest.mark.parametrize('actor',['bvh/AirplaneRiveting/S02','andy/5521'])
@pytest.mark.parametrize('method',['ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'])
def test_rig_canonical_basis_and_observed_hubs_are_not_swung(actor,method):
    a=next(a for a in PANEL['actors'] if a['actor_id']==actor);rig=build_rig(a,method,ROOT);rest,B=source_rest(a)
    T=np.tile(np.eye(4),(2,15,1,1));T[...,:3,:3]=Rotation.from_euler('Y',np.array([.3,-.7])[:,None]).as_matrix()[:,None];T[...,:3,3]=np.einsum('nij,bj->nbi',T[:,0,:3,:3],rest)
    r=dict(time=np.array([0.,.05]),frames=T,position_valid=np.ones((2,15),bool),rotation_valid=np.ones((2,15),bool))
    r['frames'][:,9,:3,3]+=[.1,.1,.1];r['frames'][:,3,:3,3]+=[.15,0,0]
    P,R,_,_=retarget(r,rig);names=public_names(rig['names'])
    for j,body in [(0,'Pelvis'),(1,'Thorax')]:np.testing.assert_allclose(R[:,names.index(SEGMENTS[body])],T[:,j,:3,:3],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(rig['canonical_basis'],np.eye(3));assert not any(rig['observed_nodes'][i] for i,n in enumerate(rig['source_nodes']) if n is None)

def ledger(t,q,cut=None):
    n=len(t);cut=np.zeros(n,bool) if cut is None else cut
    return dict(time=np.array(t,float),q=np.array(q,float)[:,None],observed=np.ones(n,bool),source_segment_id=np.cumsum(cut),solver_status=np.ones(n,int),coordinate_names=np.array(['q']))

def test_pchip_exact_nodes_monotone_bounds_and_C1():
    z=ledger([0,1,2,3],[0,.2,.8,1]);u=np.linspace(0,3,3001);r=interpolate_trajectory(z,u)
    np.testing.assert_array_equal(r['q'][[0,1000,2000,3000]],z['q']);assert np.min(r['q'])>=0 and np.max(r['q'])<=1 and np.all(np.diff(r['q'][:,0])>=0)
    eps=1e-5
    for t in [1,2]:
        x=interpolate_trajectory(z,np.array([t-eps,t,t+eps]))['q'][:,0];assert abs((x[1]-x[0])/eps-(x[2]-x[1])/eps)<1e-4
    assert np.max(abs(r['q'][:,0]-np.interp(u,z['time'],z['q'][:,0])))>.01

def test_pchip_segments_short_fallback_missing_and_no_angular_unwrap():
    z=ledger([0,1,2,3,4],[179,-179,0,4,8],np.array([False,False,True,False,False]))
    u=np.array([-.1,0,.5,1,1.5,2,2.5,4,4.1]);r=interpolate_trajectory(z,u)
    assert not r['observed'][[0,4,8]].any();assert r['q'][2,0]==0
    np.testing.assert_array_equal(r['q'][[1,3,5,7],0],[179,-179,0,8])
    z['observed'][3]=False;r=interpolate_trajectory(z,np.array([2.5,3,3.5]));assert not r['observed'].any()

def test_out_of_domain_lift_seed_clips_but_does_not_claim_target_reached():
    s,_=solver();_,r=synthetic(s,0,120);x=PositionGeometrySeed(s.projector).initialize(r);fk=s.projector.fk
    assert x[0,fk.fi['arm_flex_l']]==fk.hi[fk.fi['arm_flex_l']]
    _,P=s.projector.canonical(x,np.eye(3)[None]);assert np.linalg.norm(P[:,5]-r['frames'][:,5,:3,3])>.05

def test_position_v2_future_frame_never_changes_current_solution():
    a,w=solver();b,_=solver();_,r=synthetic(a,-90,60)
    for t in [0.,.05,.1]:
        r['time'][:]=t;left=a.step([w],r);right=b.step([w],r)
        np.testing.assert_array_equal(left['q'],right['q'])
    changed={k:v.copy() for k,v in r.items()};changed['time'][:]=.15;changed['frames'][...,:3,3]+=[.5,0,.2]
    before=left['q'].copy();a.step([w],changed)
    np.testing.assert_array_equal(left['q'],before)

def test_rotation_format_with_sparse_masks_still_uses_legacy_initializer():
    a,w=solver('ardy');b=FixedActorSolver(dataclasses.replace(a.capability,position_initialization='legacy_mask_safe'),'ardy')
    _,r=synthetic(a,90,60)
    for t in [0.,.05]:
        r['time'][:]=t;left=a.step([w],r);right=b.step([w],r)
        for k in left:np.testing.assert_array_equal(left[k],right[k])
