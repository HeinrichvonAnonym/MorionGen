import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.articulated import FixedSkeleton, compile_osim, NativeOSIM
from motiogen.evalkit.alignment.fixed_tree_ik import FixedTreeIK, forward, euler, calibrate_geometry
from motiogen.evalkit.alignment.pig_tracking import chord, hip_offsets, observability, functional_frame_anchor
from motiogen.evalkit.rom.geometry import articulated_ball_features

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT/'config/evalkit_osim_alignment_v1/andy_optical_pig_v1.json').read_text())


def fixture():
    rng = np.random.default_rng(2274)
    offsets = rng.normal(0, .15, (17, 3)); offsets[0] = 0
    sk = FixedSkeleton(tuple(CFG['names']), tuple(CFG['parents']), offsets, tuple(CFG['intrinsic_orders']))
    # Four independent surface points on every body for the numerical oracle;
    # the real 42-marker mask/observability is tested separately, not fabricated.
    owners = np.repeat(np.arange(17), 4)
    sites = rng.normal(0, .08, (68, 3))
    q = Rotation.from_rotvec(rng.normal(0, .25, (8*17, 3))).as_matrix().reshape(8, 17, 3, 3)
    root = rng.normal(0, .3, (8, 3))
    return rng, sk, owners, sites, q, root


def test_approved_topology_and_marker_semantics():
    assert len(CFG['names']) == 17 and len(CFG['markers']) == 42
    assert 6+3*(len(CFG['names'])-1) == 54
    assert CFG['auxiliary_markers'] == ['RBAK'] and 'RBAK' not in CFG['markers']
    assert CFG['markers']['C7']['body'] == 'Thorax'
    assert CFG['markers']['LTOE']['body'] == 'LFoot'
    o = observability(CFG)
    assert o['LHand']['direct_observation'] == 'point position'
    assert 'no independent axial' in o['LThigh']['direct_observation']


def test_chord_reference_and_degenerate_geometry():
    a,b,c = [np.array([x])*.001 for x in ([468.14,325.09,673.12],[355.90,365.38,940.69],[452.35,329.06,524.77])]
    out = chord(a,b,c,.0595)
    np.testing.assert_allclose(out[0], np.array([396.25,347.92,518.63])*.001, atol=6e-6)
    np.testing.assert_allclose(np.linalg.norm(out-c,axis=-1), .0595, atol=1e-14)
    np.testing.assert_allclose(np.sum((out-c)*(out-b),axis=-1),0,atol=1e-14)
    assert np.isnan(chord(c,c,c,.0595)).all()
    h = hip_offsets(.88,.2,.00625)
    np.testing.assert_allclose(h['L']*[1,1,-1],h['R'])


def test_whole_chain_jacobian_native_osim_and_perturbations(tmp_path):
    rng,sk,owners,sites,q,root = fixture()
    ik = FixedTreeIK(sk,owners,sites)
    pred,J = ik.evaluate(q,root,True)
    for j in (0,1,3,4,12,16):
        for axis in range(3):
            step = np.eye(3)[axis]*1e-6
            plus,minus = q.copy(),q.copy()
            plus[:,j] = q[:,j] @ Rotation.from_rotvec(step).as_matrix()
            minus[:,j] = q[:,j] @ Rotation.from_rotvec(-step).as_matrix()
            numeric = (ik.evaluate(plus,root)-ik.evaluate(minus,root))/(2e-6)
            np.testing.assert_allclose(numeric,J[...,3*j+axis],atol=3e-9)
    landmarks = {name:{'p'+str(i):sites[i].tolist() for i in np.flatnonzero(owners==j)} for j,name in enumerate(sk.names)}
    receipt = compile_osim(sk,tmp_path/'pig.osim',actor_id='andy/test:optical',
        geometry_evidence={'status':'pending','reference_origin':'known_state'},diagnostic_candidate=True,
        world_up='Y',landmarks=landmarks)
    native = NativeOSIM(receipt)
    assert native.model.getBodySet().getSize()==17
    assert native.model.getCoordinateSet().getSize()==54
    assert native.model.getConstraintSet().getSize()==0
    assert native.model.getForceSet().getSize()==0
    actual = native.evaluate(euler(sk,q),root)
    R,O=forward(sk,q,root)
    np.testing.assert_allclose(actual[...,:3,:3],R,atol=1e-12)
    np.testing.assert_allclose(actual[...,:3,3],O,atol=1e-12)
    np.testing.assert_allclose(actual[...,:3,3][:,owners]+np.einsum('tmij,mj->tmi',actual[...,:3,:3][:,owners],sites),pred,atol=1e-12)
    wrong=sites.copy();wrong[0]+=.01
    assert np.max(np.linalg.norm(FixedTreeIK(sk,owners,wrong).evaluate(q,root)-pred,axis=-1))>.01


def test_global_ik_recovery_masks_world_basis_and_failure_budget():
    rng,sk,owners,sites,q,root = fixture();ik=FixedTreeIK(sk,owners,sites)
    p=ik.evaluate(q,root);p[0,0]=np.nan
    init=q @ Rotation.from_rotvec(rng.normal(0,.04,(8*17,3))).as_matrix().reshape(q.shape)
    cfg={**CFG['ik'],'gradient_tolerance':1e-10,'relative_cost_tolerance':1e-10,'step_tolerance':1e-10}
    got,r,pred,status,_=ik.solve(p,init,root+.01,cfg)
    assert np.all(status>0)
    assert np.nanmax(np.linalg.norm(p-pred,axis=-1))<1e-6
    basis=Rotation.from_rotvec([.4,-.2,.8]).as_matrix();move=np.array([3.,2.,1.])
    qp=init.copy();qp[:,0]=basis@qp[:,0]
    g2,r2,p2,s2,_=ik.solve(p@basis.T+move,qp,(root+.01)@basis.T+move,cfg)
    np.testing.assert_allclose(p2,pred@basis.T+move,atol=1e-6)
    bad=ik.solve_batch(p,init,root+.01,{**cfg,'max_iterations':0})
    assert np.all(bad[3]==0)
    empty=ik.solve_batch(np.full_like(p,np.nan),init,root,cfg)
    assert np.all(empty[3]==-1)


def test_geometry_joint_step_keeps_shared_exact_model():
    _,sk,owners,sites,q,root=fixture();p=FixedTreeIK(sk,owners,sites).evaluate(q,root)
    offset,s=calibrate_geometry(sk,owners,q,root,p,np.ones(len(p))/len(p),sk.offsets_m,sites,CFG['calibration_objective'])
    np.testing.assert_allclose(offset,sk.offsets_m,atol=1e-10)
    np.testing.assert_allclose(s,sites,atol=1e-10)


def test_sparse_chain_cannot_claim_convergence_from_a_clipped_tiny_step():
    rng,sk,_,_,q,root=fixture()
    owners=[sk.names.index(v['body']) for v in CFG['markers'].values()]
    sites=rng.normal(0,.08,(len(owners),3))
    ik=FixedTreeIK(sk,owners,sites);p=ik.evaluate(q,root)
    p[rng.random(p.shape[:2])<.3]=np.nan
    init=q @ Rotation.from_rotvec(rng.normal(0,1.2,(8*17,3))).as_matrix().reshape(q.shape)
    got,r,pred,status,_=ik.solve(p,init,root+.1,CFG['ik'])
    _,J=ik.evaluate(got,r,True);valid=np.isfinite(p).all(-1)
    residual=np.where(valid[...,None],pred-p,0.)
    gradient=np.einsum('tmid,tmi->td',J*valid[...,None,None],residual)
    assert np.max(np.abs(gradient[status>0]),initial=0)<.001


def test_shoulder_public_feature_uses_thorax_not_clavicle():
    _,sk,_,_,q,root=fixture();R,P=forward(sk,q,root)
    binding={'shoulder_l':{'centres':['LUpperArm','LForearm','LHand'],'proximal_frame':'Thorax','side':'l','feature':'shoulder'}}
    a=articulated_ball_features(P,R,sk.names,binding)
    other=R.copy();other[:,3]=Rotation.from_rotvec([1.,.5,.2]).as_matrix()
    b=articulated_ball_features(P,other,sk.names,binding)
    np.testing.assert_allclose(a['shoulder_l'],b['shoulder_l'])


def test_functional_anchor_recovers_shared_centres_and_reports_unexcited_nullspace():
    rng=np.random.default_rng(21);a=np.array([.02,.12,-.01]);b=np.array([0,-.16,.01]);rows=[]
    for n in (17,49):
        Rp=Rotation.random(n,random_state=rng).as_matrix();Rc=Rotation.random(n,random_state=rng).as_matrix()
        op=rng.normal(size=(n,3));oc=op+np.einsum('tij,j->ti',Rp,a)-np.einsum('tij,j->ti',Rc,b)
        rows.append((Rp,op,Rc,oc))
    value,report=functional_frame_anchor(rows,np.zeros(6))
    np.testing.assert_allclose(value,np.r_[a,b],atol=1e-12)
    assert report['rank']==6 and not report['validation_actions_used']
    R=np.tile(np.eye(3),(10,1,1));op=np.zeros((10,3));oc=np.tile(a-b,(10,1))
    prior=np.r_[a+[.1,0,0],b+[.1,0,0]]
    value,report=functional_frame_anchor([(R,op,R,oc)]*2,prior)
    assert report['rank']==3
    np.testing.assert_allclose(value,prior,atol=1e-12)
