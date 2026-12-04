import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment.fixed_tree_ik import FixedTreeIK
from motiogen.evalkit.alignment.fixed_tree_ik_review import ReviewedFixedTreeIK,causal_analytic_initial,solve_review,TRACE_FIELDS


def fixture():
    sk=FixedSkeleton(('root','child'),(-1,0),np.array([[0.,0,0],[0,.3,0]]),('ZXY','ZXY'))
    sites=np.array([[.1,0,0],[0,.2,0],[0,0,.15],[-.1,-.2,-.15]])
    cfg={'max_iterations':60,'gradient_tolerance':1e-6,'relative_cost_tolerance':1e-6,
         'step_tolerance':1e-6,'initial_damping':.001,'maximum_rotation_step_rad':.35,'chunk_frames':256}
    return sk,sites,cfg


def test_final_update_gradient_is_checked_without_changing_the_pose():
    sk,sites,cfg=fixture();ik=ReviewedFixedTreeIK(sk,[0]*4,sites)
    q=np.tile(np.eye(3),(1,2,1,1));root=np.zeros((1,3));p=sites[None]+[.01,.02,.03]
    cfg={**cfg,'max_iterations':1,'initial_damping':1e-9}
    old=ik.solve_diagnosed_batch(p,q,root,cfg,final_gradient_check=False)
    new=ik.solve_diagnosed_batch(p,q,root,cfg)
    assert old[3].tolist()==[0] and new[3].tolist()==[1]
    for j in [0,1,2,4]:np.testing.assert_array_equal(old[j],new[j])
    assert new[5]['final_gradient_inf'][0]<=cfg['gradient_tolerance']
    assert new[5]['trace'].shape[1]==len(TRACE_FIELDS)


def test_instrumentation_replays_v3_and_doubled_budget_has_same_prefix():
    sk,sites,cfg=fixture();old=FixedTreeIK(sk,[0]*4,sites);new=ReviewedFixedTreeIK(sk,[0]*4,sites)
    rng=np.random.default_rng(31);q=np.tile(np.eye(3),(8,2,1,1));root=np.zeros((8,3))
    target=np.repeat(Rotation.from_rotvec(rng.normal(size=(8,3))).as_matrix()[:,None],2,axis=1)
    p=old.evaluate(target,rng.normal(size=(8,3)));p[2,0]=np.nan;p[4,2]=np.nan
    a=old.solve_batch(p,q,root,cfg);b=new.solve_diagnosed_batch(p,q,root,cfg,final_gradient_check=False)
    for x,y in zip(a,b[:5]):np.testing.assert_array_equal(x,y)
    short={**cfg,'max_iterations':2};c=new.solve_diagnosed_batch(p,q,root,short)
    d=new.solve_diagnosed_batch(p,q,root,{**short,'max_iterations':4})
    t0=c[5]['trace'];t1=d[5]['trace'];np.testing.assert_array_equal(t0[t0[:,2]==0],t1[(t1[:,2]==0)&(t1[:,0]<=2)])


def test_causal_initialization_never_borrows_future_or_expired_frames():
    sk,sites,cfg=fixture();ik=ReviewedFixedTreeIK(sk,[0]*4,sites);t=np.array([0.,.05,.2,.25])
    frames=np.tile(np.eye(3),(4,2,1,1));frames[1:3]=np.nan
    frames[3]=Rotation.from_rotvec([0,0,1.]).as_matrix();p=np.tile(sites,(4,1,1))
    p[1]+=[1,2,3]
    q,root,source=causal_analytic_initial(ik,frames,p,t,.1)
    assert source[:,0].tolist()==[0,0,-1,3]
    np.testing.assert_allclose(root[1],[1,2,3],atol=1e-14)
    changed=frames.copy();changed[3]=Rotation.from_rotvec([1,0,0]).as_matrix()
    q2,r2,_=causal_analytic_initial(ik,changed,p,t,.1)
    np.testing.assert_array_equal(q[:3],q2[:3]);np.testing.assert_array_equal(root[:3],r2[:3])


def test_history_is_from_completed_past_blocks_only_and_does_not_impute_points():
    sk,sites,cfg=fixture();ik=ReviewedFixedTreeIK(sk,[0]*4,sites);n=6
    q=np.tile(np.eye(3),(n,2,1,1));root=np.zeros((n,3));p=sites[None]+np.arange(n)[:,None,None]*.001
    p[3,0]=np.nan;copy=p.copy();t=np.arange(n)/120
    value=solve_review(ik,p,q,root,t,cfg,final_gradient_check=True,causal_history=True,
        history_max_age_s=.1,block_frames=2,baseline_failures=np.zeros(n,bool),log_error_m=1.,always_log_frames=[0])
    history=value[5]['history_source'];assert history[:2].tolist()==[-1,-1]
    assert np.all(history[2:4]<2) and np.all(history[4:6]<4)
    np.testing.assert_array_equal(p,copy)
