"""Independent geometry objective checks and unchanged-core calibration control."""
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from motiogen.evalkit.alignment.core import selected_anchor_calibration as selected
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment import native_optical_tracking as native
from motiogen.evalkit.alignment import han_anchor_pilot as adapter


def fixture():
    sk=compiler.FixedSkeleton(('root','child'),(-1,0),np.array([[0.,0,0],[.03,.4,.02]]),('ZXY','ZXY'))
    sites=np.array([[.1,0,0],[0,.1,0],[0,0,.1]]*2);owners=np.repeat([0,1],3)
    q=Rotation.from_rotvec(np.random.default_rng(8).normal(0,.2,(24,3))).as_matrix().reshape(12,2,3,3)
    root=np.zeros((12,3));p=solver.ReviewedFixedTreeIK(sk,owners,sites).evaluate(q,root)
    return sk,owners,sites,q,root,p


def test_prior_removal_matches_independent_residual_least_squares():
    sk,owners,sites,q,root,p=fixture();offset_prior=sk.offsets_m.copy();offset_prior[1]+=[.02,-.03,.01]
    config=dict(offset_prior_m=.02,local_attachment_prior_m=.03,marker_scale_m=.01);weights=np.full(len(p),1/len(p))
    for free in [(),('child',)]:
        off,local=selected.selected_anchor_geometry(sk,owners,q,root,p,weights,offset_prior,sites,config,free)
        initial=np.r_[offset_prior[1],sites.ravel()]
        def residual(x):
            tree=compiler.FixedSkeleton(sk.names,sk.parents,np.vstack([np.zeros(3),x[:3]]),sk.orders)
            error=solver.ReviewedFixedTreeIK(tree,owners,x[3:].reshape(-1,3)).evaluate(q,root)-p
            penalty=[(x[3:]-sites.ravel())/.03]
            if not free:penalty.append((x[:3]-offset_prior[1])/.02)
            return np.r_[(error*np.sqrt(weights)[:,None,None]/.01).ravel(),*penalty]
        fit=least_squares(residual,initial,gtol=1e-12,xtol=1e-12,ftol=1e-12)
        assert np.max(abs(np.r_[off[1],local.ravel()]-fit.x))<1e-8


def test_empty_prior_mask_reproduces_original_outer_calibration(tmp_path):
    sk,owners,sites,q,root,p=fixture();names=tuple('abcdef');t=np.arange(len(p))*.01
    raws=[pre.RawMotion('test',n,'calibration',names,p,t,np.zeros(p.shape[:2],np.uint8)) for n in ('one','two')]
    ps=pre.scan_dataset(raws,expected=[(r.actor,r.motion,r.role) for r in raws],
        groups={'root':dict(markers=list('abc'),interpretation='known rigid'),
                'child':dict(markers=list('def'),interpretation='known rigid')},bilateral={},output=tmp_path/'screen.json')
    world,_=selected.forward(sk,q,root)
    args=dict(analytic_world_rotations=[world,world],interval_s=.03,maximum_iterations=2)
    a=solver.calibrate(sk,names,owners,sites,raws,ps,**args)
    b=selected.calibrate_selected_anchors(sk,names,owners,sites,raws,ps,**args)
    assert np.array_equal(a[0].offsets_m,b[0].offsets_m) and np.array_equal(a[1],b[1])
    b[2].pop('free_offset_bodies');assert a[2]==b[2]


def test_monitor_fitting_is_one_way_and_uses_original_valid_observations():
    sk,owners,sites,q,root,p=fixture();snapshot=[x.copy() for x in (sk.offsets_m,q,root)]
    p[0,0]=np.nan;got,count=selected.conditional_monitor_sites(sk,owners,p,q,root,np.ones(len(p)))
    assert np.max(abs(got-sites))<1e-12 and count[0]==len(p)-1
    assert all(np.array_equal(a,b) for a,b in zip(snapshot,(sk.offsets_m,q,root)))


def test_role_layer_preserves_native_95_and_body_clusters():
    root=Path(__file__).resolve().parents[2];cfg=native.profile(root,'han');before=list(cfg['markers'])
    assert len(adapter.primary_names(cfg,'A'))==95 and len(adapter.primary_names(cfg,'B'))==89
    assert set(before)-set(adapter.primary_names(cfg,'B'))==set(adapter.MONITORS)
    assert list(cfg['markers'])==before


def test_root_and_duplicate_anchor_requests_are_rejected():
    sk,owners,sites,q,root,p=fixture();config=dict(offset_prior_m=.02,local_attachment_prior_m=.03,marker_scale_m=.01)
    for free in [('root',),('child','child'),('missing',)]:
        with pytest.raises(ValueError):
            selected.selected_anchor_geometry(sk,owners,q,root,p,np.ones(len(p)),sk.offsets_m,sites,config,free)
