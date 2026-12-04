"""Source identity, calibration-only policy and new Han mapping regression."""
import json
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment import native_optical_tracking as adapter
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

ROOT=Path(__file__).resolve().parents[2]


def synthetic(tmp_path,masked=False):
    sk=compiler.FixedSkeleton(('root','child'),(-1,0),np.array([[0,0,0],[0,.5,0]]),('ZXY','ZXY'))
    sites=np.array([[0,0,0],[.2,0,0],[0,0,.2]]*2,float);owners=np.repeat([0,1],3)
    frames=np.broadcast_to(np.eye(3),(30,2,3,3)).copy();t=np.arange(30)*.01
    points=np.broadcast_to(sites+sk.offsets_m[owners],(30,6,3)).copy()
    reasons=np.zeros((30,6),np.uint8)
    if masked:points[:,0]=100;reasons[:,0]=2
    raws=[pre.RawMotion('test',name,'calibration',tuple('abcdef'),points.copy(),t,reasons) for name in ['one','two']]
    groups={'root':{'markers':list('abc'),'interpretation':'known'},'child':{'markers':list('def'),'interpretation':'known'}}
    ref=pre.scan_dataset(raws,expected=[('test',n,'calibration') for n in ['one','two']],groups=groups,bilateral={},output=tmp_path/'prescreen.json')
    return sk,sites,owners,frames,raws,ref


@pytest.mark.parametrize('masked',[False,True])
def test_calibration_reuses_known_tree_and_never_observes_masked_points(tmp_path,masked):
    sk,sites,owners,frames,raws,ref=synthetic(tmp_path,masked)
    fitted,new_sites,receipt=solver.calibrate(sk,list('abcdef'),owners,sites,raws,ref,
        analytic_world_rotations=[frames,frames],interval_s=.05,maximum_iterations=2)
    assert np.max(abs(fitted.offsets_m-sk.offsets_m))<1e-12
    assert np.max(abs(new_sites-sites))<1e-12
    assert receipt['repaired_samples_used']==0 and receipt['validation_records_used']==0
    assert receipt['original_calibration_frames']==[30,30]
    assert receipt['time_grid_does_not_reduce_full_IK_or_acceptance_denominator']


def test_calibration_refuses_unscreened_or_validation_input(tmp_path):
    sk,sites,owners,frames,raws,ref=synthetic(tmp_path)
    altered=pre.RawMotion('test','one','calibration',raws[0].names,raws[0].points+.1,raws[0].times,raws[0].reasons)
    with pytest.raises(ValueError,match='Unscreened'):
        solver.calibrate(sk,list('abcdef'),owners,sites,[altered,raws[1]],ref,analytic_world_rotations=[frames,frames])
    validation=pre.RawMotion('test','one','validation',raws[0].names,raws[0].points,raws[0].times,raws[0].reasons)
    with pytest.raises(ValueError,match='Two original'):
        solver.calibrate(sk,list('abcdef'),owners,sites,[validation,raws[1]],ref,analytic_world_rotations=[frames,frames])


def test_causal_seed_is_bounded_on_full_clock_before_calibration_grid(tmp_path):
    sk,sites,owners,frames,raws,ref=synthetic(tmp_path)
    frames[1:]=np.nan
    _,_,receipt=solver.calibrate(sk,list('abcdef'),owners,sites,raws,ref,
        analytic_world_rotations=[frames,frames],interval_s=.05,maximum_iterations=1)
    for indices,seeds in zip(receipt['calibration_frame_indices'],receipt['initial_analytic_source']):
        for ix,seed in zip(indices,seeds):
            assert all(s<=ix and (s==-1 or (ix-s)*.01<=.1+1e-12) for s in seed)
            if ix>10:assert seed==[-1,-1]


def han_calibration(actor):
    cfg=adapter.profile(ROOT,'han')
    rows=adapter.read(ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/han/records_index.json')
    rows=[r for r in rows if r['actor']==actor and r['role']=='calibration']
    raw=[]
    for r in rows:
        e=adapter.read(r['evidence'])
        raw.append(adapter.load_motion({'actor_id':r['actor'],'motion':r['motion'],'role':r['role'],
            'prescreen_evidence':r['evidence'],'source':e['source_metadata']['source']},cfg))
    return cfg,raw


@pytest.mark.parametrize('actor',['han/s001','han/s002','han/s003','han/s004','han/s005','han/s006','han/s007'])
def test_all_original_han_calibrations_have_finite_seeds_and_valid_feature_formula(actor):
    cfg,raw=han_calibration(actor);sk,owners,sites,frames,seed=adapter.han_seed(raw,cfg)
    assert len(sk.names)==17 and sites.shape==(95,3)
    assert np.isfinite(sk.offsets_m).all() and np.isfinite(sites).all()
    for R in frames:
        good=np.isfinite(R).all((-1,-2));r=R[good]
        assert np.max(abs(r.swapaxes(-1,-2)@r-np.eye(3)))<1e-10
        assert np.max(abs(np.linalg.det(r)-1))<1e-10
    mapping=adapter.han_features(sk,{'path':'not_used','sha256':'not_used'},dict(zip(cfg['markers'],sites.tolist())))
    probes=cert.validate(sk,mapping)
    assert probes['status']=='passed'
    assert mapping['features']['shoulder_l']['proximal']=='Thorax'
    assert mapping['family']=='han_native_17'
    assert {k for k,v in mapping['features'].items() if v['approved_range']}=={
        'shoulder_l','shoulder_r','hip_l','hip_r','knee_l','knee_r','ankle_l','ankle_r'}
    assert cfg['basis']==[[1,0,0],[0,0,1],[0,-1,0]]


def test_profile_preserves_approved_marker_semantics():
    cfg=adapter.profile(ROOT,'han');m=cfg['markers']
    assert 'trunk_abdl' not in m and not {'head_l','head_r','head_front'}&set(m)
    for side in 'lr':
        assert m[side+'_thmb']['body']==side.upper()+'Hand'
        assert m['trunk_'+side+'_acro']['body']==side.upper()+'ShoulderGirdle'
        assert m[side+'_elb_lat']['body']==side.upper()+'UpperArm'
    assert cfg['child_frame_offset']==[0,0,0]


def test_native_marker_readback_keeps_time_before_marker_axis():
    T=np.broadcast_to(np.eye(4),(7,2,4,4)).copy()
    T[:,0,:3,3]=np.arange(21).reshape(7,3)
    T[:,1,:3,3]=np.arange(21,42).reshape(7,3)
    owners=np.array([1,0,1]);sites=np.array([[.1,.2,.3],[.2,.3,.4],[.3,.4,.5]])
    expected=np.array([[T[t,int(owner),:3,:3]@sites[m]+T[t,int(owner),:3,3]
                        for m,owner in enumerate(owners)] for t in range(7)])
    actual=adapter.native_markers(T,owners,sites)
    assert actual.shape==(7,3,3)
    assert np.array_equal(actual,expected)


def test_observability_respects_affine_cardinality_with_world_roundoff():
    rng=np.random.default_rng(91);p=rng.normal(size=(100,4,3))*.01+[14.1,2.3,-8.8]
    reason=np.zeros((100,4),np.uint8)
    for i in range(100):reason[i,i%5:]=1
    raw=pre.RawMotion('test','sparse','validation',tuple('abcd'),p,np.arange(100)*.01,reason)
    cfg={'names':['one'],'markers':{n:{'body':'one'} for n in 'abcd'}}
    counts,ranks=adapter.observability(raw,cfg)
    assert np.array_equal(counts[:,0],np.arange(100)%5)
    assert np.array_equal(ranks[:,0],np.minimum(3,np.maximum(counts[:,0].astype(int)-1,0)))
