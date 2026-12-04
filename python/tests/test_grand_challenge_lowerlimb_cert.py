"""Production scope, source invariance, multi-action equivalence and native formulas."""
from pathlib import Path
import copy,json,sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment import grand_challenge_tracking as a
from motiogen.evalkit.alignment.core import optical_prescreen as pre,osim_compiler as compiler,certification as cert,fixed_tree_solver as solver
from motiogen.evalkit.alignment.core.feature_geometry import forward
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'python/scripts'))
import osim_grand_challenge_lowerlimb_cert as run


def synthetic(count=4):
    cfg=a.profile('3');offsets=np.array([[0,0,0],[0,-.1,-.09],[0,-.4,0],[0,-.4,0],[0,-.1,.09],[0,-.4,0],[0,-.4,0]])
    sk=compiler.FixedSkeleton(tuple(cfg['names']),tuple(cfg['parents']),offsets,('ZXY',)*7)
    sites={'rasis':[0,0,.15],'lasis':[0,0,-.15],'rpsis':[-.15,0,.13],'lpsis':[-.15,0,-.13]}
    for side,sgn in [('l',-1),('r',1)]:
        for part in ('thigh','shank'):
            for name,value in [('superior',[0,-.1,0]),('inferior',[0,-.3,0]),('lateral',[0,-.2,sgn*.06])]:sites[side+part+name]=value
        for name,value in [('heel',[-.05,-.05,0]),('toe',[.2,-.05,0]),('midfootlateral',[.05,-.05,sgn*.05]),('midfootsuperior',[.05,0,0])]:sites[side+name]=value
    local=np.array([sites[n] for n in cfg['marker_names']]);owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in cfg['marker_names']])
    raws=[];rotations=[]
    for action in range(count):
        rng=np.random.default_rng(30+action);q=rng.uniform(-.5,.5,(24,7,3));R=Rotation.from_euler('ZXY',q.reshape(-1,3)).as_matrix().reshape(24,7,3,3)
        root=np.tile([.3,1.3,.5],(24,1));world,O=forward(sk,R,root)
        p=O[:,owners]+np.einsum('tmij,mj->tmi',world[:,owners],local)
        raw=pre.RawMotion('synthetic',f'action{action}','calibration',tuple(cfg['marker_names']),p,np.arange(24)*.01,np.zeros(p.shape[:2],np.uint8))
        raws.append(raw);rotations.append(world)
    return cfg,sk,owners,local,sites,raws,rotations


def receipt(tmp_path,raws,cfg,name):
    return pre.scan_dataset(raws,expected=[(r.actor,r.motion,r.role) for r in raws],
        groups={b:dict(markers=ms,interpretation='synthetic known geometry') for b,ms in a.ll.core_groups('3').items()},bilateral={},output=tmp_path/name)


def test_exact_207_scope_and_24_calibrations_reject_omissions():
    protocol=run.u.read(run.PROTOCOL);ledger=run.u.read(protocol['evidence']['effective_capture_ledger']);actors=run.select_actors(protocol,ledger)
    assert sum(len(x['records']) for x in actors)==207
    assert sum(r['role']=='calibration' for x in actors for r in x['records'])==24
    assert sum(r['frames'] for x in actors for r in x['records'])==123470
    bad=copy.deepcopy(ledger);bad['rows']=[r for r in bad['rows'] if not (r['competition']=='1' and r['trial']=='jw_ngait_2')]
    with pytest.raises(ValueError):run.select_actors(protocol,bad)


def test_native_sources_keep_original_masks_clocks_and_proper_basis():
    protocol=run.u.read(run.PROTOCOL);actors=run.select_actors(protocol,run.u.read(protocol['evidence']['effective_capture_ledger']))
    for actor in actors:
        sample=next((r for r in actor['records'] if r.get('native_C3D')),actor['records'][0]);raw=a.load_motion(sample,actor['config'])
        with np.load(sample['source_mask']['path']) as z:
            ix=[z['names'].tolist().index(n) for n in raw.names]
            np.testing.assert_array_equal(raw.reasons,z['reasons'][:,ix]);np.testing.assert_array_equal(raw.times,z['times'])
        B=np.array(raw.metadata['basis_matrix']);assert np.linalg.det(B)==1 and np.array_equal(B.T@B,np.eye(3))
        assert raw.metadata['repaired_points_used']==0 and raw.points.shape[1] in (23,24)


def test_surface_gauges_and_functional_child_origins_recover_known_tree():
    cfg,sk,owners,sites,_,raws,world=synthetic()
    for raw,expected in zip(raws,world):
        actual,_=a.source_frames(raw,cfg);np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=0)
    recovered,oi,local,frames,meta=a.seed(raws,cfg)
    np.testing.assert_array_equal(oi,owners);np.testing.assert_allclose(recovered.offsets_m,sk.offsets_m,atol=1e-12,rtol=0)
    np.testing.assert_allclose(local,sites,atol=1e-12,rtol=0)
    assert all(v['rank']==6 for v in meta['functional_anchors'].values())


def test_two_action_generalization_is_exact_core_calibration(tmp_path):
    cfg,sk,owners,sites,_,raws,frames=synthetic(2);ref=receipt(tmp_path,raws,cfg,'two.json')
    args=dict(analytic_world_rotations=frames,interval_s=.05,maximum_iterations=2,geometry_stop_m=.0001)
    original=solver.calibrate(sk,cfg['marker_names'],owners,sites,raws,ref,**args)
    extended=a.calibrate_actions(sk,cfg['marker_names'],owners,sites,raws,ref,**args)
    np.testing.assert_array_equal(original[0].offsets_m,extended[0].offsets_m);np.testing.assert_array_equal(original[1],extended[1])
    assert original[2]['history']==extended[2]['history']


def test_four_actions_equal_weight_no_validation_or_repair(tmp_path):
    cfg,sk,owners,sites,_,raws,frames=synthetic();ref=receipt(tmp_path,raws,cfg,'four.json')
    _,_,meta=a.calibrate_actions(sk,cfg['marker_names'],owners,sites,raws,ref,analytic_world_rotations=frames,interval_s=.05,maximum_iterations=2)
    assert meta['action_weight_sums']==[.25]*4 and meta['validation_records_used']==0 and meta['repaired_samples_used']==0
    bad=pre.RawMotion(raws[0].actor,raws[0].motion,'validation',raws[0].names,raws[0].points,raws[0].times,raws[0].reasons)
    with pytest.raises(ValueError):a.calibrate_actions(sk,cfg['marker_names'],owners,sites,[bad,*raws[1:]],ref,analytic_world_rotations=frames)


def test_seven_body_native_all_formula_and_world_invariance_probes(tmp_path):
    cfg,sk,owners,local,sites,raws,frames=synthetic()
    receipt=compiler.compile_model(sk,tmp_path/'synthetic.osim',actor_id='synthetic',geometry_evidence=dict(status='passed',reference_origin='test_known_geometry'),world_up='Y')
    assert compiler.audit_model(receipt)['couplers']==0
    mapping=a.public_features(sk,receipt['model'],sites);probe=cert.validate(sk,mapping,receipt)
    assert set(mapping['features'])=={'hip_l','hip_r','knee_l','knee_r','ankle_l','ankle_r'}
    assert probe['status']=='passed' and probe['case_count']==30
    assert max(probe['formula_max_error_deg'],probe['world_invariance_max_deg'])<=1e-8
    assert probe['native_FK_position_max_m']<=1e-10
    assert mapping['unobservable']==a.UNOBSERVABLE


def test_current_frame_initialization_has_no_future_fill():
    cfg,sk,owners,sites,local,raws,frames=synthetic(2);raw=raws[0]
    points=raw.points.copy();reasons=raw.reasons.copy();reasons[2:8,:]=16
    masked=pre.RawMotion(raw.actor,raw.motion,raw.role,raw.names,points,raw.times,reasons)
    actual=a.current_surface_rotations(masked,dict(local_sites_m=local),cfg)
    assert np.isnan(actual[2:8]).all();np.testing.assert_allclose(actual[8:],frames[0][8:],atol=1e-12,rtol=0)


def test_frozen_contract_and_existing_protocol_are_unchanged(monkeypatch):
    for path in [run.PROTOCOL,run.u.CFG/'grand_challenge_optical_disposition_v2.json',run.u.CFG/'optical_public_binding_acceptance_v1.json']:run.frozen_baseline(path)
    cfg=run.u.read(run.EXECUTION);assert cfg['calibration_max_iterations']==200 and cfg['geometry_stop_m']==.0001
    assert cfg['ik']==solver.DEFAULT_IK and cfg['history_max_age_s']==.1
    # Audit merged implementation paths; keep all frozen input references intact.
    monkeypatch.setattr(run.u, "ROOT", ROOT)
    monkeypatch.setattr(run.u, "CFG", ROOT/"config/evalkit_osim_alignment_v1")
    deps=run.u.dependencies(run.__file__);assert not deps['frozen_historical_imports']
    assert all(Path(r['path']).stat().st_size<500000 for r in [run.u.asset(run.EXECUTION),run.u.asset(run.POLICY)])
