from pathlib import Path
import copy,json,sys
import numpy as np
import pytest
from motiogen.evalkit.alignment import grand_challenge_prescreen as a
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python/scripts'))
import osim_grand_challenge_prescreen as run


def test_original_member_conservation_rejects_missing_and_duplicate():
    rows=json.loads((run.OLD/'decoded_v5/index.json').read_text())['rows']
    a.roster(rows)
    with pytest.raises(ValueError):a.roster(rows[:-1])
    bad=copy.deepcopy(rows);bad[-1]=bad[-2]
    with pytest.raises(ValueError):a.roster(bad)


def test_virtual_equipment_and_undocumented_are_never_surface():
    for comp in '123456':
        for name in ['lshouldercenter','rhjc','lkjc','rajc','oglobal','xglobal','auxiliary/synch_bar1','auxiliary/cable/distcable1','rpoletop']:
            assert a.category(comp,name)!='surface'
        assert a.category(comp,'neck')=='surface' and a.body('neck')=='Thorax'
        assert a.category(comp,'rshoulderanterior')=='undocumented_field_not_admitted'
    assert a.category('1','sacral')=='surface'
    assert all(a.category(c,'sacral')=='provider_virtual' for c in '3456')


def test_source_views_never_repair_or_mutate_zero_or_outlier(tmp_path):
    p=np.array([[[0.,0.,0.],[1.,2.,3.]],[[101.,1.,1.],[1.,2.,3.]],[[1.,1.,1.],[np.nan]*3]])
    path=tmp_path/'original.npz';np.savez(path,names=['rasis','lasis'],points=p,source_values=p*1000,times=[0,.01,.02],source_times=[0,.01,.02],valid=np.isfinite(p).all(-1))
    row=dict(decoded=dict(path=str(path)),marker_names=['rasis','lasis'],source=dict(path='original',sha256='raw'),competition='1',trial='t',preprocessing='raw',format='trc')
    raw,facts=a.load(row,['rasis','lasis','sacral'])
    np.testing.assert_array_equal(raw.points[:,:2],p)
    assert raw.reasons[0,0]&a.ZERO_UNQUALIFIED and raw.reasons[1,0]&a.SCENE_OUTLIER
    assert np.all(raw.reasons[:,2]==a.STRUCTURAL_MISSING)
    assert facts['surface_native_slots']==6 and facts['native_slots']==6
    assert np.isnan(raw.original_only()[0,0]).all()
    with np.load(path) as z:np.testing.assert_array_equal(z['points'],p)


def test_no_residual_based_source_disposition():
    f=dict(scene_surface_observations=0,source_qualified_surface=100,IK_RMS_m=1e6,Procrustes_RMS_m=1e6)
    assert a.disposition('decoded',f)[0]=='retained'
    f['IK_RMS_m']=0;f['Procrustes_RMS_m']=0
    assert a.disposition('decoded',f)[0]=='retained'
    f['scene_surface_observations']=1
    assert a.disposition('decoded',f)[0]=='excluded'
    assert a.disposition('source_decode_failed')[0]=='unparsed'


def test_proper_rotation_never_mirrors_and_rigid_motion_zero():
    x=np.array([[0,0,0],[.1,0,0],[0,.2,0],[0,0,.3]])
    R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    p=np.stack([x@R+[1,2,3],x+[2,1,0],x@R+[-1,0,1]])
    e,Q,c=a.fit(x,p);assert e.max()<1e-14 and np.allclose(np.linalg.det(Q),1)
    reflected=x.copy();reflected[:,0]*=-1
    e,Q,c=a.fit(x,reflected[None]);assert e.max()>.01 and np.linalg.det(Q[0])>0
    oracle=a.template_fit(p);assert oracle['residual'].max()<1e-14


def test_pair_relaxation_is_below_fitted_oracle_error():
    rng=np.random.default_rng(15);x=rng.normal(size=(20,4,3))*.1
    fit=a.template_fit(x)
    assert fit['relaxed_pair_RMS_lower_bound_m']<=np.sqrt(np.mean(fit['residual']**2))+1e-12


def test_even_double_swap_detected_as_candidate_not_disposition():
    from itertools import combinations
    x=np.array([[0,0,0],[.11,0,0],[.02,.23,0],[.03,.01,.37]])
    names=list('abcd');ref={names[i]+'/'+names[j]:float(np.linalg.norm(x[i]-x[j])) for i,j in combinations(range(4),2)}
    y=x[[1,0,3,2]];med={names[i]+'/'+names[j]:float(np.linalg.norm(y[i]-y[j])) for i,j in combinations(range(4),2)}
    probe=a.permutation_probe(med,ref,names)
    assert probe['candidate'] and probe['parity']=='even' and probe['best_RMS_m']==0 and not probe['unique_label_swap_proven']
    assert not a.permutation_probe(ref,ref,names)['candidate']


def test_no_historical_import_and_no_ik_call(monkeypatch):
    # Audit merged implementation paths; keep all frozen input references intact.
    monkeypatch.setattr(run.u, "ROOT", ROOT)
    monkeypatch.setattr(run.u, "CFG", ROOT/"config/evalkit_osim_alignment_v1")
    deps=run.u.dependencies(run.__file__)
    assert not any(x.endswith('/grand_challenge.py') for x in deps['loaded_modules'])
    text=Path(run.__file__).read_text()+Path(a.__file__).read_text()
    assert 'fixed_tree_solver' not in text and 'cert.issue' not in text


def test_force_stream_is_not_ground_reaction_or_resource_fork():
    import osim_grand_challenge_pairing_audit as pairing
    assert pairing.stream_kind('Motion/eTibia Data/x_knee_forces.csv')=='measured_implant_load'
    assert pairing.stream_kind('Motion/EMG Data/x_emg.csv')=='EMG'
    assert pairing.stream_kind('Video Motion Data/x_grf.csv') is None
    assert pairing.stream_kind('__MACOSX/eTibia Data/._x_knee_forces.csv') is None


def test_clock_pairing_preserves_offset_and_never_claims_latency_truth():
    import osim_grand_challenge_pairing_audit as pairing
    data=b'Time(sec),Fx,Fy\n1.00,1,2,\n1.01,3,4,\n1.02,5,6,\n'
    meta,t=pairing.clock_metadata(data,strict=True)
    assert meta['time_start_s']==1 and meta['channels']==2
    equal=pairing.clock_compare(t,t)
    assert equal['equal_grid'] and not equal['absolute_time_synchronization_independently_verified']
    shifted=pairing.clock_compare(t,t+.01)
    assert not shifted['equal_grid'] and shifted['optical_frames_in_time_range']<len(t)


def test_trial_index_alias_preserves_capture_index():
    import osim_grand_challenge_pairing_audit as pairing
    assert pairing.index_spelling('dm_ngait_10')==pairing.index_spelling('dm_ngait10')
    assert pairing.index_spelling('dm_ngait_10')!=pairing.index_spelling('dm_ngait_1')
    assert pairing.index_spelling('dm_2legsquat')!=pairing.index_spelling('dm_2legsquat_2')


def test_even_three_cycle_is_not_a_four_point_double_swap():
    import osim_grand_challenge_delivery as delivery
    assert delivery.double_swap(list('abcd'),list('badc'))
    assert not delivery.double_swap(list('abc'),list('bca'))
    assert not delivery.double_swap(list('abcd'),list('bacd'))


def test_review_draft_preserves_every_member_and_never_excludes_by_residual():
    path=ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_optical_disposition_v1.json'
    d=json.loads(path.read_text());decisions=d['source_decisions']
    ids=[i for values in decisions.values() for i in values]
    assert len(ids)==len(set(ids))==1159 and set(ids)==set(range(1159))
    assert {k:len(v) for k,v in decisions.items()}=={'retained':1135,'excluded':3,'unparsed':21}
    assert not d['source_rules']['IK_or_Procrustes_residual_used_for_disposition']
    assert not d['formal_calibration_registered'] and not d['IK_called']
    assert not d['A_qualified'] and not d['k2_0_allowed'] and not d['force_eligible']
    assert all(x['reason']=='original_scene_coordinate_exceeds_100m_representation_only' for x in d['rejected_or_unparsed_members'] if x['decision']=='excluded')
    for c,spec in d['source_layout_and_binding'].items():
        for body,names in spec['minimal_observed_lower_body'].items():
            assert all(a.category(c,n)=='surface' for n in names)
        assert not spec['standard14_fully_observable'] and spec['head_markers']==[]
    assert path.stat().st_size<500_000


def test_architecture_only_appends_and_preserves_old_entries():
    import subprocess
    path='config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    old=json.loads(subprocess.check_output(['git','show',run.BASE+':'+path],cwd=ROOT,text=True))
    new=json.loads((ROOT/path).read_text())
    from test_alignment_core import assert_catalog_preserved
    assert_catalog_preserved(old, new)
    assert {'grand_challenge_prescreen_v1_entries','grand_challenge_lowerlimb_prep_v1_entries'} <= set(new) - set(old)
