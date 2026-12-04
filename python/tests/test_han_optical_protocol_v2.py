"""Production D promotion, selection independence, and geometry disclosure checks."""
from pathlib import Path
import ast,copy,importlib.util,json,sys
import numpy as np
import pytest
from motiogen.evalkit.alignment import han_optical_protocol_v2 as production

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python/scripts'))
import osim_han_optical_certificates_v2 as runner


def test_production_calibration_is_identical_to_reviewed_D():
    result=runner.numerical_provenance()
    assert result['calibration_functions_AST_identical'] and result['no_translation_release']
    assert not hasattr(production,'ProjectedThoraxIK')


def test_selection_skips_original_calibration_and_uses_name_not_residual():
    actor=dict(calibration_motions=['walk_1','squat_1'],records=[
        dict(motion='squat_3',source=dict(action='squat'),RMS=100),
        dict(motion='squat_1',source=dict(action='squat'),RMS=0),
        dict(motion='squat_4',source=dict(action='squat'),RMS=.1)])
    chosen,fallback=production.select_added_action(actor)
    assert chosen['motion']=='squat_3' and not fallback
    actor['records'].reverse();assert production.select_added_action(actor)[0]['motion']=='squat_3'


def test_selection_chair_fallback_and_no_duplicate_failure():
    a=dict(calibration_motions=['static','squat_1'],records=[dict(motion='squat_1',source=dict(action='squat')),dict(motion='chair_2',source=dict(action='chair'))])
    assert production.select_added_action(a)[0]['motion']=='chair_2' and production.select_added_action(a)[1]
    a['records'].pop()
    with pytest.raises(ValueError):production.select_added_action(a)


def test_approved_protocol_preserves_full_source_disposition_and_21_unique_calibrations():
    policy=json.loads(runner.PROTOCOL.read_text());old=runner.u.read(policy['original_disposition'])
    assert policy['original_records']==415 and policy['original_frames']==1625112 and policy['strict_noncalibration_records']==382
    for a,b in zip(policy['actors'],old['actors']):
        for k in b:
            if k not in ['records','calibration_motions']:assert a[k]==b[k]
        assert a['calibration_motions'][:2]==b['calibration_motions'] and len(set(a['calibration_motions']))==3
        assert set(a['calibration_motions'])<=set(a['retained_motions'])
    assert sum(len(a['calibration_motions']) for a in policy['actors'])==21
    assert len(policy['roles']['primary_markers'])==89 and len(policy['roles']['monitor_markers'])==6
    assert not set(policy['roles']['primary_markers'])&set(policy['roles']['monitor_markers'])


def test_geometry_audit_separates_rigid_shift_and_shape_change():
    cfg=dict(names=['Pelvis'],markers={f'p{i}':dict(body='Pelvis') for i in range(95)})
    # The role helper also checks Han limb counts; use the actual configuration.
    cfg=runner.u.read(runner.V1/'registration.json')['config'];names=production.primary_names(cfg,'B')
    rng=np.random.default_rng(21);sites={n:rng.normal(0,.1,3).tolist() for n in names};old=dict(local_sites_m=sites)
    shift=np.array([.02,-.01,.03]);new=dict(local_sites_m={n:(np.array(p)+shift).tolist() for n,p in sites.items()})
    audit=runner.geometry_changes(cfg,new,old,'known rigid translation')
    for r in audit:
        assert r['proper_rigid_aligned_shape_change_m']['max']<1e-12
        assert abs(r['centroid_shift_norm_m']-np.linalg.norm(shift))<1e-12
    name=next(n for n in names if cfg['markers'][n]['body']=='Pelvis');new['local_sites_m'][name][0]+=.01
    r=next(r for r in runner.geometry_changes(cfg,new,old,'deformed') if r['body']=='Pelvis')
    assert r['proper_rigid_aligned_shape_change_m']['rms']>0.001 and r['pair_distance_change_m']['max']>0.001


def test_architecture_only_adds_approved_production_entries():
    import subprocess
    p='config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    old=json.loads(subprocess.check_output(['git','show',runner.BASE+':'+p],cwd=ROOT))
    current=json.loads((ROOT/p).read_text())
    from test_alignment_core import assert_catalog_preserved
    assert_catalog_preserved(old, current)
    assert current['han_optical_v2_production_entries']['script']=='python/scripts/osim_han_optical_certificates_v2.py'


def test_source_descriptor_verifies_bytes_without_discarding_bound_metadata(tmp_path):
    import hashlib
    p=tmp_path/'source.c3d';p.write_bytes(b'original optical source')
    ref=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),action='squat')
    saved=copy.deepcopy(ref);runner.verify_source_asset(ref);assert ref==saved
    p.write_bytes(b'changed source')
    with pytest.raises(ValueError):runner.verify_source_asset(ref)
