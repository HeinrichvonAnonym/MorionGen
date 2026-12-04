"""Source-only preparation: provenance, denominator, observability and boundaries."""
from pathlib import Path
import copy,json,subprocess,sys
import numpy as np
import pytest
from motiogen.evalkit.alignment import grand_challenge_lowerlimb as ll
from motiogen.evalkit.alignment import grand_challenge_prescreen as a
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'python/scripts'))
import osim_grand_challenge_lowerlimb_register as run


def read(name):return json.loads((ROOT/'config/evalkit_osim_alignment_v1'/name).read_text())


def test_seven_bodies_only_measured_dynamic_core():
    assert ll.PARENTS==(-1,0,1,2,0,4,5) and len(ll.BODIES)==7
    for c in '123456':
        g=ll.core_groups(c);assert sum(map(len,g.values()))==(23 if c in '12' else 24)
        assert len(g['Pelvis'])==(3 if c in '12' else 4)
        for body,names in g.items():
            assert all(a.category(c,n)=='surface' for n in names)
            assert not any(any(x in n for x in ['patella','kneemedial','ankle','toemedial','toelateral','center','global','cable']) for n in names)
        assert ('sacral' in g['Pelvis'])==(c in '12')


def test_world_basis_is_proper_and_explicit():
    p=np.array([[1.,2.,3.]])
    np.testing.assert_array_equal(ll.to_y_up(p,'Z_up'),[[1.,3.,-2.]])
    np.testing.assert_array_equal(ll.to_y_up(p,'Y_up'),p)
    assert np.linalg.det(ll.Z_TO_Y)==1
    with pytest.raises(ValueError):ll.to_y_up(p,None)
    ns=['oglobal','xglobal','yglobal','zglobal'];x=np.vstack([np.zeros(3),np.eye(3)*.2])[None]
    assert ll.global_basis(x,ns)['source_basis']=='Z_up'
    assert ll.global_basis(ll.to_y_up(x,'Z_up'),ns)['source_basis']=='Y_up'
    x[:,1]*=-1;assert ll.global_basis(x,ns)['status']=='corrupt_or_mixed'


def test_short_export_row_is_not_padded_or_relabelled(tmp_path):
    path=tmp_path/'bad.trc'
    path.write_text('PathFileType\nNumMarkers\n2\nFrame#\tTime\tA\t\t\tB\t\t\n\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n1\t0\t1\t2\t3\t4\t5\t6\n2\t.01\t7\t8\t9\n')
    original=path.read_bytes();meta,rows=ll.trc_structure(path)
    assert meta['malformed_rows']==[1] and rows[1].shape==(1,3)
    assert meta['missing_triplets_by_row']==[0,1] and path.read_bytes()==original


def test_calibration_selection_ignores_residual_and_rejects_missing_core():
    rows=[]
    for t,f in [('dm_staticfor2','static'),('dm_staticfor1','static'),('dm_2legsquat1','2legsquat'),('dm_calfrise1','calfrise'),('dm_ngait_tm1','ngait_tm'),('dm_ngait_og2','ngait_og')]:
        rows.append(dict(trial=t,family=f,world_basis='Z_up',missing_core_channels=[],body_complete_frames={b:10 for b in ll.BODIES},IK_RMS_m=999))
    first,missing=run.choose_calibrations(rows);assert not missing
    assert first['static']=='dm_staticfor1' and first['normal_gait']=='dm_ngait_og2'
    other=copy.deepcopy(rows)
    for r in other:r['IK_RMS_m']=0;r['Procrustes_RMS_m']=100000
    assert run.choose_calibrations(other)==(first,missing)
    rows[1]['missing_core_channels']=['rasis'];assert run.choose_calibrations(rows)[0]['static']=='dm_staticfor2'


def test_conflicts_are_source_bands_not_fit_scores():
    x=dict(median_m=.1,robust_sigma_m=.001);y=dict(median_m=.3,robust_sigma_m=.001)
    assert ll.conflict(x,y) and not ll.conflict(x,x)
    y['robust_sigma_m']=.1;assert not ll.conflict(x,y)


def test_member_conservation_and_no_history_overwrite():
    d=read('grand_challenge_optical_disposition_v2.json');old=read('grand_challenge_optical_disposition_v1.json')
    assert d['original_denominator']==old['original_denominator']
    ids=[i for v in d['source_decisions'].values() for i in v]
    assert len(ids)==len(set(ids))==1159 and sorted(ids)==list(range(1159))
    for status in ('excluded','unparsed'):assert d['source_decisions'][status]==old['source_decisions'][status]
    assert not d['rules']['IK_or_Procrustes_residual_used_for_disposition']
    assert not d['IK_called'] and not d['certificate_issued'] and not d['A_qualified'] and not d['k2_0_allowed']
    assert d['original_capture_keys']==356 and d['source_retained_capture_keys']==355
    assert len(d['representation_switches'])==20


def test_registered_units_have_four_conflict_free_families_and_no_cross_layout():
    d=read('grand_challenge_lowerlimb_protocol_v1.json');seen=[]
    for unit in d['attachment_units']:
        seen.extend((unit['competition'],t) for t in unit['trials'])
        if unit['formal_calibration']:
            assert len(set(unit['formal_calibration']))==4
            assert not unit['missing_calibration_families'] and unit['calibration_conflict_pairs']==0
            assert set(unit['formal_calibration'])<=set(unit['production_trials'])<=set(unit['trials'])
        else:assert not unit['production_trials']
    assert len(seen)==len(set(seen))==355
    assert d['couplers']==0 and d['child_frame_offset']==[0,0,0]
    assert d['acceptance']==read('optical_public_binding_acceptance_v1.json')
    assert d['source_masks']['repair_points_used']==0
    assert not d['force_eligible'] and not d['anatomical_bone_truth']


def test_architecture_append_only_and_no_forbidden_imports_or_solver(monkeypatch):
    # Audit merged implementation paths; keep all frozen input references intact.
    monkeypatch.setattr(run.u, "ROOT", ROOT)
    monkeypatch.setattr(run.u, "CFG", ROOT/"config/evalkit_osim_alignment_v1")
    path='config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    old=json.loads(subprocess.check_output(['git','show',run.p.BASE+':'+path],cwd=ROOT,text=True));new=read('active_architecture_v1.json')
    from test_alignment_core import assert_catalog_preserved
    assert_catalog_preserved(old, new)
    assert {'grand_challenge_lowerlimb_prep_v1_entries'} <= set(new) - set(old)
    for module in (run,run.p,ll):
        text=Path(module.__file__).read_text()
        assert 'fixed_tree_solver' not in text and 'cert.issue' not in text
    deps=run.u.dependencies(run.__file__)
    assert not any(x.endswith('/grand_challenge.py') for x in deps['loaded_modules'])


def test_configs_small_and_preserved_contract_hash():
    for name in ['grand_challenge_optical_disposition_v2.json','grand_challenge_lowerlimb_protocol_v1.json']:
        assert (run.u.CFG/name).stat().st_size<500000
    ref=read('grand_challenge_lowerlimb_protocol_v1.json')['acceptance_contract']
    assert run.u.sha(ref['path'])==ref['sha256']
