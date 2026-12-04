"""Track B signed boundary and frozen-kernel checks, synthetic inputs only."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment import kx2b_access as access
from motiogen.evalkit.alignment.core.kx2b_protocol import scoped
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit

@pytest.mark.parametrize('name,sha',list(access.SIGNED.items()))
def test_signed_originals(name,sha):
    assert hashlib.sha256((access.ROOT/'config/evalkit_osim_alignment_v1'/name).read_bytes()).hexdigest()==sha

def test_authorization_exact_bytes_and_track():
    p=access.ROOT/'config/evalkit_osim_alignment_v1/kx2b_user_authorization_v1.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==access.AUTH_SHA
    d=json.loads(p.read_text())
    assert d['authorized_track']=='B' and d['track_B_actors']==list(access.ACTORS)
    assert d['required_preflight_assets']==946 and not d['frozen_code_or_hyperparameter_edits_allowed']

@pytest.mark.parametrize('actor,mass,height',[('han/s003',53.07,1.59),('han/s005',90.70,1.95),('han/s007',63.96,1.75)])
def test_independent_Table2_lock(actor,mass,height):
    assert access.ANTHRO[actor]==(mass,height)

@pytest.mark.parametrize('actor',['han/s001','han/s009','grouvel/a','laas/a','benchmark/heldout','andy/541'])
def test_actor_before_path(actor):
    with pytest.raises(PermissionError):access.grant(actor,{'path':'/synthetic/never-probe','sha256':'0'*64})

@pytest.mark.parametrize('path',['/synthetic/Grouvel/raw.c3d','/synthetic/LAAS/raw.c3d','/synthetic/benchmark/heldout/row.json'])
def test_permanent_seals_cover_probe_open_enumeration(path):
    assert access.permanently_sealed(path)
    for op in (lambda:open(path,'rb'),lambda:Path(path).stat(),lambda:list(Path(path).iterdir())):
        with pytest.raises(PermissionError):op()

@pytest.mark.parametrize('path',['/example/Grouvel/s003/raw.c3d','/example/LAAS/s005/raw.c3d','/example/benchmark/heldout/han/s007/row.json'])
def test_Han_name_never_overrides_another_permanent_seal(path):
    assert access.permanently_sealed(path)
    with pytest.raises(PermissionError):Path(path).stat()

@pytest.mark.parametrize('syscall',['lstat','openat','getdents64'])
def test_auditor_source_ancestor_traversal_does_not_allow_root_read_or_enumeration(syscall):
    import kx2b_access_audit as auditor
    path=str(access.DISK/'datasets/groundlink_v1/raw')
    reasons,fake=auditor.classify('production',syscall,path,False)
    assert not fake
    if syscall=='lstat':assert not reasons
    else:assert 'production raw payload probed' in reasons
    if syscall=='getdents64':assert 'shared actor root enumeration' in reasons

def test_frozen_Han_code_objects_and_globals_unchanged():
    from motiogen.evalkit.alignment.core.han_actor_projection import freeze_readout
    original=freeze_readout.__globals__['ACTORS']
    f=scoped(freeze_readout,{'ACTORS':access.ACTORS})
    assert f.__code__ is freeze_readout.__code__ and freeze_readout.__globals__['ACTORS'] is original
    with pytest.raises(PermissionError):scoped(freeze_readout,{'solver':{}})

@pytest.mark.parametrize('family,weight',[('physics',0.),('legacy',0.),('minimum_joint_moment_temporal',.0001)])
@pytest.mark.parametrize('single',[True,False])
def test_signed_kernels_have_zero_constraints(family,weight,single):
    from test_s8_core2a_v2 import fixture
    z,m,h=fixture(25,single=single)
    w=predict_arrays(z,m,h,[(family,weight)])[0][key(family,weight)]
    assert audit(w,z['polygons'],z['optical_contact'],z['evaluation_support'])['numerical_zero_at_1e_9']
    assert np.all(abs(w[:,:,1].sum(1)/(m*9.80665)-1)<.015)

def test_prediction_whitelist_ignores_gold_payload():
    from test_s8_core2a_v2 import fixture
    z,m,h=fixture(100);z.update(eligible=z['evaluation_support'],required_lp10=z['required'])
    class NoGold(dict):
        def __getitem__(self,k):
            if 'gold' in k:raise AssertionError('truth leaked')
            return super().__getitem__(k)
    result=inputs(NoGold(z))
    assert set(result)=={'time','COM','joint_points','foot_subtree','polygons','optical_contact','optical_valid','required','joint_moments','evaluation_support'}
    with pytest.raises(ValueError,match='nonwhitelisted'):
        predict_arrays(dict(result,gold_lp10=np.zeros((100,2,6))),m,h,[('legacy',0.)])

def test_frozen_Han_capability_changes_identity_only():
    from motiogen.evalkit.alignment import kx2b_capability as new
    from motiogen.evalkit.alignment.core import han_fixed_actor as old
    original=Path(old.__file__).read_text()
    expected=original.replace('from .','from .core.').replace('from .core.han_kxdev_access import ACTORS,require_actor','from .kx2b_access import ACTORS,require_actor').replace("'KX-dev'","'KX-test'")
    assert Path(new.__file__).read_text()==expected

@pytest.mark.parametrize('arm',['B','C'])
@pytest.mark.parametrize('setting',['maximum_iterations','orientation_lever_m','initial_damping'])
def test_B_C_numerical_settings_cannot_change(arm,setting):
    from motiogen.evalkit.alignment.core.k2_fixed_actor import validate_settings
    with pytest.raises(ValueError):validate_settings({setting:-1})

def test_source_missing_metadata_is_null_with_exact_provenance():
    from kx2b_force_receipts import finite_receipt
    original={'impulse':[1.,float('nan'),float('inf')],'frames':12}
    result=finite_receipt(original)
    assert result['frames']==12 and result['impulse']==[1.,None,None]
    assert result['nonfinite_metadata']==[{'path':['impulse',1],'kind':'nan'},{'path':['impulse',2],'kind':'positive_infinity'}]
    assert np.isnan(original['impulse'][1])
    json.dumps(result,allow_nan=False)

def test_missing_window_authority_is_pinned_to_frozen_selection():
    from kx2b_k2 import WINDOW_EXCEPTION_SHA
    p=access.ROOT/'config/evalkit_osim_alignment_v1/kx2b_window_exception_authorization_v1.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==WINDOW_EXCEPTION_SHA
    a=json.loads(p.read_text())
    assert a['original_signed_hashes']==access.SIGNED and a['planned_B_C_routes']==192
    assert a['authorized_B_C_routes']==160 and a['unattempted_B_C_routes']==32
    assert [(r['window_id'],r['actor_id'],r['family']) for r in a['missing_windows']]==[('h008','han/s007','low_dynamic'),('h009','han/s007','walk')]

@pytest.mark.parametrize('mode',['accepted','approval_missing','identity_mismatch','quality_failure'])
def test_missing_window_gate_preserves_denominator_and_quality(mode):
    from kx2b_k2 import validate_routes
    methods=['ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol']
    missing=[dict(window_id='h008',actor_id='han/s007',family='low_dynamic'),dict(window_id='h009',actor_id='han/s007',family='walk')]
    authority=dict(approved=True,missing_windows=missing,unattempted_exports=16)
    failed=[dict(w,route=w['window_id']+'_'+m,method=m,reason='no_frozen_validation_window',attempted=False) for w in missing for m in methods]
    rows=[dict(route=f'h{i:03d}_'+m,D_minus_R_A={'position_mm':{'rms':0.}}) for i in (*range(8),10,11) for m in methods]
    gate=dict(expected_routes=96,attempted_routes=80,unattempted_missing_window_routes=16,failures=failed)
    audits=[dict(status='passed') for r in rows]
    if mode=='approval_missing':authority=None
    if mode=='identity_mismatch':failed[0]['actor_id']='han/s003'
    if mode=='quality_failure':rows[0]['D_minus_R_A']['position_mm']['rms']=20.1
    if mode=='accepted':validate_routes(gate,rows,audits,authority)
    else:
        with pytest.raises((ValueError,PermissionError)):validate_routes(gate,rows,audits,authority)
