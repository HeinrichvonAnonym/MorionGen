"""Synthetic permission/adapter checks; no sealed dataset payloads."""
import pytest
from motiogen.evalkit.alignment.protocol_d_v2_phase2 import ACTORS
from motiogen.evalkit.alignment.protocol_d_v2_phase2.access import forbidden,require_actor,clone


@pytest.mark.parametrize('actor',ACTORS)
def test_new_scope_does_not_open_original_Dev_entry(actor):
    from motiogen.evalkit.alignment.protocol_d_v2.access import require_actor as original
    assert require_actor(actor)==actor.replace('/','__')
    with pytest.raises(PermissionError):original(actor,phase='dev')


@pytest.mark.parametrize('path',[
    '/synthetic/Grouvel/han/s003/source.npz',
    '/synthetic/LAAS/Participant_541/source.npz',
    '/synthetic/Benchmark/heldout/task_rows.json',
    '/synthetic/20261202_m2_m3_upper_validation/han/s003/file.json',
    '/home/heinrich/MorionGen/anything',
    '/home/heinrich/MorionGen-k2-handoff/anything',
    '/synthetic/Participant_5124/data.npz',
])
def test_actor_authorization_cannot_override_permanent_seal(path):
    assert forbidden(path)


def test_calibration_role_and_bytecode_remain_fixed():
    from motiogen.evalkit.alignment.protocol_d_v2.access import validate_calibration
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import calibrate
    scoped=clone(validate_calibration,require_actor=require_actor)
    assert scoped.__code__ is validate_calibration.__code__
    rows=[dict(actor_id='han/s003',motion_id=str(i),role='calibration') for i in range(3)]
    scoped('han/s003',rows,['0','1','2'])
    rows[-1]['role']='validation'
    with pytest.raises(PermissionError):scoped('han/s003',rows,['0','1','2'])
    adapted=clone(calibrate,validate_calibration=scoped)
    assert adapted.__code__ is calibrate.__code__
    assert adapted.__globals__['anatomical_rulers'] is calibrate.__globals__['anatomical_rulers']
    with pytest.raises(PermissionError):clone(calibrate,anatomical_rulers=lambda *a:None)


def test_validation_seal_precedes_any_record_read():
    from motiogen.evalkit.alignment.core.pilot_access import PilotAccess
    access=PilotAccess.__new__(PilotAccess);access.rows={'validation':dict(role='validation')};access._phase='calibration';access._freeze_ref=None
    with pytest.raises(PermissionError,match='validation_before_target_freeze'):access.check('validation')


def test_frozen_numerical_loop_ast_parity():
    import ast
    from pathlib import Path
    from motiogen.evalkit.alignment.protocol_d_v2_phase2 import ROOT
    base=ROOT/'utils/motiogen/evalkit/alignment'
    def function(path,name):
        return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    old=function(base/'protocol_d_v2_phase1/experiments.py','propagation_actor')
    new=function(base/'protocol_d_v2_phase2/propagation.py','propagation_actor')
    assert ast.dump(ast.Module(body=old.body[1:],type_ignores=[]))==ast.dump(ast.Module(body=new.body[1:],type_ignores=[]))
    old=function(base/'protocol_d_v2_phase1/experiments.py','xtip_actor')
    new=function(base/'protocol_d_v2_phase2/xtip.py','xtip_actor')
    loop=lambda f:next(n for n in f.body if isinstance(n,ast.For))
    assert ast.dump(loop(old))==ast.dump(loop(new))


def test_matched_predict_metadata_binding_preserves_code():
    from x_tipping_v2_run import matched_predict
    f=clone(matched_predict,ANTHRO={'han/s003':(53.07,1.59)})
    assert f.__code__ is matched_predict.__code__
    assert f.__globals__['CONFIGS'] is matched_predict.__globals__['CONFIGS']
    assert 'han/s003' not in matched_predict.__globals__['ANTHRO']
    with pytest.raises(PermissionError):clone(matched_predict,CONFIGS=[])


def test_syscall_paths_do_not_treat_exec_argv_as_access():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.report import traced_paths
    line='123 execve("/bin/python", ["python", "-c", "/synthetic/Grouvel/task"], 0x123) = 0'
    assert traced_paths(line,'/run')==['/bin/python']
    assert '/synthetic/Grouvel/file' in traced_paths('123 openat(AT_FDCWD, "/synthetic/Grouvel/file", O_RDONLY) = -1 EACCES','/run')
    assert '/run/a/file' in traced_paths('123 openat(5</run/a>, "file", O_RDONLY) = 6</run/a/file>','/run')
    assert traced_paths('123 readlink("/proc/self/exe", "/bin/python", 4096) = 11','/run')==['/proc/self/exe']


def test_config_relocation_checks_expected_hash_before_read():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.relocation import local_reference,PREFIX
    old=PREFIX+'s6_projection_v3_2.json';local={'path':'/synthetic/isolated/config.json','sha256':'fixed'}
    assert local_reference({'path':old,'sha256':'fixed'},{old:local}) is local
    with pytest.raises(ValueError,match='hash_mismatch'):local_reference({'path':old,'sha256':'changed'},{old:local})
    other={'path':'/synthetic/Grouvel/file','sha256':'fixed'}
    assert local_reference(other,{old:local}) is other
    assert forbidden(local_reference(other,{old:local})['path'])


def test_original_solver_validators_accept_relocated_identical_configs():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2 import ROOT,asset
    from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import validate_protocol
    from motiogen.evalkit.alignment.core.k2_fixed_actor import CONTINUITY_SHA
    ref=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    assert ref['sha256']==CONTINUITY_SHA
    assert validate_protocol(ref)['version']=='v3.3'


def test_directory_entries_are_not_individual_file_accesses():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.report import traced_paths
    line='123 getdents64(3</synthetic/code>, [{d_name="m2_unused.py"}, {d_name="Grouvel_unused.txt"}], 32768) = 128'
    assert traced_paths(line,'/run')==['/synthetic/code']


def test_audit_accounts_for_metadata_mutations_as_writes():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.report import traced_paths,write_paths
    line='123 mkdir("/synthetic/outside", 0777) = -1 EACCES'
    assert write_paths(line,traced_paths(line,'/run'))==['/synthetic/outside']



def test_regression_scores_cannot_refit_frozen_Dev_threshold():
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.xtip_statistics import auc_only,apply_frozen_threshold
    frozen={'threshold':3.0}
    low=auc_only([dict(actor='han/s003',window='x',clean=1.,defect=4.)])
    high=auc_only([dict(actor='han/s003',window='x',clean=100.,defect=400.)])
    a,b=[apply_frozen_threshold(r,frozen) for r in (low,high)]
    assert a['threshold']==b['threshold']==3.0
    assert a['fp']==0.0 and b['fp']==1.0
    assert not a['regression_threshold_fit'] and not b['regression_threshold_fit']
    assert apply_frozen_threshold(high,None)['threshold'] is None


def test_source_audit_code_is_unchanged_by_authorized_hash_binding():
    from s8_core1_audit import audit_record as original
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.forces import audit_record
    assert audit_record.__code__ is original.__code__
    assert audit_record.__globals__['decode'] is original.__globals__['decode']
    assert audit_record.__globals__['association'] is original.__globals__['association']


def test_checkpoint_verifies_nested_completed_output_hashes(tmp_path):
    from motiogen.evalkit.alignment.protocol_d_v2_phase2 import asset,write_new
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.checkpoint import verified_outputs
    payload=tmp_path/'arrays.npz';payload.write_bytes(b'synthetic completed payload')
    receipt=write_new(tmp_path/'record.json',dict(arrays=asset(payload)))
    assert len(verified_outputs(tmp_path,[receipt]))==2
    payload.write_bytes(b'changed')
    with pytest.raises(ValueError,match='identity changed'):verified_outputs(tmp_path,[receipt])
