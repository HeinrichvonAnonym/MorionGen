"""Synthetic Track A boundary checks; never probe sealed payloads."""
import copy
import hashlib
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment import kx2a_access as access
from motiogen.evalkit.alignment.core.kx2a_protocol import midpoint_windows,scoped_function,validate_runtime_protocol
from motiogen.evalkit.alignment.core.k2_fixed_actor import RuntimeReadSeal,validate_settings


@pytest.mark.parametrize('name,sha',list(access.SIGNED.items()))
def test_signed_bytes(name,sha):
    assert hashlib.sha256((access.ROOT/'config/evalkit_osim_alignment_v1'/name).read_bytes()).hexdigest()==sha


def test_authorization_bytes():
    assert hashlib.sha256((access.ROOT/'config/evalkit_osim_alignment_v1/kx2a_user_authorization_v1.json').read_bytes()).hexdigest()==access.AUTH_SHA


def test_route_exception_authorization_bytes():
    from kx2a_k2 import EXCEPTION_SHA
    assert hashlib.sha256((access.ROOT/'config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json').read_bytes()).hexdigest()==EXCEPTION_SHA


def route_exception_fixture():
    auth=access.read(access.ROOT/'config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json')
    failure=dict(route='w016_primal',actor_id=auth['failed_actor_id'],method='primal',reason="ValueError('Insufficient strictly past PRIMAL context')")
    gate=dict(accepted=False,fit_started=False,expected_routes=144,attempted_routes=144,successful_exports=143,failures=[failure])
    methods=('ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol')
    rows=[dict(route=f'w{i:03d}_{m}',status='passed',D_minus_R_A=dict(position_mm=dict(rms=1.))) for i in range(18) for m in methods if (i,m)!=(16,'primal')]
    audits=[dict(route=r['route'],status='passed') for r in rows]
    return gate,auth,rows,audits


def test_route_exception_preserves_failed_whole_panel_and_exact_143():
    from motiogen.evalkit.alignment.core.kx2a_protocol import validate_route_exception
    g,a,r,n=route_exception_fixture();before=copy.deepcopy(g)
    assert validate_route_exception(g,a,r,n)
    assert g==before and not g['accepted'] and a['planned_B_C_routes']==288


@pytest.mark.parametrize('fault',['wrong_failure','additional_failure','quality_failure','missing_audit','duplicate_route','numerical_waiver','denominator_change'])
def test_route_exception_rejects_any_unapproved_relaxation(fault):
    from motiogen.evalkit.alignment.core.kx2a_protocol import validate_route_exception
    g,a,r,n=route_exception_fixture()
    if fault=='wrong_failure':g['failures'][0]['reason']='another failure'
    elif fault=='additional_failure':g['failures'].append(dict(g['failures'][0]))
    elif fault=='quality_failure':r[0]['D_minus_R_A']['position_mm']['rms']=20.001
    elif fault=='missing_audit':n.pop()
    elif fault=='duplicate_route':r[-1]=r[0]
    elif fault=='numerical_waiver':a['frozen_numerical_changes_allowed']=True
    else:a['planned_B_C_routes']=286
    with pytest.raises((PermissionError,ValueError)):validate_route_exception(g,a,r,n)


def test_frozen_BVH_decoder_imports_the_package_not_the_CLI():
    # Historical tests mutate sys.path/sys.modules in this interpreter. The
    # production decoder starts in a fresh guarded child with the launcher's
    # unchanged PYTHONPATH/PYTHONSAFEPATH, which is the boundary being tested.
    import subprocess
    import sys
    origin=subprocess.check_output([sys.executable,'-B','-c',
        'import motion_retarget.bvh; print(motion_retarget.bvh.__file__)'],text=True).strip()
    assert Path(origin)==access.ROOT/'utils/motion_retarget/bvh.py'


@pytest.mark.parametrize('actor',access.ACTORS)
def test_exact_nine_authorized(actor):
    assert access.require_actor(actor)==actor


@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007','andy/2274','grouvel/a','laas/a','benchmark/heldout'])
def test_actor_rejected_before_path(actor):
    with pytest.raises(PermissionError):access.grant(actor,{'path':'/synthetic/must-not-be-probed','sha256':'0'*64})


@pytest.mark.parametrize('path',['/synthetic/han/s003/raw.c3d','/synthetic/han/s005/raw.c3d','/synthetic/han/s007/raw.c3d','/synthetic/Grouvel/raw.c3d','/synthetic/LAAS/raw.c3d'])
def test_sealed_path_operations(path):
    assert access.permanently_sealed(path)
    for op in (lambda:open(path,'rb'),lambda:Path(path).stat(),lambda:list(Path(path).iterdir())):
        with pytest.raises(PermissionError):op()


def test_frozen_function_bytecode_identical():
    from motiogen.evalkit.alignment.core.development_projection_v3 import freeze_readout
    original=freeze_readout.__globals__['DEV_ACTORS']
    fn=scoped_function(freeze_readout,{'DEV_ACTORS':access.ACTORS})
    assert fn.__code__ is freeze_readout.__code__
    assert freeze_readout.__globals__['DEV_ACTORS'] is original
    with pytest.raises(PermissionError):scoped_function(freeze_readout,{'DEV_ACTORS':['han/s003']})
    with pytest.raises(PermissionError):scoped_function(freeze_readout,{'solver':{}})


def test_windows_only_source_clock_and_fixed_order():
    rows=[dict(motion_id=m,role='validation',source_support_s=t) for m,t in [('z',[5,17]),('a',[10,12]),('c',[7,14]),('b',[1,11])]]
    rows.append(dict(motion_id='0',role='calibration',source_support_s=[0,100]))
    result=midpoint_windows(rows)
    assert result['windows']==[dict(motion_id='b',bounds_s=[3.5,8.5]),dict(motion_id='c',bounds_s=[8.,13.])]
    assert result['short_motion_ledger'][0]['motion_id']=='a'
    assert not midpoint_windows(rows[:2])['coverage_complete']


def test_protocol_has_no_numerical_overrides():
    frozen=access.read(access.ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json')
    runtime=copy.deepcopy(frozen);runtime.update(actors=list(access.ACTORS),windows=18,routes=144,workers=2)
    assert validate_runtime_protocol(runtime,frozen)
    runtime['position_initialization']='legacy_mask_safe'
    with pytest.raises(ValueError):validate_runtime_protocol(runtime,frozen)


@pytest.mark.parametrize('arm',['B','C'])
@pytest.mark.parametrize('setting',[{'maximum_iterations':121},{'candidates':2},{'scale_model':True},{'range_extension':True}])
def test_both_arms_reject_tuning(arm,setting):
    with pytest.raises(ValueError):validate_settings(setting)


def test_reference_read_seal_synthetic(tmp_path):
    d=tmp_path/'D.npy';r=tmp_path/'R_K.npy';np.save(d,np.ones(2));np.save(r,np.ones(2))
    guard=RuntimeReadSeal([d])
    with guard:
        assert np.load(d).sum()==2
        with pytest.raises(PermissionError):np.load(r)
    assert guard.denials==[str(r)]


def test_capability_adaptation_changes_only_signed_identity():
    """Every original numerical/domain assertion remains in the new loader."""
    import inspect
    from motiogen.evalkit.alignment.core import k2_fixed_actor
    from motiogen.evalkit.alignment import kx2a_capability
    expected=inspect.getsource(k2_fixed_actor.load_capability)
    expected=expected.replace('require_development(actor_id)','require_actor(actor_id)')
    expected=expected.replace("cap['partition']!='development'","cap['partition']!='heldout_test'")
    expected=expected.replace("entries[0]['partition']!='development'","entries[0]['partition']!='heldout_test'")
    expected=expected.replace('protocol=read(protocol_ref); cap=read(ref)',
        "protocol=read(protocol_ref); cap=read(ref)\n    validate_runtime_protocol(protocol,read(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json'))\n    if cap['kx2a_authorization_sha256']!=AUTH_SHA:raise HandoffRejected('unsigned_track_A_capability')")
    assert inspect.getsource(kx2a_capability.load_capability)==expected


def test_worker_and_evaluation_share_original_code_objects():
    import s7_fit_worker,s7_evaluate
    from motiogen.evalkit.alignment.kx2a_capability import load_capability
    w=scoped_function(s7_fit_worker.execute,{'require_development':access.require_actor,'load_capability':load_capability})
    e=scoped_function(s7_evaluate.evaluate,{'DEV_ACTORS':access.ACTORS})
    assert w.__code__ is s7_fit_worker.execute.__code__
    assert e.__code__ is s7_evaluate.evaluate.__code__


@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007'])
def test_runtime_capability_rejects_before_resolving_ref(actor):
    from motiogen.evalkit.alignment.kx2a_capability import load_capability
    with pytest.raises(PermissionError,match='actor_before_path'):
        load_capability({'path':'/synthetic/never-read'},actor_id=actor,window_id='w000',method='ardy',protocol_ref={'path':'/synthetic/never-read'})


def test_trace_separates_reference_parent_from_D_only_worker(tmp_path):
    import kx2a_trace as parser
    from kx2a_access_audit import classify
    parser.classify_path=lambda fn,s,w:classify('production',fn,s,w)
    root=str(access.OUT);trace=tmp_path/'mixed.trace'
    trace.write_text('\n'.join([
        f'100 execve("/python", ["/python", "/repo/kx2a_export.py"], []) = 0',
        f'100 openat(AT_FDCWD, "{root}/actor/source/R_A.npz", O_RDONLY) = 3<{root}/actor/source/R_A.npz>',
        f'200 execve("/python", ["/python", "/repo/kx2a_k2.py", "worker", "--actor", "andy/541"], []) = 0',
        f'200 openat(AT_FDCWD, "{root}/exports/w000_ardy/D_canonical.npz", O_RDONLY) = 3<{root}/exports/w000_ardy/D_canonical.npz>',
        f'200 openat(AT_FDCWD, "{root}/fits/C/w000_ardy/trajectory.npz", O_RDWR|O_CREAT|O_TRUNC, 0666) = 4<{root}/fits/C/w000_ardy/trajectory.npz>',
        f'200 openat(AT_FDCWD, "{root}/fits/C/w000_ardy/trajectory.npz", O_RDONLY) = 4<{root}/fits/C/w000_ardy/trajectory.npz>',
        f'200 openat(AT_FDCWD, "{root}/actor/source/R_K.npz", O_RDONLY) = 4<{root}/actor/source/R_K.npz>',
    ])+'\n')
    r=parser.audit_trace(trace)
    assert r['D_only_worker_pids']==['200']
    assert r['violations']==[dict(syscall='openat',path=root+'/actor/source/R_K.npz',reason='fit process non-D array read')]
