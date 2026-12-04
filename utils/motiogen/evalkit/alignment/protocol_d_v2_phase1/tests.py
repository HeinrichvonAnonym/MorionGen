"""Run regression checks inside the same write and syscall boundaries."""
import time
import os
import subprocess
import sys
import pytest
from . import ROOT,asset,write_new,read,verify_asset


def latest_final_test_receipt(run):
    candidates=list(run.glob('test_receipt_final*.json'))
    if not candidates:raise ValueError('missing_final_tests')
    path=max(candidates,key=lambda p:p.stat().st_mtime_ns)
    result=read(read(asset(path))['successful'])
    if result['exit_code'] or result['symlink_exit_code']:raise ValueError('tests_not_passed')
    for ref in result['code']:verify_asset(ref)
    return asset(path)


def run_tests(run):
    dest=run/('tests_'+str(time.time_ns()));dest.mkdir(exist_ok=False)
    # Pytest walks sibling directory entries even for explicit file arguments.
    # Copy only these two exact test files to the isolated output collector.
    tests=[]
    for name in ('test_protocol_d_v2.py','test_protocol_d_v2_phase1.py'):
        path=dest/name
        with path.open('xb') as h:h.write((ROOT/'python/tests'/name).read_bytes())
        tests.append(str(path))
    code=pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(dest/'tmp'),
        '--rootdir',str(dest),'--confcutdir',str(dest),'-k','not test_symlink_target_refused_without_target_metadata',
        '--junitxml',str(dest/'results.xml'),*tests])
    # The immutable symlink test creates a dangling synthetic link BEFORE it
    # launches its guarded access probe. An outer guard would reject fixture
    # creation itself, so execute this one fixture in a Landlock/strace child;
    # the actual target-open probe still installs the original Python guard.
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--rootdir',str(dest),'--confcutdir',str(dest),
        '--basetemp',str(dest/'symlink_tmp'),'--junitxml',str(dest/'symlink_results.xml'),
        tests[0]+'::test_symlink_target_refused_without_target_metadata']
    result=subprocess.run(cmd,cwd=dest,env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),capture_output=True,text=True)
    with (dest/'symlink.log').open('x') as h:h.write(result.stdout+result.stderr)
    print(result.stdout,flush=True)
    receipt=write_new(dest/'receipt.json',dict(exit_code=int(code),symlink_exit_code=result.returncode,results=asset(dest/'results.xml'),
        symlink_results=asset(dest/'symlink_results.xml'),symlink_probe_scope='synthetic dangling link; target access has its own Python guard; inherited kernel sandbox and syscall trace',
        code=[asset(ROOT/'python/tests'/name) for name in ('test_protocol_d_v2.py','test_protocol_d_v2_phase1.py')]))
    if code or result.returncode:raise RuntimeError('phase1_tests_failed')
    # A repeat validates a later orchestration revision without replacing the
    # original successful or failed evidence.
    pointer=run/('test_receipt.json' if not (run/'test_receipt.json').exists() else 'test_receipt_final.json')
    if pointer.exists():pointer=run/('test_receipt_final_'+str(time.time_ns())+'.json')
    write_new(pointer,dict(successful=receipt,prior_failed_attempts_preserved=True))
