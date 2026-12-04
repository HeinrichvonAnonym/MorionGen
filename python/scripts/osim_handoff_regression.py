#!/usr/bin/env python
"""Run unchanged legacy assertions with copied inputs and isolated output roots.

Invoke through scripts/run_k2_handoff.sh. No packages are installed and no
historical runner is imported. JSON evidence copies preserve their original
content, including absolute references to frozen arrays and models.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('/home/heinrich/MorionGen-k5-actor-prior')
OUT = ROOT/'develop_logs/test_runs/20261127_a_to_k_contract_and_baselines'
CORE = ['test_alignment_core.py', 'test_alignment_core_frozen.py',
        'test_alignment_bvh_scoped_gate.py', 'test_optical_scoped_acceptance.py',
        'test_alignment_certificates.py', 'test_alignment_fixed_skeleton_features.py',
        'test_alignment_dashboard_comparisons.py']
NEW = ['test_handoff_contract.py', 'test_baseline_scoped_binding.py',
       'test_handoff_dashboard.py', 'test_handoff_architecture.py']
INPUTS = ['20261127_andy_pig_engineering', '20261127_andy_pig_kinematic',
          '20261125_osim_admitted_actors', '20261127_andy_optical_certificates',
          '20261127_k5_core_consolidation', '20261127_andy_bvh_closure',
          '20261127_andy_pig_closure', '20261127_andy_source_diagnosis']


def prepare(folder):
    harness = folder/'workspace'
    copied = []
    for base in [ROOT/'python/tests', *[SOURCE/'develop_logs/test_runs'/n for n in INPUTS]]:
        origin = ROOT if base == ROOT/'python/tests' else SOURCE
        for p in base.rglob('*'):
            if not p.is_file() or p.suffix not in ('.py', '.cjs', '.json'):
                continue
            if any('tmp' in s or s in ('implementation', '__pycache__') for s in p.relative_to(base).parts):
                continue
            target = harness/p.relative_to(origin)
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
            copied.append({'source': str(p), 'copy': str(target), 'sha256': digest})
    for relative in ['config', 'utils', 'scripts', 'third_party', 'python/scripts', 'python/third_party']:
        (harness/relative).symlink_to(ROOT/relative, target_is_directory=True)
    for name in ['20261118_k4_native', '20261117_k4', '20261118_k4_next']:
        (harness/'develop_logs/test_runs'/name).mkdir(parents=True, exist_ok=True)
    (folder/'copied_inputs.json').write_text(json.dumps(copied, indent=2)+'\n')
    return harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--suite', choices=['core', 'new', 'full', 'paths'], required=True)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name:
        parser.error('run-name must be one directory name')
    folder = OUT/args.run_name; folder.mkdir(exist_ok=False)
    harness = prepare(folder)
    temp = folder/'tmp'; temp.mkdir()
    # Unix-domain socket tests need a name below sun_path's 108-byte limit.
    # Only this temporary alias is outside OUT; all bytes still land in OUT.
    temp_alias = Path('/tmp')/('mgk2-'+str(os.getpid()))
    temp_alias.symlink_to(temp, target_is_directory=True)
    # Keep canonical paths for path-identity assertions. Only the socket fixture
    # receives the short alias; no assertion, mock or product behavior changes.
    with (harness/'python/tests/conftest.py').open('x') as helper:
        helper.write('import tempfile\nimport pytest\n\n'
            '@pytest.fixture(autouse=True)\n'
            'def isolated_socket_tempdir(request, monkeypatch):\n'
            '    if request.node.path.name == "test_runtime_feedback.py":\n'
            '        monkeypatch.setattr(tempfile, "tempdir", '+repr(str(temp_alias))+')\n')
    env = dict(os.environ, TMPDIR=str(temp),
        K2_HANDOFF_VALIDATION=str(OUT/'validation_v4'),
        ALIGNMENT_CORE_RUN_DIR=str(harness/'develop_logs/test_runs/20261127_k5_core_consolidation/regression'),
        PYTHONPATH=os.pathsep.join([str(harness/'python/tests'), str(ROOT/'utils'), str(ROOT/'utils/motiogen')]))
    selected = (CORE if args.suite == 'core' else NEW if args.suite == 'new' else
                ['test_config_paths.py', 'test_runtime_feedback.py'] if args.suite == 'paths' else [])
    command = [sys.executable, '-B', '-m', 'pytest', '-q',
        *(['python/tests/'+n for n in selected] if selected else ['python/tests']),
        '--continue-on-collection-errors', '--basetemp='+str(folder/'pytest_tmp'),
        '--junitxml='+str(folder/'results.xml'), '-p', 'no:cacheprovider']
    try:
        with (folder/'pytest.log').open('x') as log:
            result = subprocess.run(command, cwd=harness, env=env, stdout=log, stderr=subprocess.STDOUT)
    finally:
        temp_alias.unlink()
    (folder/'result.json').write_text(json.dumps({'command': command, 'cwd': str(harness),
        'exit_code': result.returncode, 'suite': args.suite, 'dependency_overlay_used': False,
        'temporary_path_alias': {'path': str(temp_alias), 'physical_output': str(temp), 'removed': True},
        'assertions_modified': False, 'source_evidence_rewritten': False}, indent=2)+'\n')
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
