#!/usr/bin/env python
"""Final preservation and change-scope audit; output is append-only per run name."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from osim_handoff_baselines import ROOT, SOURCE, OUT, environment, preservation
from motiogen.evalkit.alignment.core._io import asset, read, verify_asset, write_new


def git(*args, root=ROOT):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-name', required=True)
    p.add_argument('--regression', default='full_regression_v4'); args = p.parse_args()
    if any(Path(v).name != v for v in (args.run_name, args.regression)):
        p.error('names must be single directory components')
    os.chdir(OUT)
    assert git('branch', '--show-current') == 'codex/k2-0-handoff'
    assert git('merge-base', 'HEAD', '5dc2d3f') == '5dc2d3ffd4244d4d968911ac424bea76e621799a'
    before = read(asset(OUT/'protected_workspace.json'))
    for ref in before['documents']: verify_asset(ref)
    actual = environment(); assert actual == read(asset(OUT/'environment.json'))
    main_status = subprocess.check_output(['git','status','--porcelain'], cwd='/home/heinrich/MorionGen', text=True)
    assert main_status == before['main_status']
    assert git('rev-parse','HEAD',root='/home/heinrich/MorionGen') == before['main_head']
    frozen = preservation()
    versions = []
    for ref in read(frozen['reference'])['assets']:
        old = Path(ref['path'])
        if not old.is_relative_to(SOURCE): continue
        relative = old.relative_to(SOURCE); local = ROOT/relative
        if local.is_file() and asset(local)['sha256'] != ref['sha256']:
            versions.append({'relative': str(relative), 'frozen_original': ref, 'new_version': asset(local)})
    allowed = {'utils/motiogen/evalkit/alignment/dashboard_closure.py',
               'utils/motiogen/evalkit/alignment/dashboard.html',
               'config/evalkit_osim_alignment_v1/dashboard_closure_v1.json',
               'python/tests/test_alignment_dashboard_refresh.cjs'}
    assert {v['relative'] for v in versions} == allowed
    for pair in read(asset(OUT/'validation_v4/registration.json'))['implementation']:
        verify_asset(pair['source']); verify_asset(pair['snapshot'])
    changes = sorted(set(git('diff','--name-only','5dc2d3f').splitlines()) |
                     set(git('ls-files','--others','--exclude-standard').splitlines()))
    assert all('plans' not in Path(c).parts for c in changes)
    result = read(asset(OUT/args.regression/'result.json'))
    suites = ET.parse(OUT/args.regression/'results.xml').getroot()
    failures = []; counts = {}; cases = []
    for case in suites.iter('testcase'):
        issue = case.find('failure')
        if issue is None: issue = case.find('error')
        state = 'failed' if issue is not None else 'skipped' if case.find('skipped') is not None else 'passed'
        name = case.get('classname', '')+'.'+case.get('name', '')
        counts[state] = counts.get(state, 0)+1
        cases.append({'name': name, 'state': state})
        if issue is not None: failures.append({'name': name, 'message': issue.get('message'), 'detail': issue.text})
    regression = write_new(OUT/(args.run_name+'_regression.json'), {'run': result,
        'counts_including_collection_errors': counts, 'cases': cases, 'failures': failures,
        'path_harness_correction': asset(OUT/'path_regression_v1/result.json'),
        'full_suite_passed': result['exit_code'] == 0})
    audit = write_new(OUT/(args.run_name+'.json'), {'schema': 'a-to-k-handoff-final-audit-v1',
        'environment': actual, 'preservation': frozen, 'dashboard_version_differences': versions,
        'protected_documents': before['documents'], 'main_head_unchanged': True, 'main_status_unchanged': True,
        'reference_head': git('rev-parse','HEAD',root=SOURCE),
        'reference_status_observed_read_only': git('status','--porcelain',root=SOURCE),
        'new_tree_changes': changes, 'plans_changed': False,
        'final_implementation_matches_registration': True, 'regression': regression,
        'all_repository_tests_passed': result['exit_code'] == 0,
        'projection_performed': False, 'K_fitting_performed': False, 'dynamics_performed': False})
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
