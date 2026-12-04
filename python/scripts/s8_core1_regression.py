"""Approved regressions with fresh-process dependency checks and external IO."""
import os
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path('/home/heinrich/MorionGen-k2-handoff');sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_core1_han_force_audit_and_closure/joint_regression')
from motiogen.evalkit.alignment.s8_core1_access import install_guard
X3_DENIED=install_guard()
OUT.mkdir(exist_ok=True)
PRIOR=OUT.parent.parent/'20261128_pilot_temporal_and_subtalar_final';FIXTURE=OUT/'regression_fixture'


class OutputRootOnly:
    def pytest_collection_modifyitems(self,items):
        import pytest
        for item in items:
            if item.name.startswith('test_all_original_han_calibrations_have_finite_seeds_and_valid_feature_formula') and item.callspec.params.get('actor') in ('han/s003','han/s005','han/s007'):
                item.add_marker(pytest.mark.skip(reason='S7 sealed Han KX-test: user explicitly approved no rerun; not counted as passed'))
            if item.module.__name__=='test_subtalar_pipeline':item.module.OUT=FIXTURE
            if item.module.__name__=='test_s6_projection_v3':item.module.OUT=FIXTURE/'v3_readonly_fixture'


def main():
    import opensim
    opensim.Logger.removeFileSink()
    import pytest
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['catalog','dependency','repair','all'],default='all');opts,extra=parser.parse_known_args()
    os.chdir(OUT);FIXTURE.mkdir(exist_ok=True)
    if not (FIXTURE/'registration.json').exists():
        shutil.copyfile(PRIOR/'registration.json',FIXTURE/'registration.json')
        for actor in ('bvh__AirplaneRiveting__S01','andy__2274'):
            (FIXTURE/actor).mkdir()
            for variant in ('subtalar_locked','subtalar_unlocked_native_domain'):
                shutil.copyfile(PRIOR/actor/('selected_'+variant+'.json'),FIXTURE/actor/('selected_'+variant+'.json'))
    v3=OUT.parent.parent/'20261128_s6_16dev_actor_projection';fixture=FIXTURE/'v3_readonly_fixture';fixture.mkdir(exist_ok=True)
    for relative in ['registration.json']+[str(p.relative_to(v3)) for actor in read(asset(v3/'registration.json'))['actors'] for p in (v3/actor['actor_id'].replace('/','__')).glob('*.json')]+[actor['actor_id'].replace('/','__')+'/audit/result.json' for actor in read(asset(v3/'registration.json'))['actors']]:
        target=fixture/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(v3/relative,target)
    temporary=OUT/'pytest_system_tmp';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'regression_denied.jsonl')
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('s6_regression_external_output_only')
    sys.addaudithook(guard)
    import re
    sealed_denials=[]
    def sealed(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve();s=str(p);mode=args[1];flags=args[2] or 0
        if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):return
        if p.is_relative_to(OUT) or p.suffix in ('.py','.pyc') or p.is_relative_to(ROOT/'config'):return
        if re.search(r'(?:han[/_].*|/)(?:s003|s005|s007)(?:[/_.]|$)',s,re.I) or re.search(r'(?:andy[/_]|Participant_)(?:5124|909|2193|8524)(?:[^0-9]|$)',s) or ('5319' in s and 'S2T2' in s):
            sealed_denials.append(s);raise PermissionError('S7 sealed actor payload')
    sys.addaudithook(sealed)
    files=['test_subtalar_experiment.py','test_subtalar_dynamics.py','test_subtalar_pipeline.py','test_task_development_domain.py','test_projection_v2_gates.py',
        'test_alignment_core.py','test_handoff_architecture.py','test_pilot_projection_forensics.py','test_causal_projection.py','test_temporal_audit.py',
        'test_temporal_architecture.py','test_temporal_decision.py','test_s6_projection_v3.py','test_s6_outlier_forensics.py','test_continuity_projection_v3_1.py','test_s6_projection_v3_1.py','test_continuity_projection_v3_2.py','test_s6_projection_v3_2.py','test_continuity_projection_v3_3.py','test_s6_projection_v3_3.py']
    files += ['test_native_optical_tracking.py', 'test_opencap_native_optical.py', 'test_opencap_subject11_closure.py', 'test_han_anchor_pilot.py', 'test_han_optical_protocol_v2.py', 'test_han_pelvis_controls.py', 'test_han_s005_budget200_closure.py', 'test_grand_challenge_prescreen.py', 'test_grand_challenge_lowerlimb.py', 'test_grand_challenge_lowerlimb_cert.py']
    files += ['test_s7_architecture.py','test_s7_v2.py','test_s7_fixed_actor.py','test_s7_entry.py','test_s8_han.py','test_s8_part2.py']
    files += ['test_unified_dashboard_concurrency.py','test_s8_core1.py']
    dependency_files=['test_grand_challenge_prescreen.py','test_grand_challenge_lowerlimb.py','test_grand_challenge_lowerlimb_cert.py']
    if opts.scope=='all':files=[f for f in files if f not in dependency_files]
    if opts.scope=='dependency':files=['test_grand_challenge_prescreen.py','test_grand_challenge_lowerlimb.py','test_grand_challenge_lowerlimb_cert.py']
    if opts.scope=='catalog':files=['test_alignment_core.py'];extra=['-k','test_catalog_covers_every_module_config_once_and_marks_generations',*extra]
    if opts.scope=='repair':
        files=['test_projection_v2_gates.py','test_s6_projection_v3.py','test_s8_core1.py']
        extra=['-k','test_v1_stays_loadable_and_v2_has_independent_seven_hash_identity or test_v3_frozen_output_aliases_rejected or test_s8_core1',*extra]
    suffix='' if opts.scope=='all' else '_'+opts.scope
    code=pytest.main([str(ROOT/'python/tests'/f) for f in files]+['-q','--log-file='+str(OUT/('pytest_internal'+suffix+'.log')),'-o','cache_dir='+str(OUT/('pytest_cache'+suffix)),
        '--basetemp='+str(FIXTURE/('v3_readonly_fixture/pytest_tmp'+suffix)),'--junitxml='+str(OUT/('pytest_results'+suffix+'.xml')),*extra],plugins=[OutputRootOnly()])
    if opts.scope=='all':
        # These assertions intentionally inspect sys.modules. Historical
        # regression imports must not contaminate their fresh-process check.
        dep=subprocess.run([sys.executable,'-B',__file__,'--scope','dependency'])
        if dep.returncode:code=dep.returncode
    write_new(OUT/('regression'+suffix+'_result.json'),dict(exit_code=code,files=files,old_assertions_changed=False,old_fixture_output_root_redirected=True,heldout_denials=denied,
        outputs_external_only=True,sealed_Han_denials=sealed_denials,sealed_Han_tests_not_rerun=3,entire_unscoped_repository_suite=False,
        catalog_append_allowlist_extended=True,
        scope_note='Approved 832 unique prior tests plus X3. Read-only fixture output paths relocated; scientific assertions unchanged. Dependency scans run in a fresh process. Three sealed calibrations are skipped; no packages installed and no unfiltered repository suite.'))
    sys.exit(code)


if __name__=='__main__':main()
