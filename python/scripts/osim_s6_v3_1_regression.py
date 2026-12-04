"""Run unchanged scoped regressions plus S6 with all writes on the data disk."""
import os
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_1_continuity_refresh')
PRIOR=OUT.parent/'20261128_pilot_temporal_and_subtalar_final';FIXTURE=OUT/'regression_fixture'


class OutputRootOnly:
    def pytest_collection_modifyitems(self,items):
        for item in items:
            if item.module.__name__=='test_subtalar_pipeline':item.module.OUT=FIXTURE
            if item.module.__name__=='test_s6_projection_v3':item.module.OUT=FIXTURE/'v3_readonly_fixture'


def main():
    import pytest
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['old','old_recheck','new','all'],default='all');opts,extra=parser.parse_known_args()
    os.chdir(OUT);FIXTURE.mkdir(exist_ok=True)
    if not (FIXTURE/'registration.json').exists():
        shutil.copyfile(PRIOR/'registration.json',FIXTURE/'registration.json')
        for actor in ('bvh__AirplaneRiveting__S01','andy__2274'):
            (FIXTURE/actor).mkdir()
            for variant in ('subtalar_locked','subtalar_unlocked_native_domain'):
                shutil.copyfile(PRIOR/actor/('selected_'+variant+'.json'),FIXTURE/actor/('selected_'+variant+'.json'))
    v3=OUT.parent/'20261128_s6_16dev_actor_projection';fixture=FIXTURE/'v3_readonly_fixture';fixture.mkdir(exist_ok=True)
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
    files=['test_subtalar_experiment.py','test_subtalar_dynamics.py','test_subtalar_pipeline.py','test_task_development_domain.py','test_projection_v2_gates.py',
        'test_alignment_core.py','test_handoff_architecture.py','test_pilot_projection_forensics.py','test_causal_projection.py','test_temporal_audit.py',
        'test_temporal_architecture.py','test_temporal_decision.py','test_s6_projection_v3.py','test_s6_outlier_forensics.py','test_continuity_projection_v3_1.py','test_s6_projection_v3_1.py']
    if opts.scope=='old':files=files[:-2]
    if opts.scope=='new':files=files[-2:]
    if opts.scope=='old_recheck':files=['test_alignment_core.py'];extra=['-k','test_catalog_covers_every_module_config_once_and_marks_generations',*extra]
    suffix='' if opts.scope=='all' else '_'+opts.scope
    code=pytest.main([str(ROOT/'python/tests'/f) for f in files]+['-q','--log-file='+str(OUT/('pytest_internal'+suffix+'.log')),'-o','cache_dir='+str(OUT/('pytest_cache'+suffix)),
        '--basetemp='+str(FIXTURE/('v3_readonly_fixture/pytest_tmp'+suffix)),'--junitxml='+str(OUT/('pytest_results'+suffix+'.xml')),*extra],plugins=[OutputRootOnly()])
    write_new(OUT/('regression'+suffix+'_result.json'),dict(exit_code=code,files=files,old_assertions_changed=False,old_fixture_output_root_redirected=True,heldout_denials=denied,
        outputs_external_only=True,entire_unscoped_repository_suite=False,scope_note='All previously scoped tests plus forensics and v3.1 tests; old S6 read-only fixture paths relocated without assertion changes. Unscoped legacy roster suites stay excluded under heldout zero-read policy; no dependencies installed.'))
    if opts.scope=='new' and code==0:
        import xml.etree.ElementTree as ET
        old=read(asset(OUT/'regression_old_result.json'))
        def results(scope):
            return {(r.get('classname'),r.get('name')):r.find('failure') is None and r.find('error') is None and r.find('skipped') is None for r in ET.parse(OUT/('pytest_results_'+scope+'.xml')).iter('testcase')}
        tests=results('old');recheck=None
        if old['exit_code']:
            recheck=asset(OUT/'regression_old_recheck_result.json');assert read(recheck)['exit_code']==0
            failed={key for key,ok in tests.items() if not ok};assert failed=={('test_alignment_core','test_catalog_covers_every_module_config_once_and_marks_generations')}
            rerun=results('old_recheck');assert failed<=rerun.keys() and all(rerun.values());tests.update(rerun)
        tests.update(results('new'));assert all(tests.values())
        write_new(OUT/'regression_result.json',dict(exit_code=0,old_scope=asset(OUT/'regression_old_result.json'),new_scope=asset(OUT/'regression_new_result.json'),files=old['files']+files,
            resolved_catalog_recheck=recheck,unique_passed_tests=len(tests),old_assertions_changed=False,outputs_external_only=True,heldout_denials=old['heldout_denials']+denied,entire_unscoped_repository_suite=False))
    sys.exit(code)


if __name__=='__main__':main()
