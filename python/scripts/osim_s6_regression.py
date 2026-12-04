"""Run unchanged scoped regressions plus S6 with all writes on the data disk."""
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')
PRIOR=OUT.parent/'20261128_pilot_temporal_and_subtalar_final';FIXTURE=OUT/'regression_fixture'


class OutputRootOnly:
    def pytest_collection_modifyitems(self,items):
        for item in items:
            if item.module.__name__=='test_subtalar_pipeline':item.module.OUT=FIXTURE


def main():
    import pytest
    os.chdir(OUT);FIXTURE.mkdir(exist_ok=True)
    if not (FIXTURE/'registration.json').exists():
        shutil.copyfile(PRIOR/'registration.json',FIXTURE/'registration.json')
        for actor in ('bvh__AirplaneRiveting__S01','andy__2274'):
            (FIXTURE/actor).mkdir()
            for variant in ('subtalar_locked','subtalar_unlocked_native_domain'):
                shutil.copyfile(PRIOR/actor/('selected_'+variant+'.json'),FIXTURE/actor/('selected_'+variant+'.json'))
    temporary=OUT/'pytest_system_tmp';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'regression_denied.jsonl')
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('s6_regression_external_output_only')
    sys.addaudithook(guard)
    files=['test_subtalar_experiment.py','test_subtalar_dynamics.py','test_subtalar_pipeline.py','test_task_development_domain.py','test_projection_v2_gates.py',
        'test_alignment_core.py','test_handoff_architecture.py','test_pilot_projection_forensics.py','test_causal_projection.py','test_temporal_audit.py',
        'test_temporal_architecture.py','test_temporal_decision.py','test_s6_projection_v3.py']
    code=pytest.main([str(ROOT/'python/tests'/f) for f in files]+['-q','--log-file='+str(OUT/'pytest_internal.log'),'-o','cache_dir='+str(OUT/'pytest_cache'),
        '--basetemp='+str(FIXTURE/'pytest_tmp'),'--junitxml='+str(OUT/'pytest_results.xml'),*sys.argv[1:]],plugins=[OutputRootOnly()])
    write_new(OUT/'regression_result.json',dict(exit_code=code,files=files,old_assertions_changed=False,old_fixture_output_root_redirected=True,heldout_denials=denied,
        outputs_external_only=True,entire_unscoped_repository_suite=False,scope_note='All 139 previously scoped tests plus S6 tests. Unscoped legacy roster suites stay excluded under heldout zero-read policy; no dependencies installed.'))
    sys.exit(code)


if __name__=='__main__':main()
