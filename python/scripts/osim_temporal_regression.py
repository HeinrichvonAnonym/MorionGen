"""All previously scoped c9 regressions plus causal/paired-audit regressions.

The one existing fixture that writes source audit events gets the new output
registration root. Its frozen inputs and assertions are unchanged. Old outputs
remain write-protected by a process-wide external-write guard.
"""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_temporal_and_subtalar_final')


class OutputRootOnly:
    def pytest_collection_modifyitems(self,items):
        for item in items:
            if item.module.__name__=='test_subtalar_pipeline':item.module.OUT=OUT


def main():
    import pytest
    os.chdir(OUT);temporary=OUT/'pytest_system_tmp';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'regression_denied.jsonl')
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('temporal_regression_external_output_only')
    sys.addaudithook(guard)
    files=['test_subtalar_experiment.py','test_subtalar_dynamics.py','test_subtalar_pipeline.py','test_task_development_domain.py',
        'test_projection_v2_gates.py','test_alignment_core.py','test_handoff_architecture.py','test_pilot_projection_forensics.py',
        'test_causal_projection.py','test_temporal_audit.py','test_temporal_architecture.py','test_temporal_decision.py']
    code=pytest.main([str(ROOT/'python/tests'/f) for f in files]+['-q','--log-file='+str(OUT/'pytest_internal.log'),
        '-o','cache_dir='+str(OUT/'pytest_final_cache'),'--basetemp='+str(OUT/'pytest_final_tmp'),'--junitxml='+str(OUT/'pytest_results.xml')],plugins=[OutputRootOnly()])
    write_new(OUT/'regression_result.json',dict(exit_code=code,files=files,old_assertions_changed=False,old_fixture_output_root_redirected=True,
        heldout_denials=denied,outputs_external_only=True,entire_unscoped_repository_suite=False,
        scope_note='All c9 scoped regression tests plus new tests; legacy actor-roster suites remain excluded under the two-actor/held-out seal. Environment unchanged.'))
    sys.exit(code)


if __name__=='__main__':main()
