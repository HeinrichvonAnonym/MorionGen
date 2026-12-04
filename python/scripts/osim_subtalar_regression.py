"""Bounded regression suite under actor read seal and external-write guard."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')


def main():
    import pytest
    os.chdir(OUT);temporary=OUT/'pytest_system_tmp';temporary.mkdir(exist_ok=True);os.environ['TMPDIR']=str(temporary)
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'regression_denied.jsonl')
    def writes(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode=args[1];flags=args[2] or 0
        writing=(isinstance(mode,str) and any(v in mode for v in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('regression_external_output_only')
    sys.addaudithook(writes)
    names=['test_subtalar_experiment.py','test_subtalar_dynamics.py','test_subtalar_pipeline.py','test_task_development_domain.py',
        'test_projection_v2_gates.py','test_alignment_core.py','test_handoff_architecture.py','test_pilot_projection_forensics.py']
    result=pytest.main([str(ROOT/'python/tests'/n) for n in names]+['-q','--log-file='+str(OUT/'pytest_internal.log'),'-o','cache_dir='+str(OUT/'pytest_cache_final'),
        '--basetemp='+str(OUT/'pytest_final_tmp'),'--junitxml='+str(OUT/'pytest_results.xml')])
    write_new(OUT/'regression_result.json',dict(exit_code=result,tests=names,denied_heldout_opens=denied,
        outputs_external_only=True,full_repository_suite=False,reason='Broader source-roster suites would access actors outside this two-pilot authorization.'))
    sys.exit(result)


if __name__=='__main__':main()
