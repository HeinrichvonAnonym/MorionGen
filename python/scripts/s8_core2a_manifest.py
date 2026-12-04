"""Pin final implementation and prove frozen source/model assets unchanged."""
import hashlib,os,subprocess,sys
import numpy as np
import scipy
import opensim,pytest
from motiogen.evalkit.alignment.s8_core2a_access import *
from s8_core2a_freeze import code_files


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');environment=read(OUT/'environment.json')
    opensim.Logger.removeFileSink()
    for ref in reg['inputs']:verify(ref)
    assert np.__version__==environment['numpy'] and scipy.__version__==environment['scipy']
    assert opensim.GetVersionAndDate()==read(X3/'environment.json')['opensim']
    assert sys.executable=='/home/heinrich/.local/share/opensim-api/bin/python'
    assert all(os.environ[k]=='1' for k in environment['threads'])
    old_files=sorted([*ROOT.glob('python/scripts/s8_core1_*.py'),*ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core1_*.py'),
        *ROOT.glob('config/evalkit_osim_alignment_v1/s8_core1_*.json'),ROOT/'python/tests/test_s8_core1.py',ROOT/'scripts/run_s8_core1.sh'])
    for p in old_files:
        before=subprocess.check_output(['git','show','bcff4e50:'+str(p.relative_to(ROOT))],cwd=ROOT)
        assert hashlib.sha256(before).hexdigest()==asset(p)['sha256']
    candidate=ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v1.json'
    for ref in read(candidate)['code']:verify(ref)
    files=code_files()+[candidate,ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_protocol_v1.json',
        ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json',ROOT/'python/tests/test_alignment_core.py']
    write(OUT/'final_manifest_v2.json',dict(schema='s8-core2a-final-manifest-v2',earlier_manifest=asset(OUT/'final_manifest.json'),code=[asset(p) for p in files],
        preserved_input_count=len(reg['inputs']),inputs=asset(OUT/'registration.json'),models=reg['models'],
        frozen_X3_code=[asset(p) for p in old_files],runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,
            opensim=opensim.GetVersionAndDate(),pytest=pytest.__version__,threads={k:os.environ[k] for k in environment['threads']}),
        candidate=asset(candidate),external_lock=True,**FLAGS))
    print('Preserved inputs',len(reg['inputs']),'X3 code/config files',len(old_files),flush=True)
