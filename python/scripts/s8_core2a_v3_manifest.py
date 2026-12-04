"""Final code pin and SHA preservation of v1 evidence and cached inputs."""
import sys
import numpy as np
import scipy
import opensim,pytest
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from s8_core2a_v3_freeze import code_files


if __name__=='__main__':
    install_guard();opensim.Logger.removeFileSink();reg=read(OUT/'registration.json');env=read(OUT/'environment.json')
    for ref in reg['inputs']:verify(ref)
    for ref in reg['frozen_prior_files']:verify(ref)
    assert np.__version__==env['numpy'] and scipy.__version__==env['scipy'] and opensim.GetVersionAndDate()==env['opensim']
    assert sys.executable==env['executable'] and all(os.environ[k]=='1' for k in env['threads'])
    candidate=ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v3.json'
    has_winner=read(OUT/'cross_validation.json')['recommended_family'] is not None
    if has_winner:
        for ref in read(candidate)['code']:verify(ref)
    files=[ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_v3_diagnostic_addendum.json']+code_files()+([candidate] if has_winner else [])+[ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_v3_protocol.json',ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json']
    mesh=[]
    for actor in ACTORS if has_winner else ():
        for ref in read(OUT/actor.replace('/','__')/'sensitivity/mesh_inputs.json')['files']:verify(ref);mesh.append(ref)
    write(OUT/'final_manifest.json',dict(schema='s8-core2a-v3-final-manifest',code=[asset(p) for p in files],
        inputs=asset(OUT/'registration.json'),preserved_input_count=len(reg['inputs']),preserved_prior_files=len(reg['frozen_prior_files']),
        mesh_inputs=mesh,candidate=asset(candidate) if has_winner else None,runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,
        opensim=opensim.GetVersionAndDate(),pytest=pytest.__version__,threads={k:os.environ[k] for k in env['threads']}),external_lock=True,**FLAGS))
    print('Preserved cached inputs',len(reg['inputs']),'v1/v2 files',len(reg['frozen_prior_files']),flush=True)
