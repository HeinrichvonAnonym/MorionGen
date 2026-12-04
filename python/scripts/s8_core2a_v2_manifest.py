"""Final code pin and SHA preservation of v1 evidence and cached inputs."""
import sys
import numpy as np
import scipy
import opensim,pytest
from motiogen.evalkit.alignment.s8_core2a_v2_access import *
from s8_core2a_v2_freeze import code_files


if __name__=='__main__':
    install_guard();opensim.Logger.removeFileSink();reg=read(OUT/'registration.json');env=read(OUT/'environment.json')
    for ref in reg['inputs']:verify(ref)
    for ref in reg['frozen_v1_files']:verify(ref)
    assert np.__version__==env['numpy'] and scipy.__version__==env['scipy'] and opensim.GetVersionAndDate()==env['opensim']
    assert sys.executable==env['executable'] and all(os.environ[k]=='1' for k in env['threads'])
    candidate=ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v2.json'
    for ref in read(candidate)['code']:verify(ref)
    files=code_files()+[candidate,ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_v2_protocol.json',ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json']
    mesh=[]
    for actor in ACTORS:
        for ref in read(OUT/actor.replace('/','__')/'sensitivity/mesh_inputs.json')['files']:verify(ref);mesh.append(ref)
    write(OUT/'final_manifest.json',dict(schema='s8-core2a-v2-final-manifest',code=[asset(p) for p in files],
        inputs=asset(OUT/'registration.json'),preserved_input_count=len(reg['inputs']),preserved_v1_files=len(reg['frozen_v1_files']),
        mesh_inputs=mesh,candidate=asset(candidate),runtime=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,
        opensim=opensim.GetVersionAndDate(),pytest=pytest.__version__,threads={k:os.environ[k] for k in env['threads']}),external_lock=True,**FLAGS))
    print('Preserved cached inputs',len(reg['inputs']),'v1 files',len(reg['frozen_v1_files']),flush=True)
