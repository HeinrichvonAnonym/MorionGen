"""Final code/assets manifest and explicit geometry fingerprints."""
import hashlib
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import scipy
import pytest
from motiogen.evalkit.alignment.s8_core1_access import ROOT, OUT, ACTORS, FLAGS, read, write, asset, install_guard, verify, require_actor
from motiogen.evalkit.alignment.s8_core1_models import geometry_xml


if __name__=='__main__':
    install_guard(); models=[]; meshes={}
    layouts=set();count=0
    for actor in ACTORS:
        require_actor(actor)
        for ref in read(OUT/actor.replace('/','__')/'source_audit/index.json')['records']:
            r=read(ref)
            with np.load(r['arrays']['path'],allow_pickle=False) as z:
                layouts.add((len(z['analog_labels']),tuple(z['calibration_matrix'].shape),tuple(z['plate_rotation'].shape)))
            count+=1
    assert count==253 and layouts=={(38,(5,6,6),(5,3,3))}
    write(OUT/'format_acceptance.json',dict(source_records=count,analog_channels=38,type4_plates=5,
        calibration_shape=[5,6,6],all_layouts_identical=True))
    for ref in read(OUT/'model_registry.json')['actors']:
        m=read(ref);verify(m['parent']);verify(m['model'])
        before=ET.parse(m['parent']['path']);after=ET.parse(m['model']['path'])
        a=hashlib.sha256(geometry_xml(before)).hexdigest();b=hashlib.sha256(geometry_xml(after)).hexdigest()
        assert a==b
        models.append(dict(actor_id=m['actor_id'],parent=m['parent'],derived=m['model'],geometry_before_sha256=a,geometry_after_sha256=b,receipt=ref))
        geometry=ROOT.parent/'.local/share/opensimcreator/resources/OpenSimCreator/geometry'
        for name in ('calcn_l','calcn_r','toes_l','toes_r'):
            for mesh in after.findall('.//Body[@name="'+name+'"]//Mesh'):
                p=geometry/mesh.findtext('mesh_file');meshes[str(p)]=asset(p)
    files=sorted([*ROOT.glob('python/scripts/s8_core1_*.py'),*ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core1_*.py'),
        *ROOT.glob('config/evalkit_osim_alignment_v1/s8_core1_*.json'),ROOT/'python/tests/test_s8_core1.py',
        ROOT/'scripts/run_s8_core1.sh',ROOT/'scripts/s8_core1_node_guard.cjs',ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json'])
    environment=read(OUT/'environment.json')
    assert np.__version__==environment['numpy'] and scipy.__version__==environment['scipy']
    assert all(os.environ[k]=='1' for k in environment['threads'])
    write(OUT/'final_manifest.json',dict(schema='s8-core1-final-manifest-v1',models=models,COP_meshes=list(meshes.values()),code=[asset(p) for p in files],
        runtime=dict(python=sys.version,python_executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,pytest=pytest.__version__,initial_environment=asset(OUT/'environment.json')),
        protocol=read(OUT/'registration.json')['protocol'],
        preserved_source_and_K=asset(OUT/'preserved_inputs.json'),
        generalized_root_order=['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz'],
        root_wrench_reference='ground-expressed physical wrench at pelvis origin, via native virtual-power map',**FLAGS))
    print('Pinned final implementation and four exact geometry fingerprints',flush=True)
