"""Reuse unchanged v2 assertions with experiment inputs and external test logs."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest
from test_subtalar_experiment import OUT,ACTORS
from test_actor_projection_v2 import (
    test_same_candidate_checkpoint_equals_original_24_step_solver,
    test_calibrated_frame_jacobian_matches_finite_difference,
    test_geometric_channels_do_not_require_sparse_axial_rotation,
    test_validation_cannot_be_loaded_before_v2_freeze,
    test_calibration_recovers_known_local_convention_from_two_motions,
    test_frame_calibration_rejects_any_validation_role,
    test_all_seven_hashes_and_actor_version_invalidate_cache)
from motiogen.evalkit.alignment.core._io import asset,read
from motiogen.evalkit.alignment.core.subtalar_experiment import VARIANTS,load_experiment
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2


@pytest.fixture(scope='module',params=[(a,v) for a in ACTORS for v in VARIANTS])
def pilot(request,tmp_path_factory):
    actor,variant=request.param;reg=read(asset(OUT/'registration.json'));local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant]
    source=FrozenPilotSourceV2(asset(OUT/'registration.json'),actor,tmp_path_factory.mktemp('source')/'access.jsonl')
    motion=next(r['motion_id'] for r in source.actor['motions'] if r['role']=='calibration');r,_=source.load(motion);n=len(r['time']);indices=np.linspace(0,n-1,3,dtype=int)
    small={k:v[indices] if isinstance(v,np.ndarray) and len(v)==n else v for k,v in r.items()}
    freeze=read(asset(OUT/actor.replace('/','__')/('selected_'+variant+'.json')));p=load_experiment(freeze,local,read(reg['model_contract']))
    return source,small,p,freeze,local


def test_new_dependencies_and_old_classifications_unchanged(tmp_path):
    from test_handoff_architecture import dependencies,ROOT
    catalog=json.loads((ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json').read_text())
    old=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','32f5e7cd:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],text=True))
    current={r['path']:r for r in catalog['entries']}
    assert all(current[r['path']]==r for r in old['entries'])
    prefix='motiogen.evalkit.alignment.';graph={}
    for script in ('osim_pilot_subtalar.py','osim_subtalar_dynamics.py','osim_subtalar_reporting.py','osim_task_development_domain.py'):
        path=ROOT/'python/scripts'/script;assert str(path.relative_to(ROOT)) in catalog['pilot_entrypoints']
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('motiogen.'):
                assert node.module.startswith(prefix+'core.') or node.module in {prefix+'projection_sources_v2',prefix+'task_domain_sources'}
    for entry in ('core.subtalar_experiment','core.subtalar_dynamics','core.task_domain','task_domain_sources','projection_sources_v2'):
        pending=[prefix+entry];seen=set()
        while pending:
            mod=pending.pop()
            if mod in seen:continue
            seen.add(mod);path,imports=dependencies(mod)
            if path is None:continue
            if mod.startswith(prefix):
                allowed={'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'}
                assert current[str(path.relative_to(ROOT))]['class'] in allowed,(entry,mod)
            else:assert mod in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.geometry','motiogen.evalkit.rom.sets'}
            graph[mod]=imports;pending+=imports
    (tmp_path/'transitive_graph.json').write_text(json.dumps(graph,indent=2)+'\n')
