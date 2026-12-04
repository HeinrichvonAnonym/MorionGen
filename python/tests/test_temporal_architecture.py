import ast
import json
import subprocess
from pathlib import Path
from test_handoff_architecture import dependencies,ROOT


def test_new_causal_and_offline_entry_graph_and_unchanged_old_classes(tmp_path):
    p=ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json';current=json.loads(p.read_text())
    old=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','c9e40e26:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],text=True))
    rows={r['path']:r for r in current['entries']};assert all(rows[r['path']]==r for r in old['entries'])
    prefix='motiogen.evalkit.alignment.';graph={}
    for script in ('osim_pilot_temporal.py','osim_temporal_diagnostics.py','osim_temporal_regression.py','osim_temporal_reporting.py'):
        path=ROOT/'python/scripts'/script
        assert str(path.relative_to(ROOT)) in current['pilot_entrypoints']
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('motiogen.'):
                assert node.module.startswith(prefix+'core.') or node.module==prefix+'projection_sources_temporal'
    for entry in ('core.causal_projection','core.temporal_audit','projection_sources_temporal'):
        pending=[prefix+entry];seen=set()
        while pending:
            module=pending.pop()
            if module in seen:continue
            seen.add(module);path,imports=dependencies(module)
            if path is None:continue
            if module.startswith(prefix):
                assert rows[str(path.relative_to(ROOT))]['class'] in ({'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'})
            else:assert module in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.geometry','motiogen.evalkit.rom.sets'}
            graph[module]=imports;pending.extend(imports)
        if entry=='core.causal_projection':assert prefix+'core.temporal_audit' not in seen
    (tmp_path/'temporal_dependency_graph.json').write_text(json.dumps(graph,indent=2)+'\n')
