"""Traverse direct AND transitive local dependencies, including package imports."""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'motiogen.evalkit.alignment.'


def dependencies(module):
    path = ROOT/'utils'/Path(*module.split('.'))
    package = module
    if path.with_suffix('.py').is_file():
        path = path.with_suffix('.py'); package = module.rsplit('.', 1)[0]
    else:
        path = path/'__init__.py'
    if not path.is_file():
        return None, []
    result = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            result.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name('.'*node.level+(node.module or ''), package) if node.level else node.module
            result.add(base)
            result.update(base+'.'+a.name for a in node.names if a.name != '*')
        elif isinstance(node, ast.Call):
            assert not (isinstance(node.func, ast.Name) and node.func.id == '__import__'), path
            assert not (isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module'), path
    return path, sorted(m for m in result if m and m.startswith('motiogen.'))


def test_new_entry_transitive_graph_preserves_core_and_adapter_boundary(tmp_path):
    catalog = json.loads((ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json').read_text())
    classes = {e['path']: e['class'] for e in catalog['entries']}
    graph = {}
    for entry in ['core.handoff_contract', 'core.canonical_features', 'core.certification', 'core.osim_compiler', 'baseline_binding']:
        pending = [PREFIX+entry]; seen = set()
        while pending:
            mod = pending.pop()
            if mod in seen:
                continue
            seen.add(mod); path, imports = dependencies(mod)
            if path is None:
                continue  # imported class/function, rather than a module
            graph[mod] = imports
            if mod.startswith(PREFIX):
                cls = classes[str(path.relative_to(ROOT))]
                assert cls in ({'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'}), (entry, mod, cls)
            else:
                assert mod in {'motiogen.evalkit.k.actor_prior.contract',
                               'motiogen.evalkit.rom.sets', 'motiogen.evalkit.rom.geometry'}, (entry, mod)
            pending.extend(imports)
    assert PREFIX+'fixed_feature_validation' in graph
    assert PREFIX+'humanml_rotations' in graph
    assert 'motiogen.evalkit.k.actor_prior.contract' in graph
    (tmp_path/'transitive_dependencies.json').write_text(json.dumps(graph, indent=2)+'\n')
