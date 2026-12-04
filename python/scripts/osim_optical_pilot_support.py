"""Storage, environment and immutable-input guards for the approved two-stage pilot."""
from pathlib import Path
import ast
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import numpy as np
import scipy

ROOT = Path('/home/heinrich/MorionGen-k5-actor-prior')
OUT = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_opencap_s11_and_han_pilot_v2')
CFG = ROOT / 'config/evalkit_osim_alignment_v1'
BASELINE = 'b14d30e929a569e8ad0a2cdb015391542a7f2fba'
DENIALS = dict(A_qualified=False, k2_0_allowed=False, inertia_verified=False,
               force_eligible=False, anatomical_bone_truth=False)
sys.path.insert(0, str(ROOT / 'utils'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def asset(path):
    p = Path(path).absolute()
    return dict(path=str(p), sha256=sha(p))


def read(path):
    if isinstance(path, dict):
        assert sha(path['path']) == path['sha256'], path['path']
        path = path['path']
    return json.loads(Path(path).read_text())


def write(path, value):
    p = Path(path).absolute()
    assert p.is_relative_to(OUT) or p.is_relative_to(CFG), p
    p.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if p.is_relative_to(CFG):
        assert len(encoded.encode()) < 500000
    with p.open('x') as stream:
        stream.write(encoded)
    return asset(p)


def environment():
    expected = read(ROOT / 'develop_logs/test_runs/20261127_k5_core_consolidation/environment.json')
    assert sys.version == expected['python_version']
    assert np.__version__ == expected['numpy'] and scipy.__version__ == expected['scipy']
    assert Path(sys.executable).resolve() == Path(expected['python']).resolve()
    assert all(os.environ.get(k) == '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
    import opensim
    assert opensim.GetVersionAndDate() == expected['opensim']
    return expected


def dependencies(entry):
    classes = {r['path']: r['class'] for r in read(CFG / 'active_architecture_v1.json')['entries']}
    queue = [Path(entry), Path(__file__)]; seen = set()
    while queue:
        p = queue.pop().resolve()
        if p in seen:
            continue
        seen.add(p)
        relative = str(p.relative_to(ROOT))
        assert classes.get(relative) != 'frozen_historical', relative
        package = '.'.join(p.relative_to(ROOT / 'utils').with_suffix('').parts[:-1]) if p.is_relative_to(ROOT / 'utils') else ''
        for n in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(n, ast.ImportFrom):
                name = importlib.util.resolve_name('.' * n.level + (n.module or ''), package) if n.level else n.module
                if name:
                    names = [name] + [name + '.' + a.name for a in n.names]
            elif isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            for name in names:
                if name.startswith('motiogen.'):
                    base = (ROOT / 'utils').joinpath(*name.split('.'))
                    queue.extend(q for q in (base.with_suffix('.py'), base / '__init__.py') if q.exists())
                elif name.startswith('osim_'):
                    q = ROOT / 'python/scripts' / (name + '.py')
                    if q.exists():
                        queue.append(q)
    loaded = []
    for name, module in list(sys.modules.items()):
        p = getattr(module, '__file__', None)
        if name.startswith('motiogen.') and p:
            relative = str(Path(p).resolve().relative_to(ROOT))
            assert classes.get(relative) != 'frozen_historical', relative
            loaded.append(relative)
    return dict(static_graph=[asset(p) for p in sorted(seen)], loaded_modules=sorted(loaded), frozen_historical_imports=[])


def fingerprint(p):
    return {'link': os.readlink(p)} if p.is_symlink() else {'sha256': sha(p)}


def main_tree():
    root = Path('/home/heinrich/MorionGen'); result = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        if Path(base) == root:
            dirs[:] = [d for d in dirs if d != '.git']
        for name in dirs + files:
            p = Path(base) / name
            if p.is_file() or p.is_symlink():
                result[str(p.relative_to(root))] = fingerprint(p)
    return result


def protect(phase):
    environment(); OUT.mkdir(parents=True, exist_ok=True)
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() == 'codex/k5-actor-prior'
    frozen = read(ROOT / 'develop_logs/test_runs/20261127_k5_core_consolidation/frozen_inputs.json')['assets']
    assert len(frozen) == 3350
    for ref in frozen:
        assert sha(ref['path']) == ref['sha256'], ref['path']
    paths = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', BASELINE], cwd=ROOT, text=True).splitlines()
    tracked = {p: fingerprint(ROOT / p) for p in paths}; main = main_tree()
    master = subprocess.check_output(['git', 'rev-parse', 'master'], cwd=ROOT, text=True).strip()
    if phase == 'before':
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == BASELINE
        for name, value in [('tracked', tracked), ('main', main)]:
            with gzip.open(OUT / (name + '_before.json.gz'), 'xt') as stream:
                json.dump(value, stream, separators=(',', ':'))
        result = dict(baseline=BASELINE, master=master, tracked=len(tracked), main=len(main), frozen=3350)
    else:
        for name, value in [('tracked', tracked), ('main', main)]:
            with gzip.open(OUT / (name + '_before.json.gz'), 'rt') as stream:
                before = json.load(stream)
            changed = [p for p in before.keys() | value.keys() if before.get(p) != value.get(p)]
            assert not changed, (name, changed)
        assert master == read(OUT / 'protection_before.json')['master']
        result = dict(passed=True, old_frozen_assets_unchanged=3350, old_tracked_unchanged=len(tracked),
                      main_files_and_links_unchanged=len(main), master_unchanged=True, plans_unchanged=True,
                      baseline=BASELINE, **DENIALS)
    write(OUT / ('protection_' + phase + '.json'), result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    protect(sys.argv[1])
