"""KX1 policy over the preserved, regression-tested X5 process boundary.

Only this adapter configures the historical guard's runtime output directory.
No frozen source file is edited. Production cannot read motion/force payloads;
the explicit regression launcher permits only the already approved fixtures.
"""
import os
from pathlib import Path
from . import s9_load_access as _base

ROOT = _base.ROOT
DISK = _base.DISK
OUT = DISK / 'outputs/20261130_kx1_full_chain_freeze_and_dashboard'
PREVIOUS = DISK / 'outputs/20261130_s9_load_gc_orthoload'
ORIGINAL_SEALED = _base.sealed


def metadata_path(path):
    p = Path(os.path.abspath(os.fsdecode(path)))
    return p.is_relative_to(ROOT / 'develop_logs/notes') and p.suffix in ('.json', '.md')


def raw_payload(path):
    p = Path(os.path.abspath(os.fsdecode(path)))
    return (p.is_relative_to(DISK / 'datasets') or
            (p.is_relative_to(DISK / 'outputs') or p.is_relative_to(ROOT / 'develop_logs/test_runs'))
            and p.suffix.lower() in ('.npz', '.npy', '.trc', '.c3d', '.bvh', '.csv', '.mot', '.sto', '.akf', '.zip'))


def sealed_identity(path):
    # A committed aggregate summary can describe a sealed actor. Its contents
    # are metadata; its referenced actor assets must never be followed.
    return False if metadata_path(path) else ORIGINAL_SEALED(path)


def sealed(path):
    if sealed_identity(path):
        return True
    p = Path(os.path.abspath(os.fsdecode(path)))
    return os.environ.get('KX1_MODE') != 'regression' and not p.is_relative_to(OUT) and raw_payload(p)


def install_guard():
    if os.environ.get('KX1_MODE') not in ('production', 'regression'):
        raise RuntimeError('KX1 requires the explicit traced launcher mode')
    _base.OUT = OUT
    _base.sealed = sealed
    return _base.install_guard()


def require_runtime():
    _base.require_runtime()
    if _base.OUT != OUT or os.environ.get('KX1_MODE') not in ('production', 'regression'):
        raise RuntimeError('KX1 runtime policy mismatch')


def read(path):
    require_runtime()
    return _base.read(path)


def asset(path):
    require_runtime()
    return _base.asset(path)


def verify(ref):
    require_runtime()
    return _base.verify(ref)


def write(path, value):
    require_runtime()
    return _base.write(path, value)
