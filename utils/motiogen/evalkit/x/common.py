"""Experiment identity and IO, shared by all X entry points."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = ROOT / 'config/evalkit_x_20261122/protocol.json'


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def protocol():
    return json.loads(PROTOCOL.read_text())


def data_root(value=None):
    value = value or os.environ.get('MORIONGEN_DATA_ROOT')
    if not value:
        raise ValueError('Supply --data-root or MORIONGEN_DATA_ROOT; never guess a mount or use the source checkout for large data')
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('External data root does not exist')
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Large artifacts must be outside the source checkout')
    if path.stat().st_dev == ROOT.stat().st_dev:
        raise ValueError('Large data must be on a separately mounted external filesystem')
    return path


def identity():
    def git(*args):
        return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, check=True).stdout
    return dict(time=stamp(), git_sha=git('rev-parse', 'HEAD').strip(),
                git_status=git('status', '--short'), protocol_sha256=sha256(PROTOCOL))


def require_frozen(root, dataset):
    if dataset not in protocol()['datasets']:
        raise ValueError('Unregistered dataset identity')
    if dataset == 'han':
        return None
    path = Path(root) / 'freeze.json'
    if not path.is_file():
        raise ValueError(f'{dataset} prediction is locked until method and protocol are frozen')
    frozen = json.loads(path.read_text())
    if frozen.get('format') != 'x-freeze-v1' or frozen.get('status') != 'frozen' or frozen.get('protocol_sha256') != sha256(PROTOCOL):
        raise ValueError('Freeze manifest is missing, invalid or mismatched')
    if not frozen.get('method') or not frozen.get('files') or not frozen.get('evidence') or not frozen.get('evidence_by_role') or not frozen.get('data_files'):
        raise ValueError('Incomplete freeze evidence')
    for name, expected in frozen['files'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Frozen implementation changed: {name}')
    for name, expected in frozen['evidence'].items():
        if sha256(name) != expected:
            raise ValueError('Frozen reference/bandwidth/qualification/acceptance evidence changed')
    for name,expected in frozen['data_files'].items():
        if sha256(name)!=expected:raise ValueError('Frozen source/reference/interval files changed')
    return frozen
