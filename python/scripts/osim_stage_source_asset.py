#!/usr/bin/env python
"""Freeze and verify a public source archive using the existing transfer policy."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.runtime import json_write


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    metadata = ROOT / cfg['metadata']
    official = json.loads(metadata.read_text())
    rows = [r for r in official['files'] if r['key'] == cfg['key']]
    if len(rows) != 1:
        raise ValueError('Exactly one official source identity required')
    row = rows[0]
    if row['size'] != cfg['expected_bytes'] or row['checksum'] != 'md5:' + cfg['expected_md5']:
        raise ValueError('Official size/checksum differs from the frozen source specification')
    from motiogen.downloads import validate_asset_host
    transfer_url = cfg.get('download_url', row['links']['self'])
    allowed_urls = {row['links']['self'], cfg['record'].rstrip('/') + '/files/' + quote(cfg['key'])}
    if transfer_url not in allowed_urls:
        raise ValueError('Only the official API or record file URL is allowed')
    validate_asset_host(transfer_url)
    paths = [config, metadata, Path(__file__), ROOT / 'python/scripts/osim_alignment.py',
             ROOT / 'config/downloads.json']
    paths += [ROOT / 'utils/motiogen' / p for p in
              ('transfer.py', 'range_transfer.py', 'downloads.py', 'runtime.py', 'config.py', 'evalkit/alignment/artifacts.py')]
    references = [asset(p) for p in paths]
    snapshot = output.with_name(output.stem + '_implementation')
    snapshot.mkdir(parents=True, exist_ok=False)
    for ref in references:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils', 'python', 'config'):
            target = snapshot / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    write_new(output, {'schema': 'source-asset-transfer-registration-v1', 'config': cfg,
                       'official_file': row, 'transfer_url': transfer_url,
                       'identity': references, 'environment': environment(),
                       'A_qualified': False, 'k_fit_used': False})


def checked(registration):
    from osim_alignment import environment
    r = json.loads(registration.read_text())
    if environment() != r['environment']:
        raise ValueError('Registered source acquisition environment changed')
    for ref in r['identity']:
        verify_asset(ref)
    return r


def run(registration, output):
    from motiogen.transfer import proxy_file
    r = checked(registration)
    cfg = r['config']
    destination = Path(cfg['destination'])
    started = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    if not destination.exists():
        if cfg.get('range_transfer'):
            from motiogen.range_transfer import proxy_ranges
            proxy_ranges(r['transfer_url'], destination, cfg['expected_bytes'],
                         **cfg['range_transfer'], progress_path=output.with_name(output.stem + '_download.json'))
        else:
            proxy_file(r['transfer_url'], destination, cfg['expected_bytes'])
    if destination.stat().st_size != cfg['expected_bytes']:
        raise ValueError('Existing source size differs; preserve it for diagnosis')
    progress = output.with_name(output.stem + '_progress.json')
    digests = {name: hashlib.new(name) for name in ('md5', 'sha256')}
    read = 0
    with destination.open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            for digest in digests.values():
                digest.update(chunk)
            read += len(chunk)
            json_write(progress, {'state': 'verifying_official_checksum', 'bytes': read,
                                  'expected_bytes': cfg['expected_bytes']})
    if digests['md5'].hexdigest() != cfg['expected_md5']:
        raise ValueError('Official MD5 mismatch; preserve the original for diagnosis')
    checked(registration)
    result = {'registration': asset(registration), 'status': 'official_content_verified',
              'asset': {'path': str(destination), 'sha256': digests['sha256'].hexdigest()},
              'md5': digests['md5'].hexdigest(), 'bytes': read, 'elapsed_s': time.monotonic() - started,
              'A_qualified': False, 'k_fit_used': False}
    write_new(output, result)
    json_write(progress, {'state': 'official_content_verified', 'bytes': read, 'expected_bytes': read})
    if cfg.get('range_transfer'):
        json_write(output.with_name(output.stem + '_download.json'),
                   {'title': '官方原生数据下载', 'state': 'completed',
                    'message': '整包官方 MD5 核验通过；文件可进入独立源定义验收',
                    'bytes': read, 'expected_bytes': read, 'whole_file_checksum_verified': True})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['register', 'run'])
    p.add_argument('--config', type=Path)
    p.add_argument('--registration', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.phase == 'register':
        register(a.config.resolve(), a.output.resolve())
    else:
        run(a.registration.resolve(), a.output.resolve())
