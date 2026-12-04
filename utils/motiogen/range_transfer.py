"""Content-Range checked, resumable parallel transfer of one pinned public file.

Completed chunks keep their own checksums. The caller must still verify the
publisher's whole-file checksum before treating the archive as source evidence.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
from threading import Lock
import time
import requests

from .downloads import policy, validate_asset_host
from .runtime import json_write
from .transfer import _get


def proxy_ranges(url, destination, expected_size, *, chunk_bytes, workers, progress_path):
    validate_asset_host(url)
    if expected_size < 1 or chunk_bytes < 1 or not 1 <= workers <= 16:
        raise ValueError('Pinned size, positive chunks and 1..16 workers required')
    destination, progress_path = Path(destination), Path(progress_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder = destination.with_name(destination.name + '.ranges')
    folder.mkdir(exist_ok=True)
    settings = policy()
    reserve = settings.get('disk_reserve_gib', 80) * 1024**3
    # Keep chunks and the assembled archive for traceability/resumption.
    if 2 * expected_size > shutil.disk_usage(folder).free - reserve:
        raise RuntimeError('Pinned range transfer would cross the disk reserve')
    identity = {'url': url, 'expected_size': expected_size, 'chunk_bytes': chunk_bytes}
    manifest = folder / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('Existing range directory belongs to another source')
    else:
        json_write(manifest, identity)
    blocks = [(a, min(a + chunk_bytes, expected_size) - 1) for a in range(0, expected_size, chunk_bytes)]
    # Make the original ZIP central directory available early for source inventory.
    schedule = blocks[-1:] + blocks[:-1]
    transferred = {a: 0 for a, _ in blocks}
    finished = set()
    lock = Lock()
    started, last = time.monotonic(), [0.]

    def progress(a, count, *, complete=False, force=False):
        with lock:
            transferred[a] = count
            if complete:
                finished.add(a)
            now = time.monotonic()
            if force or now - last[0] >= 5:
                elapsed = now - started
                total = sum(transferred.values())
                json_write(progress_path, {'title': '官方原生数据下载', 'state': 'downloading',
                    'message': f'{total / 1e9:.3f}/{expected_size / 1e9:.3f} GB；{len(finished)}/{len(blocks)} 个区块完整',
                    'bytes': total, 'expected_bytes': expected_size, 'complete_blocks': len(finished),
                    'total_blocks': len(blocks), 'elapsed_s': elapsed, 'workers': workers,
                    'whole_file_checksum_verified': False})
                last[0] = now

    def fetch(bounds):
        a, b = bounds
        count = b - a + 1
        target = folder / f'{a:012d}-{b:012d}.bin'
        receipt_path = target.with_suffix('.json')
        if target.exists():
            if not receipt_path.exists():
                raise ValueError('Unreceipted completed chunk must be inspected before reuse')
            receipt = json.loads(receipt_path.read_text())
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if (target.stat().st_size != count or receipt != {'start': a, 'end': b, 'size': count, 'sha256': digest}):
                raise ValueError('Completed chunk identity changed')
            progress(a, count, complete=True)
            return target
        partial = target.with_suffix('.part')
        error = None
        for attempt in range(3):
            progress(a, 0)
            retry_delay = 5 * (attempt + 1)
            response_evidence = None
            try:
                digest, size = hashlib.sha256(), 0
                with requests.Session() as session:
                    session.trust_env = True
                    with _get(session, url, {'Range': f'bytes={a}-{b}'}) as response:
                        retry_header = response.headers.get('Retry-After', '')
                        if retry_header.isdigit():
                            retry_delay = max(retry_delay, int(retry_header))
                        actual_range = response.headers.get('Content-Range', '')
                        response_evidence = {'status': response.status_code,
                            'content_range': actual_range if re.fullmatch(r'bytes \d+-\d+/\d+', actual_range) else None,
                            'retry_after_s': int(retry_header) if retry_header.isdigit() else None}
                        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {a}-{b}/{expected_size}':
                            raise RuntimeError('Exact public Content-Range response required')
                        if response.headers.get('Content-Length') not in (None, str(count)):
                            raise RuntimeError('Pinned range length differs')
                        with partial.open('wb') as stream:
                            for chunk in response.iter_content(1024**2):
                                if not chunk:
                                    continue
                                size += len(chunk)
                                if size > count:
                                    raise RuntimeError('Response exceeded its pinned range')
                                if time.monotonic() - started > settings.get('download_timeout_seconds', 21600):
                                    raise RuntimeError('Official range transfer timeout')
                                stream.write(chunk)
                                digest.update(chunk)
                                progress(a, size)
                if size != count:
                    raise RuntimeError('Incomplete original byte range')
                json_write(receipt_path, {'start': a, 'end': b, 'size': size, 'sha256': digest.hexdigest()})
                partial.replace(target)
                progress(a, count, complete=True, force=True)
                return target
            except (requests.RequestException, RuntimeError) as exc:
                error = type(exc).__name__ if isinstance(exc, requests.RequestException) else str(exc)
                json_write(target.with_name(target.stem + f'.attempt{attempt + 1}_{time.time_ns()}_error.json'),
                    {'start': a, 'end': b, 'error': error, 'response': response_evidence,
                     'retry_delay_s': retry_delay if attempt < 2 else None})
                if partial.exists():
                    partial.replace(partial.with_name(partial.name + f'.attempt{attempt + 1}_{time.time_ns()}'))
                if attempt < 2:
                    # Respect upstream Retry-After. Sleep in bounded pieces so
                    # each individual wait stays short and can be interrupted.
                    remaining = retry_delay
                    while remaining > 0:
                        pause = min(remaining, 60)
                        time.sleep(pause)
                        remaining -= pause
        raise RuntimeError('Official range transfer failed: ' + str(error))

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(fetch, schedule))
    except Exception:
        json_write(progress_path, {'title': '官方原生数据下载', 'state': 'failed',
            'message': '区块获取失败；保留已核验区块和具体响应记录，等待续传。',
            'bytes': sum(transferred.values()), 'expected_bytes': expected_size,
            'complete_blocks': len(finished), 'total_blocks': len(blocks),
            'whole_file_checksum_verified': False})
        raise
    ordered = sorted(paths, key=lambda p: int(p.name.split('-')[0]))
    assembled = destination.with_name(destination.name + '.assembling')
    if destination.exists():
        raise FileExistsError('Completed destination appeared during transfer')
    with assembled.open('wb') as out:
        for path in ordered:
            with path.open('rb') as stream:
                shutil.copyfileobj(stream, out, 8 * 1024**2)
    if assembled.stat().st_size != expected_size:
        raise RuntimeError('Complete chunk assembly has wrong size')
    assembled.replace(destination)
    json_write(progress_path, {'title': '官方原生数据下载', 'state': 'checking',
        'message': '全部区块已组装，等待官方整包校验值核对', 'bytes': expected_size,
        'expected_bytes': expected_size, 'whole_file_checksum_verified': False})
    return destination
