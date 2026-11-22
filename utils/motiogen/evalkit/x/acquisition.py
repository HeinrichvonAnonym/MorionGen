"""Scoped official-source acquisition; never puts source data in the checkout."""
import html
import io
from pathlib import Path
import re
import shutil
import tarfile
import time
import zipfile
from urllib.parse import urljoin, urlsplit

import requests

from .common import ROOT, data_root, protocol, save_json, sha256, stamp

HOSTS = {'gepettoweb.laas.fr', 'access.yareta.unige.ch', 'yareta.unige.ch', 'csr.bu.edu', 'laas.hal.science'}


class AccessRequired(RuntimeError):
    pass


class RangeReader(io.RawIOBase):
    """Read small ZIP metadata/pilot members while a full official transfer runs."""
    def __init__(self,url,size):
        validate_url(url); self.url=url; self.size=size; self.position=0; self.session=requests.Session()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self,offset,whence=0):
        self.position=(0 if whence==0 else self.position if whence==1 else self.size)+offset
        if self.position<0: raise ValueError('Negative source seek')
        return self.position

    def read(self,size=-1):
        size=min(self.size-self.position,size if size>=0 else self.size-self.position)
        if size<=0:return b''
        if size>32*1024**2:raise ValueError('Range pilot request too large; use the full archive download')
        start=self.position
        with self.session.get(self.url,headers={'Range':f'bytes={start}-{start+size-1}'},
                              stream=True,timeout=(30,90),allow_redirects=False) as response:
            if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                raise RuntimeError('Official archive does not confirm byte-range access')
            data=response.content
            if len(data)!=size:raise RuntimeError('Incomplete source range')
        self.position+=len(data);return data

    def close(self):
        self.session.close();super().close()


def validate_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or parsed.hostname not in HOSTS or parsed.username:
        raise ValueError('Download URL is outside the registered official HTTPS sources')


def access_report(path, items):
    rows = ''.join('<li><a href="' + html.escape(x['landing'], quote=True) + '">' +
                   html.escape(x['dataset']) + '</a>: ' + html.escape(x['reason']) + '</li>' for x in items)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text('<!doctype html><meta charset="utf-8"><title>X 数据访问待办</title>'
                         '<h1>X 数据访问待办</h1><p>官方访问受限。请打开官方页面检查登录、许可或浏览器验证要求，然后重试对应下载。'
                         '外验预测尚未运行；不依赖此访问的工作继续。</p><ul>' + rows + '</ul>')


def _download_once(url, destination, expected_size=None):
    validate_url(url)
    destination = Path(destination)
    # A caller must first select an existing external volume.
    data_root(destination.parent if destination.parent.exists() else next(p for p in destination.parents if p.exists()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.with_name(destination.name + '.receipt.json')
    if destination.exists():
        if expected_size is not None and destination.stat().st_size != expected_size:
            raise ValueError('Existing source does not match registered size')
        import json
        digest=sha256(destination)
        if receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous.get('sha256')!=digest:raise ValueError('Existing file differs from its source receipt')
        else:
            save_json(receipt, dict(source=url.split('?')[0], time=stamp(), bytes=destination.stat().st_size,
                                    sha256=digest, status='verified_existing',publisher_checksum_available=False))
        return destination
    partial = destination.with_name(destination.name + '.part')
    reserve = protocol()['engineering_defaults']['disk_reserve_gib'] * 1024**3
    started = time.monotonic()
    with requests.Session() as session:
        offset = partial.stat().st_size if partial.exists() else 0
        current = url
        for _ in range(10):
            validate_url(current)
            response = session.get(current, headers={'Range': f'bytes={offset}-'} if offset else {},
                                   timeout=(30, 90), stream=True, allow_redirects=False)
            if response.is_redirect:
                current = urljoin(current, response.headers['Location']); response.close()
                continue
            break
        else:
            raise RuntimeError('Official redirect limit exceeded')
        with response:
            if response.status_code in (401, 403) or 'text/html' in response.headers.get('Content-Type', ''):
                raise AccessRequired('Official source requires access or license confirmation; inspect the landing page')
            response.raise_for_status()
            if offset and response.status_code == 200:
                offset = 0  # Range ignored: replace partial, never append an entire archive.
            if offset and not re.match(rf'bytes {offset}-\d+/', response.headers.get('Content-Range', '')):
                raise RuntimeError('Resume offset not confirmed by server')
            total = offset + int(response.headers['Content-Length']) if response.headers.get('Content-Length') else expected_size
            response_metadata={key:response.headers.get(key) for key in ('ETag','Last-Modified','Content-Disposition','Content-Type')}
            if offset and receipt.exists():
                import json
                previous=json.loads(receipt.read_text()).get('http_version_evidence',{})
                for key in ('ETag','Last-Modified'):
                    if previous.get(key) and response_metadata.get(key) and previous[key]!=response_metadata[key]:
                        raise RuntimeError('Source archive version changed; preserve partial and re-audit before resuming')
            if expected_size is not None and total is not None and total != expected_size:
                raise RuntimeError('Official size changed; re-audit version before download')
            if total and shutil.disk_usage(destination.parent).free - (total-offset) < reserve:
                raise RuntimeError('Download would cross external-disk reserve')
            count = offset; last = 0
            with partial.open('ab' if offset else 'wb') as handle:
                for chunk in response.iter_content(1024**2):
                    if shutil.disk_usage(destination.parent).free < reserve + len(chunk):
                        raise RuntimeError('External-disk reserve reached')
                    handle.write(chunk); count += len(chunk)
                    if time.monotonic() - last > 10:
                        save_json(receipt, dict(status='downloading', bytes=count, expected_bytes=total,http_version_evidence=response_metadata))
                        last = time.monotonic()
            if total is not None and count != total:
                raise RuntimeError('Incomplete official download')
    partial.replace(destination)
    save_json(receipt, dict(source=url.split('?')[0], time=stamp(), bytes=count, sha256=sha256(destination),
                            status='downloaded', elapsed_s=time.monotonic()-started,http_version_evidence=response_metadata,
                            publisher_checksum_available=False))
    return destination


def download(url,destination,expected_size=None):
    """Resume transient transport failures; never retry access or version changes."""
    destination=Path(destination)
    for attempt in range(3):
        try:return _download_once(url,destination,expected_size)
        except requests.RequestException as exc:
            import json
            receipt=destination.with_name(destination.name+'.receipt.json')
            previous=json.loads(receipt.read_text()) if receipt.exists() else {}
            previous.update(status='retrying' if attempt<2 else 'transport_failed',transport_error=type(exc).__name__,attempt=attempt+1)
            save_json(receipt,previous)
            if attempt==2:raise RuntimeError('Official transfer failed after resumable attempts: '+type(exc).__name__) from None
            time.sleep(attempt+1)


def extract_tar(source, destination):
    """Reject links/devices/traversal and avoid overwriting a previous extraction."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        for member in members:
            target = (root / member.name).resolve()
            if (root != target and root not in target.parents) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe archive member')
            if member.isfile() and target.exists():
                raise FileExistsError('Extraction already exists; verify instead of overwriting')
        required = sum(m.size for m in members)
        if shutil.disk_usage(root).free - required < protocol()['engineering_defaults']['disk_reserve_gib'] * 1024**3:
            raise RuntimeError('Extraction would cross disk reserve')
        archive.extractall(root, members=members, filter='data')
    save_json(root / 'extraction.json', dict(source_sha256=sha256(source), files=[m.name for m in members if m.isfile()], time=stamp()))


def extract_zip(source, destination):
    root = Path(destination).resolve(); root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        for member in members:
            target = (root/member.filename).resolve()
            if (target != root and root not in target.parents) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe ZIP member')
            if not member.is_dir() and target.exists(): raise FileExistsError('ZIP extraction already exists')
        if shutil.disk_usage(root).free - sum(m.file_size for m in members) < protocol()['engineering_defaults']['disk_reserve_gib']*1024**3:
            raise RuntimeError('ZIP extraction would cross disk reserve')
        archive.extractall(root)
    save_json(root/'extraction.json', dict(source_sha256=sha256(source), files=[m.filename for m in members if not m.is_dir()], time=stamp()))


def acquire_grouvel(root):
    base = data_root(root)/'datasets/grouvel_2023_v1'; metadata = base/'metadata'; metadata.mkdir(parents=True, exist_ok=True)
    endpoint = 'https://access.yareta.unige.ch/access/metadata/e72b9ec2-d097-45ac-8126-d04035407f51'
    with requests.Session() as session:
        response = session.get(endpoint, timeout=(30,60)); response.raise_for_status(); description = response.json()
        save_json(metadata/'public_metadata.json', description)
        if description['currentAccess'] != 'PUBLIC': raise AccessRequired('Archive is not publicly accessible')
        if not (base/'archives/grouvel_2023.zip.part').exists() and not (base/'archives/grouvel_2023.zip').exists():
            link = description['_links']['prepare-download']['href']; validate_url(link)
            prepared = session.post(link, json={}, timeout=(30,60))
            if prepared.status_code in (401,403): raise AccessRequired('Preparation requires authentication or license acceptance')
            prepared.raise_for_status()
        # The official archive download resource is public. Do not need or persist a login token.
        link = description['_links']['download']['href']; validate_url(link)
        response = session.get(link, stream=True, timeout=(30,90))
        with response:
            if response.status_code in (401,403): raise AccessRequired('Archive download requires authentication')
            response.raise_for_status()
            if 'json' in response.headers.get('Content-Type','') or 'text/html' in response.headers.get('Content-Type',''):
                raise RuntimeError('Prepared archive is not ready; retain source metadata and retry later')
            size = int(response.headers['Content-Length'])
            save_json(metadata/'archive_version.json', dict(bytes=size, content_type=response.headers.get('Content-Type'),
                disposition=response.headers.get('Content-Disposition'), source=link, time=stamp()))
    archive = download(link, base/'archives/grouvel_2023.zip', size)
    if not (base/'raw/extraction.json').exists(): extract_zip(archive, base/'raw')
    return archive


def acquire_han(root,subjects,workers=3,modality='c3d'):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    root=data_root(root);base=root/'datasets/groundlink_v1';rows=[]
    if modality not in ('c3d','force') or not subjects or any(s not in {f's{i:03d}' for i in range(1,8)} for s in subjects) or not 1<=workers<=6:
        raise ValueError('Registered Han subjects only; at most six CPU workers')
    def one(subject):
        url=f'https://csr.bu.edu/groundlink/groundlink_data/{modality}/{subject}_{modality}.zip'
        response=requests.head(url,timeout=(30,60))
        if response.status_code in (401,403):raise AccessRequired('Official source access denied; inspect the landing page')
        response.raise_for_status();size=int(response.headers['Content-Length'])
        archive=download(url,base/'archives'/f'{subject}_{modality}.zip',size)
        target=base/('raw' if modality=='c3d' else 'force_raw')/subject
        if not (target/'extraction.json').exists():extract_zip(archive,target)
        return dict(subject=subject,status='downloaded_verified_extracted',bytes=size,archive=str(archive))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one,s):s for s in subjects}
        for future in as_completed(futures):
            try:rows.append(future.result())
            except AccessRequired:
                report=ROOT/'develop_logs/notes/20261122_x_access_required.html'
                rows.append(dict(subject=futures[future],status='access_required',html=str(report)))
                access_report(report,[dict(dataset='GroundLink '+r['subject'],landing='https://csr.bu.edu/groundlink/',
                    reason='原始 C3D 尚未下载；请检查官方访问要求') for r in rows if r['status']=='access_required'])
                print(__import__('json').dumps(rows[-1],ensure_ascii=False),flush=True)
            except Exception as exc:rows.append(dict(subject=futures[future],status='acquisition_failure',error=type(exc).__name__))
            save_json(base/('acquisition_batch.receipt.json' if modality=='c3d' else 'force_acquisition_batch.receipt.json'),dict(subjects=subjects,modality=modality,workers=workers,results=rows,time=stamp()))
    return rows
