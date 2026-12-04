#!/usr/bin/env python
"""Register and preserve the full original Andy QTM metadata corpus."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    corpus = json.loads((ROOT/cfg['original_corpus']).read_text())
    source = json.loads((ROOT/cfg['source_registration']).read_text())
    roster = {r['member'].replace('xsens_mvnx/', 'qualisys_qtm/').replace('.xsens.mvnx', '.qualisys.qtm'): r['actor_id']
              for r in corpus['records']}
    # Archives may omit a common leading directory. The exact acquisition stem
    # must still match; this correspondence does not assert physical time sync.
    roster = {Path(k).name: v for k, v in roster.items()}
    if len(roster) != 195 or len(set(roster.values())) != 13:
        raise ValueError('Full original actor/acquisition denominator required')
    paths = [config, ROOT/cfg['original_corpus'], ROOT/cfg['source_registration'], Path(__file__),
             ROOT/'python/scripts/osim_alignment.py', ROOT/'utils/motiogen/evalkit/alignment/artifacts.py',
             ROOT/'utils/motiogen/evalkit/alignment/qtm_evidence.py']
    paths += sorted((ROOT/cfg['vendor']).glob('olefile/*.py'))
    refs = [asset(p) for p in paths]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config', 'python', 'utils'):
            dst = snapshot/p.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dst)
    return write_new(output, {'config': cfg, 'roster': roster, 'identity': refs,
        'source_expected': source['config'], 'environment': environment(), 'A_qualified': False})


def run(registration, output):
    from osim_alignment import environment
    r = json.loads(registration.read_text()); cfg = r['config']
    if environment() != r['environment']:
        raise ValueError('Frozen numerical environment changed')
    for ref in r['identity']: verify_asset(ref)
    receipt_path = ROOT/cfg['verified_asset_receipt']
    receipt_ref = asset(receipt_path); receipt = json.loads(receipt_path.read_text())
    expected = r['source_expected']
    if (receipt['status'] != 'official_content_verified' or receipt['md5'] != expected['expected_md5']
            or receipt['bytes'] != expected['expected_bytes']
            or receipt['asset']['path'] != expected['destination']
            or receipt['registration'] != asset(ROOT/cfg['source_registration'])):
        raise ValueError('Publisher whole-archive identity has not passed')
    verify_asset(receipt['asset'])
    sys.path.insert(0, str(ROOT/cfg['vendor']))
    from motiogen.evalkit.alignment.qtm_evidence import inspect_container
    output.mkdir(parents=True, exist_ok=False); started = time.monotonic(); rows = []
    def progress(state, error=None):
        p = output/'progress.json'; tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps({'title': 'Andy 原始 QTM 采集证据', 'state': state,
            'message': f'{len(rows)}/195 条原始记录；仅保留有字节依据的字段，未授予同步或测量资格',
            'elapsed_s': time.monotonic()-started, 'error': error, 'A_qualified': False}, ensure_ascii=False)+'\n'); tmp.replace(p)
    try:
        with zipfile.ZipFile(receipt['asset']['path']) as z:
            members = [n for n in z.namelist() if not n.endswith('/')]
            if len(members) != 195 or {Path(n).name for n in members} != set(r['roster']):
                raise ValueError('Original QTM acquisition roster differs')
            progress('running')
            for member in members:
                raw = z.read(member); actor = r['roster'][Path(member).name]
                result = inspect_container(raw)
                result.update(actor_id=actor, member=member, source_sha256=hashlib.sha256(raw).hexdigest(),
                    source_bytes=len(raw), whole_archive_verification=receipt_ref, source_admission_changed=False)
                path = output/(Path(member).name+'.json'); ref = write_new(path, result)
                rows.append({'actor_id': actor, 'member': member, 'result': ref,
                             'calibration_files': sorted({x['filename'] for x in result['calibration_file_references']})})
                progress('running')
        for ref in r['identity']+[receipt_ref, receipt['asset']]: verify_asset(ref)
        write_new(output/'index.json', {'registration': asset(registration), 'records': rows,
            'whole_archive_verification': receipt_ref, 'elapsed_s': time.monotonic()-started,
            'source_dispositions_changed': False, 'A_qualified': False, 'K_allowed': False})
        progress('completed')
    except BaseException as exc:
        progress('failed', str(exc)); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('phase', choices=['register', 'run'])
    p.add_argument('--config', type=Path); p.add_argument('--registration', type=Path)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    if a.phase == 'register': register(a.config.resolve(), a.output.resolve())
    else: run(a.registration.resolve(), a.output.resolve())
