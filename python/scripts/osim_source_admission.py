#!/usr/bin/env python
"""Freeze source admission without changing original data or historical results."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.admission import admit
from motiogen.evalkit.alignment.transforms import numerical_precision


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    index_path = ROOT / cfg['source_inventory']
    index = json.loads(index_path.read_text())
    refs = [asset(config), asset(index_path), asset(__file__), asset(ROOT/'python/scripts/osim_alignment.py')]
    refs += [asset(p) for p in sorted((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))]
    refs += [a['result'] for a in index['archives']]
    refs += [a['archive'] for a in index['archives']]
    for ref in refs:
        verify_asset(ref)
    frozen = output.with_name(output.stem + '_implementation')
    frozen.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils', 'python', 'config'):
            dest = frozen/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    bound = numerical_precision(**cfg['unchanged_numerical_budget']).translation_m
    write_new(output, {'config': cfg, 'identity': refs, 'archives': index['archives'],
                       'policy': dict(cfg['policy'], fixed_translation_bound_m=bound),
                       'environment': environment(), 'data_use': 'Previously exposed development source inventory; scope selection is not independent alignment acceptance.'})


def run(registration, output):
    from osim_alignment import environment
    r = json.loads(registration.read_text())
    if r['environment'] != environment():
        raise ValueError('Registered environment changed')
    for ref in r['identity']:
        verify_asset(ref)
    rows = []
    for a in r['archives']:
        archive = json.loads(Path(a['result']['path']).read_text())
        source_rows=[dict(row, package=Path(a['archive']['path']).stem) for row in archive['records']]
        if r['policy'].get('require_scene_domain'):
            from motiogen.evalkit.alignment.source_consistency import inspect_scene_domain
            with zipfile.ZipFile(a['archive']['path']) as z:
                for row in source_rows:
                    if not row['source_encoding_valid']:continue
                    payload=z.read(row['member'])
                    if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('Raw source identity changed')
                    row.update(inspect_scene_domain(payload,r['policy']['coordinate_scale_m']))
            print(json.dumps({'scene_checked':Path(a['archive']['path']).stem,
                              'domain_failures':sum(row.get('scene_domain_passed') is False for row in source_rows)}),flush=True)
        rows += source_rows
    result = admit(rows, r['policy'])
    result.update(registration=asset(registration), archives=r['archives'])
    for ref in r['identity']:
        verify_asset(ref)
    write_new(output, result)
    print(json.dumps({'counts': result['counts'], 'actors': [{k:a[k] for k in ('actor_id','decision','original_files','accepted_files','source_inconsistent_or_missing_files')} for a in result['actors']]}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['register', 'run'])
    p.add_argument('--config', type=Path); p.add_argument('--registration', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.phase == 'register': register(a.config.resolve(), a.output.resolve())
    else: run(a.registration.resolve(), a.output.resolve())


if __name__ == '__main__': main()
