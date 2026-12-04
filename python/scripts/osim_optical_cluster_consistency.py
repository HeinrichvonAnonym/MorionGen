#!/usr/bin/env python
"""Check frozen optical clusters against all retained original observations."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.marker_chirality import diagnose, label_correspondence
from motiogen.evalkit.alignment.optical_records import load_record, source_id
from motiogen.evalkit.alignment.bilateral import bilateral_direction
from osim_alignment import environment


def read(path): return json.loads(Path(path).read_text())


def progress(path, **value):
    if path is None: return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(value, updated_at=datetime.now(timezone.utc).isoformat()), ensure_ascii=False, indent=2)+'\n')
    os.replace(tmp, path)


def register(config, output):
    cfg = read(config)
    source_path = ROOT/cfg['source_registration']; r = read(source_path)
    decoded_path = ROOT/cfg['decoded_receipt']; data = read(decoded_path)
    cal_path = ROOT/cfg['calibration_receipt']; cal = read(cal_path)
    if data['registration'] != asset(source_path) or cal['registration'] != data['registration'] or cal['decoded'] != asset(decoded_path):
        raise ValueError('Frozen decoder/calibration/source binding differs')
    expected = {(a['actor_id'], role, source_id(s)) for a in r['actors']
                for role in ('calibration', 'validation') for s in a[role]}
    actual = {(row['actor_id'], row['role'], source_id(row['source'])) for row in data['rows']}
    if len(actual) != len(data['rows']) or actual != expected:
        raise ValueError('The full retained original denominator is required')
    if {a['actor_id'] for a in cal['actors']} != {a['actor_id'] for a in r['actors']}:
        raise ValueError('Frozen actor denominator differs')
    paths = {config, source_path, decoded_path, cal_path, Path(__file__), ROOT/'python/scripts/osim_alignment.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                 ('__init__.py', 'artifacts.py', 'marker_chirality.py', 'marker_clusters.py', 'transforms.py', 'optical_records.py', 'bilateral.py'))
    paths.update(ROOT/p for p in cfg.get('source_definition_files', []))
    for actor in cal['actors']:
        verify_asset(actor['calibration']); paths.add(Path(actor['calibration']['path']))
    refs = [asset(p) for p in sorted(paths)]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix in ('.py', '.json'):
            dest = snapshot/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    write_new(output, {'config': cfg, 'identity': refs, 'environment': environment(), 'rows': data['rows'],
                      'actors': cal['actors'], 'cluster': r['config']['clusters'][cfg['cluster']],
                      'k_fit_used': False, 'reference_origin': 'raw_source', 'A_qualified': False})
    print(json.dumps({'actors': len(cal['actors']), 'recordings': len(data['rows'])}), flush=True)


def run(registration, output, live):
    r = read(registration)
    if environment() != r['environment']: raise ValueError('Registered environment differs')
    for ref in r['identity']: verify_asset(ref)
    output.mkdir(parents=True, exist_ok=False)
    templates = {a['actor_id']: read(a['calibration']['path'])['templates'][r['config']['cluster']] for a in r['actors']}
    names = r['cluster']['markers']; target = names.index(r['config']['target'])
    title = r['config'].get('progress_title', 'Andy 原始头部点位跨动作一致性')
    start = time.monotonic(); rows = []
    for i, row in enumerate(r['rows']):
        obs = load_record(row); p = obs.cluster(names)['points']; template = templates[row['actor_id']]
        result = {k: row[k] for k in ('actor_id', 'role', 'source', 'frames')}
        result['geometry'] = diagnose(p, template, obs.recording_id, target)
        result['label_correspondence'] = label_correspondence(p, template['template_m'])
        if r['config'].get('bilateral_pairs'):
            result['bilateral'] = {key: bilateral_direction(obs.cluster(spec['markers'])['points'])
                                   for key, spec in r['config']['bilateral_pairs'].items()}
        write_new(output/'records'/(row['actor_id'].replace('/', '_')+'_'+Path(row['source']['member']).stem+'.json'), result)
        rows.append(result)
        if (i+1) % 10 == 0 or i+1 == len(r['rows']):
            elapsed = time.monotonic()-start
            progress(live, title=title, state='running',
                     message='检查冻结模板下的原始命名点对距离与方向；不重标点、不改演员身份、不将近共面符号变化自动判为错误。',
                     completed=i+1, total=len(r['rows']), unit='条完整记录', elapsed_seconds=elapsed)
            print(json.dumps({'completed': i+1, 'total': len(r['rows']), 'elapsed_seconds': elapsed}), flush=True)
    for ref in r['identity']: verify_asset(ref)
    for row in r['rows']: verify_asset(row['decoded'])
    write_new(output/'result.json', {'registration': asset(registration), 'rows': rows,
              'original_retained_records': len(rows), 'original_retained_frames': sum(v['frames'] for v in rows),
              'elapsed_seconds': time.monotonic()-start, 'source_repair_applied': False, 'admission_changed': False,
              'k_fit_used': False, 'measurement_uncertainty_established': False, 'A_qualified': False, 'k2_0_allowed': False})
    progress(live, title=title+' · 运行完成', state='analyzing',
             message='全部保留记录已核查；正在区分明确源异常、标签对应歧义和缺失覆盖。没有更改准入或 A 资格。',
             completed=len(rows), total=len(rows), unit='条完整记录')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=['register', 'run'])
    parser.add_argument('--config', type=Path); parser.add_argument('--registration', type=Path)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--live-progress', type=Path)
    a = parser.parse_args()
    if a.phase == 'register': register(a.config.resolve(), a.output.resolve())
    else:
        try: run(a.registration.resolve(), a.output.resolve(), a.live_progress)
        except Exception as exc:
            progress(a.live_progress, title='Andy 原始点位核查中断', state='failed', message=str(exc)); raise
