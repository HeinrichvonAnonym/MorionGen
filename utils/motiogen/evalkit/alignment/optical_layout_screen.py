"""Source-only layout evidence, without fitting or disposition decisions."""
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import json
import re
import shutil
import subprocess
import time

import numpy as np

from .artifacts import asset, verify_asset, write_new
from .object_registry import read
from .optical_sources import load_reliable_original


def motion_name(member):
    seq, trial = re.search(r'_Seq_(\d+)_Trial_(\d+)', member).groups()
    return f'S{seq}T{trial}', int(seq)


def finite_stats(values):
    v = np.asarray(values, float).ravel()
    v = v[np.isfinite(v)]
    return {'count': len(v), **{k: float(np.quantile(v, q)) if len(v) else None
                             for k, q in [('min', 0), ('median', .5), ('p95', .95), ('max', 1)]}}


def pair_metrics(points, names, markers):
    """Pairwise masks, not an all-markers-visible intersection."""
    rows = {}
    deviations = []
    for a, b in combinations(markers, 2):
        d = np.linalg.norm(points[:, names.index(a)] - points[:, names.index(b)], axis=-1)
        d = d[np.isfinite(d)]
        median = float(np.median(d)) if len(d) else None
        dev = abs(d - median) if len(d) else np.array([])
        rows[a + '/' + b] = {'samples': len(d), 'original_frames': len(points),
                            'median_m': median, 'within_absolute_deviation_m': finite_stats(dev)}
        deviations.append(dev)
    return {'pairs': rows, 'within_absolute_deviation_m': finite_stats(np.concatenate(deviations)),
            'worst_pair_within_p95_m': finite_stats([r['within_absolute_deviation_m']['p95'] for r in rows.values()])['max'],
            'valid_pair_samples': sum(r['samples'] for r in rows.values()),
            'original_pair_samples': len(points) * len(rows)}


def rms_difference(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    good = np.isfinite(a) & np.isfinite(b)
    return {'pairs': int(good.sum()), 'rms_m': float(np.sqrt(np.mean((a[good] - b[good]) ** 2))) if good.any() else None}


def grouping_evidence(matrix, labels, members):
    """Descriptive equal-motion centroids; association is not causal attribution."""
    matrix = np.asarray(matrix, float)
    complete = np.isfinite(matrix).all(0)
    rows = {}
    for label in sorted(set(labels)):
        ix = np.array([x == label for x in labels])
        v = matrix[ix]
        center = [float(np.mean(c)) if np.isfinite(c).all() else None for c in v.T]
        rows[label] = {'members': [m for m, keep in zip(members, ix) if keep],
                       'pair_mean_m': center,
                       'within_group_pair_span_m': [float(np.ptp(c)) if np.isfinite(c).all() else None for c in v.T]}
    comparisons = [{'first': a, 'second': b, **rms_difference(rows[a]['pair_mean_m'], rows[b]['pair_mean_m'])}
                   for a, b in combinations(rows, 2)]
    total = float(np.sum((matrix[:, complete] - matrix[:, complete].mean(0)) ** 2))
    within = sum(float(np.sum((matrix[np.array([x == label for x in labels])][:, complete] -
                              matrix[np.array([x == label for x in labels])][:, complete].mean(0)) ** 2))
                 for label in rows)
    return {'groups': rows, 'between_group_rms': comparisons, 'complete_pairs': int(complete.sum()),
            'between_fraction_of_median_vector_variation': (1 - within / total) if total > 0 and len(rows) > 1 else None,
            'interpretation': 'Descriptive association; date, task, sequence, posture and reattachment may be confounded.'}


def summarize_group(records, group):
    pairs = list(records[0]['groups'][group]['pairs'])
    matrix = np.array([[r['groups'][group]['pairs'][p]['median_m'] for p in pairs] for r in records], float)
    cal_ix = [i for i, r in enumerate(records) if r['role'] == 'calibration']
    if len(cal_ix) != 2:
        raise ValueError('The original two calibration records must be preserved')
    reference = np.mean(matrix[cal_ix], axis=0)  # Missing evidence stays missing.
    motions = []
    for i, r in enumerate(records):
        motions.append({'motion': r['motion'], 'member': r['member'], 'role': r['role'], 'date': r['date'],
                        'seq': r['seq'], 'reference_rms': rms_difference(matrix[i], reference),
                        'each_calibration_rms': {records[j]['motion']: rms_difference(matrix[i], matrix[j]) for j in cal_ix},
                        'within_absolute_deviation_m': r['groups'][group]['within_absolute_deviation_m'],
                        'worst_pair_within_p95_m': r['groups'][group]['worst_pair_within_p95_m'],
                        'valid_pair_samples': r['groups'][group]['valid_pair_samples'],
                        'original_pair_samples': r['groups'][group]['original_pair_samples']})
    spans = {}
    for j, pair in enumerate(pairs):
        good = np.flatnonzero(np.isfinite(matrix[:, j]))
        lo, hi = (good[np.argmin(matrix[good, j])], good[np.argmax(matrix[good, j])]) if len(good) else (None, None)
        spans[pair] = {'span_m': float(matrix[hi, j] - matrix[lo, j]) if len(good) else None,
                       'min_motion': records[lo]['motion'] if len(good) else None,
                       'max_motion': records[hi]['motion'] if len(good) else None,
                       'available_motions': len(good)}
    order = sorted(range(len(records)), key=lambda i: records[i]['start_unix_s'])
    adjacent = []
    for a, b in zip(order[:-1], order[1:]):
        adjacent.append({'first': records[a]['motion'], 'second': records[b]['motion'],
                         **rms_difference(matrix[a], matrix[b]),
                         'date_changed': records[a]['date'] != records[b]['date'],
                         'seq_changed': records[a]['seq'] != records[b]['seq'],
                         'qtm_reference_changed': records[a]['qtm_calibration_references'] != records[b]['qtm_calibration_references']})
    labels = {'date': [r['date'] for r in records], 'seq': [str(r['seq']) for r in records],
              'date_seq': [r['date'] + '/Seq' + str(r['seq']) for r in records],
              'qtm_reference': [';'.join(r['qtm_calibration_references']) for r in records]}
    return {'pair_order': pairs, 'pair_median_span': spans, 'max_pair_span_m': finite_stats([v['span_m'] for v in spans.values()])['max'],
            'reference_pair_medians_m': [float(x) if np.isfinite(x) else None for x in reference],
            'calibration_motions': [records[i]['motion'] for i in cal_ix],
            'calibration_pair_median_rms': rms_difference(matrix[cal_ix[0]], matrix[cal_ix[1]]),
            'reference_rms_m': finite_stats([r['reference_rms']['rms_m'] for r in motions]),
            'within_motion_p95_m': finite_stats([r['within_absolute_deviation_m']['p95'] for r in motions]),
            'motions': motions, 'chronological_transitions': adjacent,
            'grouping': {name: grouping_evidence(matrix, lab, [r['motion'] for r in records]) for name, lab in labels.items()}}


def mm(value):
    return '缺证' if value is None else f'{value * 1000:.2f}'


def render_actor(actor, output):
    lines = [f"**{actor['actor_id']} 原始光学布局账本**", '',
             '仅原始可靠点；没有 IK、模型拟合、阈值判定或来源处置。点距单位 mm。日期来自原始光学 Unix UTC；QTM 引用不是测量精度证书。', '',
             '| 动作 | 登记角色 | 采集日期 | 原始 Seq | QTM 校准引用 |', '|---|---|---|---:|---|']
    for r in actor['records']:
        lines.append(f"| {r['motion']} | {r['role']} | {r['date']} | {r['seq']} | {', '.join(r['qtm_calibration_references'])} |")
    for group, g in actor['groups'].items():
        cal = g['calibration_motions']
        lines += ['', f'**{group}** — {g["interpretation"]}', '',
                  'RMS 对比使用各点对的动作中位数；参考为两条登记标定动作等权均值。动作内 P95 汇合该动作各点对对自身中位数的绝对偏差；另列最差点对 P95，逐点对值见 JSON。', '',
                  f'| 动作 | 对共同参考 RMS | 对 {cal[0]} RMS | 对 {cal[1]} RMS | 动作内 P95 | 最差点对 P95 | 有效点对样本／原始分母 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in g['motions']:
            values = [r['reference_rms']['rms_m'], *(r['each_calibration_rms'][c]['rms_m'] for c in cal),
                      r['within_absolute_deviation_m']['p95'], r['worst_pair_within_p95_m']]
            lines.append(f"| {r['motion']} | " + ' | '.join(mm(v) for v in values) + f" | {r['valid_pair_samples']}/{r['original_pair_samples']} |")
        lines += ['', '| 点对 | 动作中位数跨度 | 最低动作 | 最高动作 |', '|---|---:|---|---|']
        for pair, r in g['pair_median_span'].items():
            lines.append(f"| {pair} | {mm(r['span_m'])} | {r['min_motion']} | {r['max_motion']} |")
    (output / 'table.md').write_text('\n'.join(lines) + '\n')


def run(config, output, root):
    from osim_alignment import environment
    start = time.monotonic()
    cfg = json.loads(config.read_text()); output.mkdir(parents=True, exist_ok=False)
    refs = [asset(config)] + [asset(root / cfg[k]) for k in ('quality_index', 'rigidity_index', 'qtm_bindings')]
    quality, rigidity, bindings = [read(r) for r in refs[1:]]
    qtm = {}
    for group in bindings['groups']:
        for r in group['records']:
            key = Path(r['member']).name.replace('.qtm', '.csv')
            if key in qtm: raise ValueError('Ambiguous QTM source identity')
            qtm[key] = (group, r)
    rigid = {a['actor_id']: a for a in rigidity['actors']}
    inputs = []
    for entry in quality['actors']:
        actor = read(entry['result']); refs.append(entry['result'])
        rigid_ref = rigid[entry['actor_id']]['result']; refs.append(rigid_ref)
        rrecords = {r['member']: r for r in read(rigid_ref)['records']}
        for row in actor['records']:
            src = read(row['result']); refs.extend([row['result'], src['decoded'], src['quality']])
            rr = rrecords[row['member']]['result']; old = read(rr); refs.append(rr)
            if old['source'] != row['result']: raise ValueError('rigidity_v2 refers to another source mask')
            group, qr = qtm[Path(row['member']).name]
            if group['actor_id'] != actor['actor_id']: raise ValueError('Wrong QTM actor')
            refs.append(qr['qtm_metadata']); read(qr['qtm_metadata'])
        inputs.append(actor)
    if len(inputs) != cfg['expected_actors'] or sum(len(a['records']) for a in inputs) != cfg['expected_records']:
        raise ValueError('Full source roster changed')
    code = [Path(__file__), root / 'python/scripts/osim_optical_layout_screen.py', root / 'python/scripts/osim_alignment.py']
    code += [root / 'utils/motiogen/evalkit/alignment' / n for n in ('optical_sources.py', 'object_registry.py', 'artifacts.py')]
    refs += [asset(p) for p in code]
    for p in [config, *code]:
        dest = output / 'implementation' / p.relative_to(root); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    for ref in refs: verify_asset(ref)
    reg = write_new(output / 'registration.json', {'config': cfg, 'identities': refs, 'environment': environment(),
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'uses_IK': False, 'fits_model': False, 'uses_repaired_values': False, 'source_admission_changed': False,
        'historical_exposure': 'Previously development-exposed source records; descriptive screening, not blind acceptance.'})
    actors = []; frames = 0
    for actor in sorted(inputs, key=lambda a: int(a['actor_id'].split('/')[-1])):
        rows = []
        for row in actor['records']:
            record, p, times, names, _, _ = load_reliable_original(row)
            if len(p) != row['frames']: raise ValueError('Frame denominator changed')
            group, qr = qtm[Path(row['member']).name]
            utc = datetime.fromtimestamp(times[0], timezone.utc)
            delta = abs(times[0] - datetime.fromisoformat(qr['optical_first_absolute_UTC']).timestamp())
            if delta > cfg['clock_binding_bound_s']: raise ValueError('Optical clock does not match QTM binding')
            motion, seq = motion_name(row['member']); frames += len(p)
            rows.append({'motion': motion, 'member': row['member'], 'role': row['role'], 'seq': seq,
                'start_unix_s': float(times[0]), 'first_absolute_UTC': utc.isoformat(), 'date': utc.date().isoformat(),
                'last_absolute_UTC': datetime.fromtimestamp(times[-1], timezone.utc).isoformat(),
                'frames': len(p), 'source': row['result'], 'raw': record['decoded'], 'quality': record['quality'],
                'qtm_metadata': qr['qtm_metadata'], 'qtm_calibration_references': group['declared_calibration_references'],
                'camera_metadata_sha256': group['camera_metadata_sha256'], 'clock_binding_difference_s': delta,
                'groups': {g: pair_metrics(p, names, spec['markers']) for g, spec in cfg['groups'].items()}})
        value = {'actor_id': actor['actor_id'], 'records': rows,
                 'groups': {g: {**summarize_group(rows, g), 'interpretation': spec['interpretation']} for g, spec in cfg['groups'].items()},
                 'rigidity_v2_reference': rigid[actor['actor_id']]['result'], 'A_qualified': False, 'k2_0_allowed': False,
                 'source_admission_changed': False, 'session_models_created': False}
        folder = output / actor['actor_id'].replace('/', '_'); ref = write_new(folder / 'result.json', value)
        render_actor(value, folder); actors.append({'actor_id': actor['actor_id'], 'result': ref, 'table': asset(folder / 'table.md')})
        print(actor['actor_id'], 'completed', flush=True)
    if frames != cfg['expected_frames']: raise ValueError('Full frame denominator changed')
    for ref in refs: verify_asset(ref)
    lines = ['**全 13 人 × 7 分组布局总表**', '',
        '每格为：最大点对跨动作中位数跨度 / 相对两标定动作等权参考的最大 RMS / 动作内绝对偏差 P95 的最小–最大值，单位 mm。', '',
        '胸廓列是非单刚体表面点对；所有列均为证据，不是骨长判决、阈值验收或自动除名。原始序列号保留，不统一改写成 1/3/5。', '',
        '| 演员 | 采集日期；原始 Seq | ' + ' | '.join(cfg['groups']) + ' |', '|---|---|' + '---:|' * len(cfg['groups'])]
    for entry in actors:
        a = read(entry['result']); cells = []
        for g in a['groups'].values():
            w = g['within_motion_p95_m']; cells.append(f"{mm(g['max_pair_span_m'])} / {mm(g['reference_rms_m']['max'])} / {mm(w['min'])}–{mm(w['max'])}")
        dates = ', '.join(sorted({r['date'] for r in a['records']})); seqs = ','.join(map(str, sorted({r['seq'] for r in a['records']})))
        lines.append(f"| [{a['actor_id']}]({entry['table']['path']}) | {dates}; {seqs} | " + ' | '.join(cells) + ' |')
    (output / 'table.md').write_text('\n'.join(lines) + '\n')
    write_new(output / 'index.json', {'registration': reg, 'actors': actors, 'table': asset(output / 'table.md'),
        'original_actors': len(actors), 'original_records': cfg['expected_records'], 'original_frames': frames,
        'source_admission_changed': False, 'session_models_created': False, 'A_qualified': False, 'k2_0_allowed': False})
    write_new(output / 'preservation.json', {'verified_assets': len(refs), 'unchanged': True, 'elapsed_s': time.monotonic() - start})
