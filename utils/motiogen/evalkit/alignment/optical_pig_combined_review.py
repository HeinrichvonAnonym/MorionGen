"""One registered causal+budget combination, paired on old/new frozen masks."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from pathlib import Path
import json
import multiprocessing
import shutil
import subprocess
import time

import numpy as np

from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read, progress
from .optical_pig_review import evaluate, summarize, short_name
from .optical_pig_review_report import load_states, paired_mask_metrics, transitions, trace_case


def failure_cohort(stop, causal60, combined):
    if stop.shape != causal60.shape or stop.shape != combined.shape:
        raise ValueError('Failure-cohort frame identities differ')
    cohort = (stop > 0) & (causal60 <= 0)
    return {'cohort_size': int(cohort.sum()), 'resolved': int((cohort & (combined > 0)).sum()),
            'remaining': int((cohort & (combined <= 0)).sum())}


def causal_audit(z, age_limit, block_frames):
    t = z['time']; ix = np.arange(len(t)); source = z['initial_analytic_source']; valid = source >= 0
    if np.any(source > ix[:, None]): raise ValueError('Future analytic frame used')
    age = t[:, None] - t[np.maximum(source, 0)]
    history = z['initial_history_source']; good = history >= 0
    ha = t[good] - t[history[good]]
    if np.any(history[good] // block_frames >= ix[good] // block_frames):
        raise ValueError('History was not from a completed earlier block')
    if np.any(ha > age_limit) or np.any(age[valid] > age_limit): raise ValueError('History age exceeded')
    if np.any(z['solver_status'][history[good]] <= 0): raise ValueError('Failed history state used')
    return {'frames': len(t), 'history_frames': int(good.sum()), 'fallback_frames': int((~good).sum()),
            'history_max_age_s': float(ha.max()) if len(ha) else None,
            'analytic_max_age_s': float(age[valid].max()) if valid.any() else None, 'future_frame_uses': 0}


def run(config, output, root):
    from osim_alignment import environment
    cfg = json.loads(config.read_text()); output.mkdir(parents=True, exist_ok=False)
    if cfg['actor'] != 'andy/2274': raise ValueError('Only 2274 IK is authorized')
    previous_ref = asset(root / cfg['previous_solver_index']); previous = read(previous_ref)
    prior = read(previous['registration']); summaries = {a['arm']: read(a['summary']) for a in previous['arms']}
    original = read(asset(root / cfg['frozen_run'] / 'index.json')); actor = read(original['actors'][0]['result'])
    rows = [r for r in actor['records'] if r['role'] != 'calibration']
    mask_ref = asset(root / cfg['source_mask_index']); mask = read(mask_ref)
    masks = {r['member']: r['result'] for r in mask['records'] if r['role'] != 'calibration'}
    if set(masks) != {r['member'] for r in rows}: raise ValueError('Mask motion roster differs')
    known = deepcopy(prior['review_config']['known_cases']); cohort_rows = []; count = 0
    for base in summaries['stop_fix']['motions']:
        causal = next(r for r in summaries['causal_init']['motions'] if r['motion'] == base['motion'])
        bz, cz = load_states(base), load_states(causal)
        if not np.array_equal(bz['time'], cz['time']): raise ValueError('Prior cohort clock mismatch')
        frames = np.flatnonzero((bz['solver_status'] > 0) & (cz['solver_status'] <= 0)).tolist()
        count += len(frames); known[base['motion']] = sorted(set(known.get(base['motion'], []) + frames))
        cohort_rows.append({'motion': base['motion'], 'frames_zero_based': frames, 'stop_fix': base['states'], 'causal60': causal['states']})
    if count != cfg['expected_causal_60_new_failures']: raise ValueError('Registered 108-frame cohort changed')
    frozen = list(prior['identities']) + [previous_ref, previous['registration'], mask_ref, mask['registration']]
    frozen += [a['summary'] for a in previous['arms']]
    for s in summaries.values():
        frozen.extend(r['states'] for r in s['motions'])
    frozen += list(masks.values()) + [read(r)['mask'] for r in masks.values()]
    code = [config, Path(__file__), root / 'python/scripts/osim_optical_pig_combined_review.py',
            root / 'utils/motiogen/evalkit/alignment/optical_pig_review_report.py']
    frozen += [asset(p) for p in code]
    for p in code:
        dest = output / 'implementation' / p.relative_to(root); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    for ref in frozen: verify_asset(ref)
    env = environment(); review = {**cfg, 'known_cases': known}
    common = {'final_gradient_check': True, 'causal_history': True, 'max_iterations': cfg['max_iterations']}
    arms = [{**common, 'name': 'causal120_old_mask', 'factor': 'bounded causal initialization plus 120 iterations, unchanged old quality mask'},
            {**common, 'name': 'causal120_source_mask', 'factor': 'same causal120 policy, only fit mask changes; dynamic causal fitted history follows that mask'}]
    reg = write_new(output / 'registration.json', {'review_config': review, 'frozen_config': prior['frozen_config'],
        'calibration': prior['calibration'], 'ROM_contract': prior['ROM_contract'], 'logging_error_m': prior['logging_error_m'],
        'identities': frozen, 'environment': env, 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'previous_solver': previous_ref, 'mask_index': mask_ref, 'arms': arms, 'forced_108_frame_cohort': cohort_rows,
        'model_recalibrated': False, 'A_qualified': False, 'k2_0_allowed': False})
    start = time.monotonic(); results = []
    try:
        for ai, arm in enumerate(arms):
            folder = output / arm['name']; folder.mkdir(); begin = time.monotonic(); refs = []
            with ProcessPoolExecutor(max_workers=cfg['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
                pending = {pool.submit(evaluate, row, reg, arm, folder / short_name(row['member']), masks[row['member']] if ai else None): row for row in rows}
                while pending:
                    ready, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for f in ready:
                        pending.pop(f)
                        try: refs.append(f.result())
                        except BaseException:
                            for future in pending: future.cancel()
                            for worker in list(pool._processes.values()): worker.terminate()
                            raise
                    progress(output / 'progress.json', {'state': 'running', 'arm': arm['name'], 'completed_motions': len(refs),
                        'total_motions': len(rows), 'elapsed_s': time.monotonic() - start})
            summary = summarize(sorted(refs, key=lambda r: read(r)['member']), prior['calibration'])
            summary.update(arm=arm, wall_elapsed_s=time.monotonic() - begin, k2_0_allowed=False)
            if summary['frames'] != cfg['expected_frames'] or summary['old_observations'] != cfg['expected_observations']:
                raise ValueError('Full old denominator changed')
            expected = cfg['expected_new_retained_observations'] if ai else cfg['expected_observations']
            if summary['fit_observations'] != expected: raise ValueError('Fit denominator differs')
            results.append({'arm': arm['name'], 'summary': write_new(folder / 'summary.json', summary)})
            for ref in frozen: verify_asset(ref)
        if env != environment(): raise ValueError('Environment changed during experiment')
        write_new(output / 'index.json', {'registration': reg, 'arms': results, 'model': previous['model'],
            'A_qualified': False, 'K_allowed': False, 'k2_0_allowed': False})
        write_new(output / 'preservation.json', {'identities_verified': len(frozen), 'unchanged': True, 'model': previous['model']})
        progress(output / 'progress.json', {'state': 'completed', 'elapsed_s': time.monotonic() - start})
    except BaseException as exc:
        progress(output / 'progress.json', {'state': 'failed', 'error': repr(exc), 'elapsed_s': time.monotonic() - start}); raise


def compare(index_path, output):
    output.mkdir(parents=True, exist_ok=False)
    index_ref = asset(index_path); index = read(index_ref); reg = read(index['registration']); cfg = reg['review_config']
    previous = read(reg['previous_solver']); prior = {a['arm']: read(a['summary']) for a in previous['arms']}
    new = {a['arm']: read(a['summary']) for a in index['arms']}; summaries = {**prior, **new}
    names = list(summaries); ledger = []; changed = []; audit = {}; cases = {}; arrays = {n: [] for n in names}
    old_errors = []; new_errors = []; old_masks = []; new_masks = []; regions = {}; pair_motions = {}; cohort = []
    for base in prior['stop_fix']['motions']:
        motion = base['motion']; rows = {n: next(r for r in s['motions'] if r['motion'] == motion) for n, s in summaries.items()}
        states = {n: load_states(r) for n, r in rows.items()}; b = states['stop_fix']
        for n, z in states.items():
            if not np.array_equal(z['time'], b['time']) or not np.array_equal(z['old_mask'], b['old_mask']):
                raise ValueError('Paired frame/old observation identities changed')
            if n != 'causal120_source_mask' and not np.array_equal(z['fit_mask'], b['old_mask']):
                raise ValueError('Old-mask arm removed observations')
            arrays[n].append(z['solver_status'])
            if n.startswith('causal120'):
                audit.setdefault(n, {})[motion] = causal_audit(z, cfg['history_max_age_s'], cfg['causal_block_frames'])
                for c in rows[n]['cases']:
                    key = f"{motion}/{c['frame_zero_based']}"
                    cases.setdefault(key, {})[n] = {'case': c, 'trace': trace_case(rows[n], c['frame_zero_based'])}
        old, masked = states['causal120_old_mask'], states['causal120_source_mask']
        # Initial analytic fallback is deliberately held at the old-mask inputs.
        if not np.array_equal(old['initial_analytic_source'], masked['initial_analytic_source']):
            raise ValueError('Mask comparison changed analytic fallback policy')
        before, after = old['old_mask_marker_residual_m'], masked['old_mask_marker_residual_m']
        om, nm = old['old_mask'], masked['fit_mask']
        pair_motions[motion] = paired_mask_metrics(before, after, om, nm)
        old_errors.append(before); new_errors.append(after); old_masks.append(om); new_masks.append(nm)
        packet = {'time': b['time'], 'frame_zero_based': np.arange(len(b['time']))}
        for n, z in states.items():
            packet[n + '__status'] = z['solver_status']; packet[n + '__iterations'] = z['solver_iterations']
            packet[n + '__old_max_m'] = np.nanmax(z['old_mask_marker_residual_m'], axis=1)
        np.savez_compressed(output / (motion + '_frame_ledger.npz'), **packet)
        ledger.append({'motion': motion, 'frames': len(b['time']), 'ledger': asset(output / (motion + '_frame_ledger.npz'))})
        ix = np.flatnonzero((b['solver_status'] > 0) & (states['causal_init']['solver_status'] <= 0))
        for i in ix:
            cohort.append({'motion': motion, 'frame_zero_based': int(i),
                'states': {n: {'status': int(z['solver_status'][i]), 'iterations': int(z['solver_iterations'][i]),
                              'old_max_m': float(np.nanmax(z['old_mask_marker_residual_m'][i]))} for n, z in states.items()}})
        for n in ('causal120_old_mask', 'causal120_source_mask'):
            for reference in ('stop_fix', 'causal_init', 'budget_120', 'causal120_old_mask'):
                if n == reference: continue
                bs, ns = states[reference]['solver_status'], states[n]['solver_status']
                for i in np.flatnonzero((bs > 0) != (ns > 0)):
                    changed.append({'motion': motion, 'frame_zero_based': int(i), 'reference': reference, 'arm': n,
                                    'before': int(bs[i]), 'after': int(ns[i])})
    all_status = {n: np.concatenate(v) for n, v in arrays.items()}
    before, after, om, nm = map(np.concatenate, (old_errors, new_errors, old_masks, new_masks))
    paired = paired_mask_metrics(before, after, om, nm)
    cal = read(reg['calibration']); markers = list(cal['attachments'])
    for body in cal['geometry']['names']:
        js = [i for i, n in enumerate(markers) if cal['attachments'][n]['body'] == body]
        regions[body] = paired_mask_metrics(before[:, js], after[:, js], om[:, js], nm[:, js])
    if len(cohort) != cfg['expected_causal_60_new_failures']: raise ValueError('Cohort lost frames')
    controls = {n: {'failed_frames': s['failed_frames'], 'frames': s['frames'], 'observations': s['fit_observations'],
                   'old_observations': s['old_observations'], 'wall_elapsed_s': s['wall_elapsed_s'],
                   'errors': s['fit_errors'], 'old_mask_errors': s['old_mask_errors'], 'converged_errors': s['converged_fit_errors'],
                   'regions': s['regions'], 'transitions_vs_stop_fix': transitions(all_status['stop_fix'], all_status[n])}
                for n, s in summaries.items()}
    result = {'schema': 'andy-pig-combined-closure-comparison-v1', 'input': index_ref, 'previous_solver': reg['previous_solver'],
              'model': index['model'], 'controls': controls,
              'cohort_108': {n: failure_cohort(all_status['stop_fix'], all_status['causal_init'], all_status[n])
                             for n in ('causal120_old_mask', 'causal120_source_mask')},
              'combined_transitions_vs_causal60': transitions(all_status['causal_init'], all_status['causal120_old_mask']),
              'mask_transitions_vs_combined_old': transitions(all_status['causal120_old_mask'], all_status['causal120_source_mask']),
              'mask_paired_errors': paired, 'mask_paired_regions': regions, 'mask_paired_motions': pair_motions,
              'causal_initialization_audit': audit, 'frames': len(before), 'A_qualified': False, 'k2_0_allowed': False,
              'engineering_threshold': None, 'dynamic_history_held_to_same_policy_not_same_fitted_states': True}
    result_ref = write_new(output / 'comparison.json', result)
    write_new(output / 'index.json', {'comparison': result_ref, 'frame_ledgers': ledger,
        'failure_transitions': write_new(output / 'failure_transitions.json', changed),
        'cohort_108': write_new(output / 'cohort_108.json', cohort),
        'case_traces': write_new(output / 'case_traces.json', cases), 'A_qualified': False, 'k2_0_allowed': False})
