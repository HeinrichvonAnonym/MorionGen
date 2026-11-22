"""Diagnostic subject-held-out curves; no outer-label method selection or freeze."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .balance_diagnostic import solve
from .bandwidth import common_pair
from .common import ROOT, save_json, sha256
from .experiment import load_contacts
from .learned_data import load_record
from .learned_prior import fit, grid, world_loads
from .scoring import score_record
from .wrench import WrenchSeries


def predict_fixed(model, features, times, rotation, required_force, required_moment, com,
                  contacts, bw, height, configuration, dataset='han'):
    """Reference/model + given contacts + fitted artifact only; no GT argument."""
    if dataset != 'han':
        raise ValueError('Learned control external prediction remains locked until a dedicated verified freeze')
    if configuration not in grid() or model.metadata['ridge'] != configuration['ridge']:
        raise ValueError('Unregistered learned configuration')
    return solve(times, required_force, required_moment, com, contacts, bw, height, 'learned_wrench', configuration['weight'],
                 learned_mean=model.predict(features), learned_whitener=model.whitener, pelvis_rotation=rotation,
                 balance_weight=0. if configuration['mode'] == 'projection_only' else 1.)


def concatenate(series):
    first = series[0]
    fields = ['times', 'force', 'moment', 'reference', 'force_valid', 'moment_valid', 'cop', 'free_moment', 'cop_valid', 'free_valid']
    arrays = {key: np.concatenate([getattr(s, key) for s in series]) if getattr(first, key) is not None else None for key in fields}
    return WrenchSeries(**arrays, contacts=first.contacts, metadata=dict(disjoint_windows_filtered_separately=True)).validate()


def evaluate(model, record, configuration, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rule = json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text())['bandwidth_rule']
    meta = json.loads(Path(record['reference']).with_suffix('.json').read_text())
    references, predictions, contact_masks = [], [], []
    for i, window in enumerate(record['windows']):
        source = Path(window['path'])
        dest = output/f'window_{i:03d}'
        dest.mkdir()
        with np.load(source/'fixed_inputs.npz') as z:
            k = {key:z[key] for key in z.files}
        contacts = load_contacts(source/'contacts.npz', k['times'])
        gold = WrenchSeries.load(source/'gold.npz')
        if configuration['mode'] == 'raw_regression':
            f, m = world_loads(model.predict(k['features']), k['pelvis_rotation'], record['bw_N'], record['height_m'])
            prediction = WrenchSeries(k['times'], f, m, np.stack([c.reference for c in contacts], axis=1),
                         np.ones((len(f), 2), bool), np.ones((len(f), 2), bool), gold.contacts,
                         dict(candidate='unconstrained_raw_ridge_ablation', not_contact_feasible_candidate=True)).validate()
        else:
            prediction, rf, rm = predict_fixed(model, k['features'], k['times'], k['pelvis_rotation'], k['required_force'],
                   k['required_moment'], k['com'], contacts, record['bw_N'], record['height_m'], configuration)
            save_json(dest/'balance.json', dict(force_residual_rmse_bw=float(np.sqrt(np.mean(np.sum(rf**2, axis=1)))/record['bw_N']),
                                               moment_residual_rmse_bwh=float(np.sqrt(np.mean(np.sum(rm**2, axis=1)))/(record['bw_N']*record['height_m']))))
        prediction.save(dest/'prediction.npz')
        from .opensim_io import export_loads, inverse_dynamics
        from .storage import read_text
        import opensim as osim
        osim.Logger.removeFileSink()
        _, loads = export_loads(prediction, dest/'loads')
        ti, names, values = inverse_dynamics(meta['model'], Path(record['reference']).parent/'kinematics.mot', loads,
                                             dest/'id', [k['times'][0], k['times'][-1]])
        gt, gn, gv, _ = read_text((source/'gold_id/net_joint_moments.sto').read_text())
        if names != gn or not np.array_equal(np.round(ti, 7), np.round(gt, 7)) or not np.isfinite(values).all():
            raise ValueError('Predicted/measured ID clock/channel/finiteness mismatch')
        labels = [p+'_'+s+'_moment' for s in ['l','r'] for p in ['hip_flexion','knee_angle','ankle_angle']]
        save_json(dest/'id_diagnostic.json', dict(id_finite=True, channels=len(names),
                  HKA_difference_rmse_Nm={name:float(np.sqrt(np.mean((values[:,names.index(name)]-gv[:,names.index(name)])**2))) for name in labels if name in names},
                  accuracy_hard_line=None, original_force_components_removed=True))
        r, p = common_pair(gold, prediction, rule, record['bw_N'], gold.times)
        references.append(r)
        predictions.append(p)
        nearest = np.minimum(np.rint((gold.times-k['times'][0])*250).astype(int), len(k['times'])-1)
        contact_masks.append(np.stack([c.active[nearest] for c in contacts], axis=1))
    reference, prediction = concatenate(references), concatenate(predictions)
    loaded = np.stack([reference.force[:, c]@np.array([0., 1., 0.]) >= .05*record['bw_N'] for c in range(2)], axis=1)
    scores = score_record(reference, prediction, dict(window=np.ones(len(reference.times), bool),
                          contact=np.concatenate(contact_masks), loaded=loaded, events=[]), record['bw_N'], record['height_m'])
    result = dict(configuration, original_id=record['original_id'], subject=record['subject'], action=record['action'],
                  status='diagnostic_scored', metrics=scores['metrics'], failures=scores['failures'],
                  continuous_metrics_pass=all(m['status'] != 'failed' for m in scores['metrics']),
                  formal_record_pass=None, missing_events_not_waived=True, complete_event_qualification=False)
    save_json(output/'score.json', result)
    return result


def diagnostic_fold(record_paths, output, subject):
    records = [load_record(p) for p in record_paths]
    training = [r for r in records if r['subject'] != subject]
    testing = [r for r in records if r['subject'] == subject]
    if not testing or not training:
        raise ValueError('Nonempty training and held-out subject required')
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    tick = time.monotonic()
    for ridge in [.01, .1, 1.]:
        model = fit(training, ridge, forbidden_subjects=[subject])
        model.save(folder/f'model_{ridge:g}.npz')
        configurations = [dict(id=f'raw_{ridge:g}', mode='raw_regression', ridge=ridge, weight=0.)]+[c for c in grid() if c['ridge'] == ridge]
        for configuration in configurations:
            for record in testing:
                dest = folder/configuration['id']/record['original_id'].replace(':', '__')
                try:
                    result = evaluate(model, record, configuration, dest)
                except Exception as exc:
                    result = dict(configuration, original_id=record['original_id'], subject=subject, action=record['action'],
                                  status='pipeline_failure_retained', error=type(exc).__name__+': '+str(exc), formal_record_pass=None)
                    save_json(dest/'failure.json', result)
                results.append(result)
                save_json(folder/'index.json', dict(status='running', results=results, expected=len(testing)*15,
                          formal_groups_passed=0, method_selected=False, full_Han_CV_complete=False,
                          elapsed_s=time.monotonic()-tick))
    result = dict(status='diagnostic_fold_complete', results=results, expected=len(testing)*15, elapsed_s=time.monotonic()-tick)
    save_json(folder/'index.json', result)
    return result


def diagnostic_loso(record_paths, output, expected_subjects, workers=4):
    """All registered curves on held-out subjects; never pick a method on them."""
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve subject-CV feedback')
    output.mkdir(parents=True)
    records = [load_record(p) for p in record_paths]
    subjects = sorted({r['subject'] for r in records})
    if subjects != sorted(expected_subjects):
        raise ValueError('Do not silently substitute partial subjects for registered CV cohort')
    if not 1 <= workers <= 6:
        raise ValueError('At most six CPU workers')
    save_json(output/'registration.json', dict(status='diagnostic_LOSO_not_full_Han_CV', subjects=subjects,
        records=[dict(original_id=r['original_id'], reference_sha256=r['reference_sha256'], training_record_sha256=r['array_sha256']) for r in records],
        candidates=grid(), original_13_retained=True, nested_inner_selection_performed=False,
        outer_feedback_must_be_retained=True, formal_qualification=False,
        config_sha256=sha256(ROOT/'config/evalkit_x_20261122/learned_prior_v1.json')))
    results = []
    tick = time.monotonic()
    logs = ROOT/'develop_logs/test_runs/20261122_x_v1'/output.name
    logs.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MORIONGEN_DATA_ROOT=str(output.parents[1]), PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    def worker(subject):
        with (logs/(subject+'.log')).open('w') as handle:
            process = subprocess.run([sys.executable,str(ROOT/'python/scripts/evalkit_x_learned.py'),'diagnostic-fold',
                '--subject',subject,'--output',str(output/subject),'--records',*map(str,record_paths)], cwd=logs,env=env,stdout=handle,stderr=subprocess.STDOUT)
        receipt = output/subject/'index.json'
        if process.returncode or not receipt.exists():
            partial = json.loads(receipt.read_text())['results'] if receipt.exists() else []
            seen = {(r['id'],r['original_id']) for r in partial}
            configs = [dict(id=f'raw_{ridge:g}',mode='raw_regression',ridge=ridge,weight=0.) for ridge in [.01,.1,1.]]+grid()
            for record in [r for r in records if r['subject']==subject]:
                for c in configs:
                    if (c['id'],record['original_id']) not in seen:
                        partial.append(dict(c,subject=subject,original_id=record['original_id'],action=record['action'],status='worker_failure_retained',exit_code=process.returncode,formal_record_pass=None))
            return partial
        return json.loads(receipt.read_text())['results']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, subject) for subject in subjects]
        for future in as_completed(futures):
            results.extend(future.result())
            save_json(output/'index.json', dict(status='running', results=results, expected=len(records)*15,
                          formal_groups_passed=0, method_selected=False, full_Han_CV_complete=False,workers=workers,
                          elapsed_s=time.monotonic()-tick))
    result = dict(status='diagnostic_complete', results=results, expected=len(records)*15, formal_groups_passed=0,
                  method_selected=False, full_Han_CV_complete=False, nested_selection_complete=False, elapsed_s=time.monotonic()-tick)
    save_json(output/'index.json', result)
    return result
