"""Source-only cohort registration and isolated approved reference construction."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import ROOT, save_json, sha256, stamp

CONFIG = ROOT/'config/evalkit_x_20261122/learned_prior_v1.json'


def register(output_root, destination):
    o, destination = Path(output_root), Path(destination)
    if destination.exists():
        raise FileExistsError('Preserve source-only registrations')
    inventory = json.loads((o/'inventory_han_raw_v2.json').read_text())['inventory']
    audits = {r['source_file']: r for r in json.loads((o/'han_measurement_v1/index.json').read_text())['results']}
    calibrations = {r['subject']: r for r in json.loads((o/'reference_ik_v4/subject_calibrations.json').read_text())['calibrations']}
    previous = json.loads((o/'reference_optical_root_batch_v12/index.json').read_text())['results']
    previous = {r['source_sha256']: str(Path(r['output'])/'ik') for r in previous if (Path(r['output'])/'ik/reference.json').exists()}
    raw = o.parents[1]/'datasets/groundlink_v1/raw'
    cases, absent = [], []
    for action in ['squat', 'idling', 'walk', 'balletsmalljump', 'treearms']:
        for subject in sorted(calibrations):
            rows = [r for r in inventory if r['subject'] == subject and r['action'] == action]
            if not rows:
                absent.append(dict(subject=subject, action=action, status='source_action_absent_from_inventory'))
                continue
            # Collapse only independently verified export aliases, then prefer
            # the longest export of the chosen original. No fit/GT score read.
            original = min({r['original_id'] for r in rows}, key=lambda i: min(r['source_sha256'] for r in rows if r['original_id'] == i))
            row = max([r for r in rows if r['original_id'] == original], key=lambda r: (audits[r['source_file']]['frames'], r['source_sha256']))
            audit = audits[row['source_file']]
            calibration = calibrations[subject]['calibration']
            source = raw/row['source_file']
            if sha256(source) != row['source_sha256']:
                raise ValueError('Source inventory hash mismatch')
            reuse = previous.get(row['source_sha256'])
            if reuse and json.loads((Path(reuse)/'reference.json').read_text())['calibration'] != calibration:
                reuse = None
            cases.append(dict(row, source=str(source), measurement_audit=audit['audit'],
                              measurement_audit_sha256=sha256(audit['audit']), calibration=calibration,
                              calibration_sha256=sha256(Path(calibration)/'calibration.json'), reuse_raw_ik=reuse,
                              pilot=action == 'squat'))
    result = dict(version='learned-source-cohort-v1', time=stamp(), config_sha256=sha256(CONFIG),
                  source_only_selection=True, source_original_denominator=388,
                  selection='minimum source hash original within subject/action; longest identity-verified export',
                  source_inventory_sha256=sha256(o/'inventory_han_raw_v2.json'), cases=cases, absent_slots=absent,
                  reference_qualification=False, formal_acceptance=False)
    save_json(destination, result)
    return result


def reference_case(row, output):
    from .reference_optical_root import fit
    from .reference_temporal import run
    from .reference_chart import export
    from .reference_processing import process
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve reference attempts')
    output.mkdir(parents=True)
    start = time.monotonic()
    status = dict(row, output=str(output), status='reference_running')
    try:
        if sha256(row['source']) != row['source_sha256'] or sha256(Path(row['calibration'])/'calibration.json') != row['calibration_sha256']:
            raise ValueError('Registered source/calibration changed')
        raw = Path(row['reuse_raw_ik']) if row['reuse_raw_ik'] else output/'raw'
        if row['reuse_raw_ik'] and row.get('optical_identity'):
            reused=json.loads((raw/'reference.json').read_text())
            if reused.get('marker_identity_correction',{}).get('sha256')!=row['optical_identity_sha256']:
                raise ValueError('Cannot reuse an IK seed with a different source marker identity')
        if not row['reuse_raw_ik']:
            if row.get('optical_identity') and sha256(row['optical_identity'])!=row['optical_identity_sha256']:
                raise ValueError('Registered source marker identity receipt changed')
            fit(row['calibration'], row['source'], raw, marker_identity=row.get('optical_identity'))
        warm = None
        for attempt in range(3):
            dest = output/f'temporal_{attempt}'
            meta = run(raw, dest, config_path=ROOT/'config/evalkit_x_20261122/reference_temporal_v2_direct.json', warm_start=warm)
            if meta['optimizer_success']:
                break
            warm = dest
        else:
            raise RuntimeError('All three same-objective reference passes nonconverged; retained')
        export(dest, output/'chart')
        process(output/'chart', output/'processed')
        status.update(status='reference_diagnostic_complete_not_qualified', reference=str(output/'processed/reference_kinematics.npz'), attempts=attempt+1)
    except Exception as exc:
        status.update(status='reference_pipeline_failure', error=type(exc).__name__+': '+str(exc))
    status['elapsed_s'] = time.monotonic()-start
    save_json(output/'case.json', status)
    return status


def reference_batch(manifest, output, pilot=True, workers=4):
    if not 1 <= workers <= 6:
        raise ValueError('At most six workers')
    manifest, output = Path(manifest), Path(output)
    registration = json.loads(manifest.read_text())
    if registration['config_sha256'] != sha256(CONFIG):
        raise ValueError('Learning registration changed')
    rows = [r for r in registration['cases'] if r['pilot'] or not pilot]
    if output.exists():
        raise FileExistsError('Preserve batches')
    output.mkdir(parents=True)
    logs = ROOT/'develop_logs/test_runs/20261122_x_v1'/output.name
    logs.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MORIONGEN_DATA_ROOT=str(output.parents[1]), PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    results = []
    def worker(i, row):
        request = output/f'request_{i:02d}.json'
        save_json(request, row)
        with (logs/f'{i:02d}.log').open('w') as handle:
            completed = subprocess.run([sys.executable, str(ROOT/'python/scripts/evalkit_x_learned.py'), 'reference-case', '--request', str(request), '--output', str(output/f'{i:02d}')], cwd=logs, env=env, stdout=handle, stderr=subprocess.STDOUT)
        receipt = output/f'{i:02d}/case.json'
        return json.loads(receipt.read_text()) if receipt.exists() else dict(row, status='worker_failure', exit_code=completed.returncode)
    # Two timing cases first; batches are scheduled only after measured timings.
    for i, row in enumerate(rows[:2]):
        results.append(worker(i, row))
        save_json(output/'index.json', dict(status='timing', results=results, expected=len(rows), formal_acceptance=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i, row) for i, row in enumerate(rows[2:], 2)]
        for future in as_completed(futures):
            results.append(future.result())
            save_json(output/'index.json', dict(status='running', results=results, expected=len(rows), formal_acceptance=False))
    result = dict(status='complete', results=results, expected=len(rows), formal_acceptance=False, manifest_sha256=sha256(manifest))
    save_json(output/'index.json', result)
    return result
