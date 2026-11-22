"""Original 13 objectives on exactly the learned cohort's fixed R/contact inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .common import ROOT, save_json, sha256
from .experiment import load_contacts
from .learned_data import load_record
from .wrench import WrenchSeries


def run_case(record_path, output, manifest):
    from .han_method_pilot import run as prepare_pilot
    from .pilot_recovery import run as original_grid
    from .opensim_io import export_loads, inverse_dynamics
    from .storage import read_text
    import opensim as osim
    osim.Logger.removeFileSink()
    record = load_record(record_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve paired baseline versions')
    output.mkdir(parents=True)
    started = time.monotonic()
    try:
        if len(record['windows']) != 1:
            raise ValueError('This pilot bridge requires one complete registered source interval; do not silently truncate')
        meta = json.loads(Path(record['reference']).with_suffix('.json').read_text())
        model = Path(meta['model'])
        if sha256(model) != meta['model_sha256']:
            raise ValueError('Fixed model changed')
        # Audit identity comes from the source-only registration, not a search
        # over baseline or learned errors.
        cohort = json.loads(Path(manifest).read_text())
        if cohort.get('source_only_selection') is not True:
            raise ValueError('Source-only registered cohort required')
        source = next(r for r in cohort['cases'] if r['source_sha256'] == record['source_sha256'])
        window = record['windows'][0]
        case = output/'case_registration.json'
        base = ROOT/'config/evalkit_x_20261122/han_method_pilot.json'
        save_json(case, dict(base_config_sha256=sha256(base), source_only_case_selection=True,
                  allowed_source_original_ids=[meta['source_original_id']],
                  source_plate_assignments_1based={meta['source_original_id']:dict(zip(['left','right'],[s+1 for s in window['sensors_0based']]))}))
        prepared = output/'prepared'
        native = Path(record_path)/'native_baseline/native/native_sensors.npz'
        prepare_pilot(record['reference'], source['measurement_audit'], native, prepared, case_registration=case, prepare_only=True)
        with np.load(Path(window['path'])/'fixed_inputs.npz') as z:
            times = z['times']
        a = load_contacts(Path(window['path'])/'contacts.npz', times)
        b = load_contacts(prepared/'given_contacts.npz', times)
        for ca, cb in zip(a,b):
            for key in ['active','reference','basis','vertices']:
                if not np.array_equal(getattr(ca,key),getattr(cb,key)):
                    raise ValueError('Paired baseline contact input differs: '+key)
        ga = WrenchSeries.load(Path(window['path'])/'gold.npz')
        gb = WrenchSeries.load(prepared/'measured_foot_wrenches.npz')
        for key in ['times','force','moment','reference','force_valid','moment_valid']:
            if not np.array_equal(getattr(ga,key),getattr(gb,key)):
                raise ValueError('Paired baseline measurement differs: '+key)
        save_json(output/'paired_input_verification.json', dict(reference_sha256=record['reference_sha256'],
                  original_id=record['original_id'], contacts_and_measurements_array_identical=True,
                  source_cohort_sha256=sha256(manifest),
                  model_sha256=meta['model_sha256'], original_13_objectives_weights_and_bandwidth_unchanged=True))
        original_grid(prepared, record['reference'], output/'candidates', active_parameterization=True, prepared_input=True, separable_non_temporal=True)
        gt, gn, gv, _ = read_text((prepared/'gold_id/net_joint_moments.sto').read_text())
        pilot = json.loads((output/'candidates/pilot.json').read_text())
        for result in pilot['results']:
            if result['status'] != 'diagnostic_scored':
                continue
            folder = output/'candidates'/result['id']
            prediction = WrenchSeries.load(folder/'prediction.npz')
            _, loads = export_loads(prediction, folder/'loads')
            ti, names, values = inverse_dynamics(model, Path(record['reference']).parent/'kinematics.mot', loads, folder/'id', [times[0],times[-1]])
            if names != gn or not np.array_equal(np.round(ti,7),np.round(gt,7)) or not np.isfinite(values).all():
                raise ValueError('Original-grid paired ID mismatch')
            labels = [p+'_'+s+'_moment' for s in ['l','r'] for p in ['hip_flexion','knee_angle','ankle_angle']]
            save_json(folder/'id_diagnostic.json',dict(id_finite=True,channels=len(names),
                      HKA_difference_rmse_Nm={name:float(np.sqrt(np.mean((values[:,names.index(name)]-gv[:,names.index(name)])**2))) for name in labels if name in names},
                      accuracy_hard_line=None,original_force_components_removed=True))
        result = dict(status='paired_original13_diagnostic_complete', original_id=record['original_id'], subject=record['subject'],
                      results=pilot['results'], formal_qualification=False, elapsed_s=time.monotonic()-started)
    except Exception as exc:
        result = dict(status='paired_baseline_pipeline_failure_retained',original_id=record['original_id'],subject=record['subject'],
                      error=type(exc).__name__+': '+str(exc),formal_qualification=False,elapsed_s=time.monotonic()-started)
    save_json(output/'case.json',result)
    return result


def run_batch(record_paths, output, manifest, workers=4, wait_for_cv=None):
    if not 1 <= workers <= 6:
        raise ValueError('At most six CPU workers')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    logs = ROOT/'develop_logs/test_runs/20261122_x_v1'/output.name
    logs.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    results = []
    def worker(i,path):
        with (logs/f'{i:02d}.log').open('w') as handle:
            process = subprocess.run([sys.executable,str(ROOT/'python/scripts/evalkit_x_learned.py'),'paired-baseline-case',
                       '--records',str(path),'--output',str(output/f'{i:02d}'),'--manifest',str(manifest)],cwd=logs,env=env,stdout=handle,stderr=subprocess.STDOUT)
        receipt = output/f'{i:02d}/case.json'
        return json.loads(receipt.read_text()) if receipt.exists() else dict(status='baseline_worker_failure_retained',record_path=str(path),exit_code=process.returncode)
    for i,path in enumerate(record_paths[:2]):
        results.append(worker(i,path))
        save_json(output/'index.json',dict(status='timing',results=results,expected=len(record_paths)))
    if wait_for_cv:
        receipt=Path(wait_for_cv)/'index.json'
        while not receipt.exists() or json.loads(receipt.read_text())['status']!='diagnostic_complete':
            time.sleep(10)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,i,path) for i,path in enumerate(record_paths[2:],2)]
        for future in as_completed(futures):
            results.append(future.result())
            save_json(output/'index.json',dict(status='running',results=results,expected=len(record_paths)))
    result=dict(status='paired_baseline_batch_complete',results=results,expected=len(record_paths),formal_groups_passed=0)
    save_json(output/'index.json',result)
    return result
