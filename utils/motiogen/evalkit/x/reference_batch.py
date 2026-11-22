"""Isolated reference reconstruction workers with a complete retained worklist."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT,data_root,save_json,sha256,stamp


def run(manifest,output,workers=3,external_root=None):
    external_root=data_root(external_root)
    manifest,output=map(Path,(manifest,output));registration=json.loads(manifest.read_text())
    if registration.get('selection_uses_X_error') is not False:raise ValueError('Register source-only worklist before running')
    rows=registration['cases']
    if any(r.get('root_policy')=='optical_cluster' for r in rows):
        if registration.get('reference_policy_sha256')!=sha256(ROOT/'config/evalkit_x_20261122/reference_optical_root.json'):raise ValueError('Optical-root policy changed after worklist registration')
    if not rows or len({r['source_original_id'] for r in rows})!=len(rows) or not 1<=workers<=6:raise ValueError('Unique original records and at most six workers required')
    if output.exists():raise FileExistsError('Preserve prior reference batch failures and receipts')
    output.mkdir(parents=True);logs=ROOT/'develop_logs/test_runs/20261122_x_v1'/output.name
    logs.mkdir(parents=True,exist_ok=False);results={};tick=time.monotonic()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def verify_implementation():
        for path,expected in registration.get('execution_files_sha256',{}).items():
            if sha256(ROOT/path)!=expected:raise ValueError('Registered implementation changed: '+path)
    def worker(index,row):
        started=time.monotonic();dest=output/f'{index:04d}';dest.mkdir();status=dict(row,index=index,output=str(dest))
        try:
            if sha256(row['source'])!=row['source_sha256'] or sha256(Path(row['calibration'])/'calibration.json')!=row['calibration_receipt_sha256']:raise ValueError('Registered reference source/calibration changed')
            commands=[('fit-reference',['--calibration',row['calibration'],'--source-c3d',row['source'],'--output',str(dest/'ik'),'--root-policy',row.get('root_policy','free')]),
                ('process-reference',['--reference-ik',str(dest/'ik'),'--output',str(dest/'processed')]),
                ('native-total-baseline',['--reference',str(dest/'processed/reference_kinematics.npz'),'--output',str(dest/'native_baseline')])]
            for stage,arguments in commands:
                verify_implementation()
                with (logs/f'{index:04d}_{stage}.log').open('w') as handle:
                    result=subprocess.run([sys.executable,str(ROOT/'python/scripts/evalkit_x.py'),'--data-root',str(external_root),stage,*arguments],cwd=logs,env=env,stdout=handle,stderr=subprocess.STDOUT)
                if result.returncode:
                    status.update(status='reference_pipeline_failure',failure_stage=stage,exit_code=result.returncode);break
            else:
                meta=json.loads((dest/'ik/reference.json').read_text());baseline=json.loads((dest/'native_baseline/native_total_baseline.json').read_text())
                status.update(status='reference_diagnostic_complete_not_qualified',frames=meta['frames'],body_marker_rms_m=meta['body_marker_rms_m'],
                    head_marker_rms_m=meta['head_in_torso_marker_rms_m'],force_closure_rms_bw=baseline['force_closure_vector_rms_bw'])
                status['reference_elapsed_s']=time.monotonic()-started
                if row.get('han_diagnostic'):
                    spec=row['han_diagnostic'];reference=str(dest/'processed/reference_kinematics.npz')
                    if sha256(spec['measurement_audit'])!=spec['measurement_audit_sha256']:raise ValueError('Registered diagnostic source geometry audit changed')
                    geometry=dest/'sole_geometry';method=dest/'method';diagnostics=dest/'method_diagnostics'
                    arguments=['--reference',reference,'--measurement-audit',spec['measurement_audit'],'--native',str(dest/'native_baseline/native/native_sensors.npz'),
                        '--output',str(method),'--sole-regions',str(geometry/'sole_regions.npz')]
                    if spec.get('case_registration'):arguments+=['--case-registration',spec['case_registration']]
                    after=[('build-sole-regions',['--reference',reference,'--output',str(geometry)]),('han-method-pilot',arguments),
                        ('audit-contact-model',['--pilot',str(method),'--reference',reference,'--output',str(dest/'contact_model_audit')]),
                        ('han-method-diagnostics',['--pilot',str(method),'--reference',reference,'--output',str(diagnostics),'--review',spec['review']])]
                    status['method_diagnostic']='running'
                    save_json(dest/'case.json',status)
                    for stage,arguments in after:
                        verify_implementation()
                        with (logs/f'{index:04d}_{stage}.log').open('w') as handle:
                            result=subprocess.run([sys.executable,str(ROOT/'python/scripts/evalkit_x.py'),'--data-root',str(external_root),stage,*arguments],cwd=logs,env=env,stdout=handle,stderr=subprocess.STDOUT)
                        if result.returncode:
                            status.update(method_diagnostic='pipeline_failure_retained',method_failure_stage=stage,method_exit_code=result.returncode);break
                    else:status.update(method_diagnostic='complete_no_selection',method_output=str(method),review=spec['review'])
        except Exception as exc:
            if status.get('status')=='reference_diagnostic_complete_not_qualified':
                status.update(method_diagnostic='pipeline_failure_retained',method_error=type(exc).__name__+': '+str(exc))
            else:status.update(status='reference_pipeline_failure',error=type(exc).__name__+': '+str(exc))
        status['elapsed_s']=time.monotonic()-started;save_json(dest/'case.json',status);return status
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(worker,i,row):i for i,row in enumerate(rows)}
        for future in as_completed(tasks):
            result=future.result();results[result['index']]=result
            save_json(output/'index.json',dict(status='reference_batch_running' if len(results)<len(rows) else 'reference_batch_complete',
                time=stamp(),registered_originals=len(rows),completed=len(results),workers=workers,manifest_sha256=sha256(manifest),
                results=[results[i] for i in sorted(results)],uncompleted_original_ids=[r['source_original_id'] for i,r in enumerate(rows) if i not in results],
                failures_retained=True,formal_acceptance=False,elapsed_s=time.monotonic()-tick))
            print(json.dumps(result),flush=True)
    return dict(completed=len(results),failures=sum(r['status']=='reference_pipeline_failure' for r in results.values()))
