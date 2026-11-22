#!/usr/bin/env python3
"""Registered optical temporal reference variants; retained failures and source identities."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root,save_json,sha256,stamp


def run(manifest,output,root,workers):
    if not 1<=workers<=6:raise ValueError('At most six CPU workers')
    registration=json.loads(manifest.read_text());rows=registration['cases']
    if output.exists():raise FileExistsError('Preserve prior temporal batches')
    output.mkdir(parents=True);logs=ROOT/'develop_logs/test_runs/20261122_x_v1'/output.name;logs.mkdir(exist_ok=False);tick=time.monotonic()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def one(index,row):
        dest=output/f'{index:04d}';status=dict(row,index=index,output=str(dest))
        try:
            if sha256(Path(row['input_ik'])/'reference.json')!=row['input_receipt_sha256']:raise ValueError('Registered optical input changed')
            for name,expected in registration['execution_files_sha256'].items():
                if sha256(ROOT/name)!=expected:raise ValueError('Registered implementation changed: '+name)
            args=[sys.executable,str(ROOT/'python/scripts/evalkit_x_temporal_reference.py'),'--data-root',str(root),'--input-ik',row['input_ik'],'--output',str(dest),'--initialization',row['initialization'],'--config',registration['config']]
            if row.get('first')is not None:args+=['--first',str(row['first'])]
            if row.get('last')is not None:args+=['--last',str(row['last'])]
            if row.get('warm_start'):args+=['--warm-start',row['warm_start']]
            with (logs/f'{index:04d}.log').open('w')as log:p=subprocess.run(args,cwd=logs,env=env,stdout=log,stderr=subprocess.STDOUT)
            if p.returncode:status.update(status='reference_pipeline_failure',exit_code=p.returncode)
            else:
                d=json.loads((dest/'reference.json').read_text());status.update(status='temporal_reference_diagnostic_complete_not_qualified',**{k:d[k]for k in ['frames','elapsed_s','body_marker_rms_m','head_in_torso_marker_rms_m','maximum_all_body_rotation_step_rad','optimizer_success','nfev','optimality','final_costs']})
        except Exception as exc:status.update(status='reference_pipeline_failure',error=type(exc).__name__+': '+str(exc))
        return status
    done=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        for future in as_completed([pool.submit(one,i,row)for i,row in enumerate(rows)]):
            done.append(future.result());save_json(output/'index.json',dict(time=stamp(),completed_variants=len(done),registered_variants=len(rows),original_records=len({r['original_id']for r in rows}),workers=workers,results=sorted(done,key=lambda r:r['index']),formal_qualification=False,failures_retained=True,elapsed_s=time.monotonic()-tick));print(json.dumps(done[-1]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();root=data_root(a.data_root);out=Path(a.output).resolve()
    if not out.is_relative_to(root):raise ValueError('Keep temporal reference arrays on external volume')
    run(Path(a.manifest),out,root,a.workers)
