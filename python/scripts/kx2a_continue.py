"""Ordered post-S6 stages; stop on failed gates, never select replacement trials."""
import argparse
import subprocess
import sys
import time
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,read,write
from motiogen.evalkit.alignment.core.kx1_freeze import verify_manifest
from kx1_freeze import reader,git_bytes


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--s6-receipt',default='s6_execution.json');ap.add_argument('--authorized-route-exception',action='store_true');args=ap.parse_args()
    if args.s6_receipt not in ('s6_execution.json','s6_execution_importfix.json'):raise ValueError('S6_receipt_scope')
    while not (OUT/args.s6_receipt).exists():time.sleep(5)
    if not read(OUT/args.s6_receipt)['all_complete']:raise SystemExit('S6 execution incomplete; no automatic scientific retry')
    proof=verify_manifest(read(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json'),reader,git_bytes)
    write(OUT/'protocol'/('pre_K2_exception_frozen_verification.json' if args.authorized_route_exception else 'pre_K2_frozen_verification.json'),proof)
    stages=[('panel','kx2a_panel.py',[]),('exports','kx2a_export.py',[]),('D_only_plan','kx2a_k2.py',['prepare']),
        ('fits','kx2a_k2.py',['fit_all']),('evaluation','kx2a_k2.py',['evaluate_all']),('science_summary','kx2a_summary.py',[])]
    if args.authorized_route_exception:
        previous=read(OUT/'downstream_execution.json')
        if previous['all_complete'] or previous['stages'][-1]['stage']!='exports' or previous['stages'][-1]['exit_code']!=1:
            raise PermissionError('only_documented_conversion_stop_may_continue')
        stages=stages[2:];stages[0]=('D_only_plan','kx2a_k2.py',['prepare','--authorized-route-exception'])
    results=[]
    for name,file,stage_args in stages:
        log=OUT/'logs'/('stage_'+name+'.log');started=time.monotonic()
        with log.open('x') as f:code=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts'/file),*stage_args],stdout=f,stderr=subprocess.STDOUT).returncode
        result=dict(stage=name,exit_code=code,seconds=time.monotonic()-started,log=str(log));results.append(result)
        write(OUT/'stage_receipts'/(name+'.json'),result);print(result,flush=True)
        if code:break
    write(OUT/('downstream_execution_route_exception.json' if args.authorized_route_exception else 'downstream_execution.json'),dict(stages=results,all_complete=len(results)==len(stages) and not any(r['exit_code'] for r in results),automatic_retries=0))
