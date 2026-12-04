"""Ordered Track B stages, two single-thread workers, immutable receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
from pathlib import Path
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,read,write
from motiogen.evalkit.alignment.kx2b_runtime import DYNAMICS
RESUME_SERIALIZATION=False

def one(name,args):
    receipt=OUT/'execution'/(name+'.json')
    if receipt.exists():
        r=read(receipt)
        if r['exit_code']:
            if RESUME_SERIALIZATION and name.startswith('force_audit_') and 'Out of range float values are not JSON compliant' in Path(r['log']).read_text():
                return one(name+'_metadata_recovery',args+['--resume-serialization'])
            if RESUME_SERIALIZATION and name.startswith('force_audit_') and 'Contradictory float-point source metadata' in Path(r['log']).read_text():
                return one(name+'_source_quarantine',args+['--resume-serialization'])
            raise RuntimeError('failed_stage_requires_explicit_engineering_review:'+name)
        return r
    log=OUT/'logs'/(name+'.log');start=time.monotonic()
    with log.open('x') as f:code=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts'/args[0]),*args[1:]],stdout=f,stderr=subprocess.STDOUT).returncode
    result=dict(stage=name,exit_code=code,seconds=time.monotonic()-start,log=str(log));write(receipt,result);print(result,flush=True)
    if code:raise RuntimeError('stage_failed_no_automatic_retry:'+name)
    return result

def actors(stage,script,*args,roster=ACTORS):
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda a:one(stage+'_'+a.replace('/','__'),[script,*args,'--actor',a]),roster))

def source():
    while not (OUT/'s6_execution.json').exists():time.sleep(10)
    if not read(OUT/'s6_execution.json')['all_complete']:raise RuntimeError('S6_incomplete')
    one('force_registration',['kx2b_force.py','registration'])
    one('force_models',['kx2b_force.py','models'])
    actors('force_audit','kx2b_force.py','audit')
    one('force_evidence',['kx2b_evidence.py'])
    one('stationarity',['kx2b_stationarity.py'])
    one('dynamics_registration',['kx2b_force.py','dynamics_registration'])
    reg=read(DYNAMICS/'registration.json');roster=tuple(a for a in ACTORS if any(r['actor_id']==a and r['motion_id'] in reg['pilots'] for r in reg['records']))
    actors('native_pilot','kx2b_native.py','--pilot',roster=roster)
    actors('prediction_pilot','kx2b_predict.py','--pilot',roster=roster)
    one('timing_schedule',['kx2b_predict.py','--schedule'])
    actors('native','kx2b_native.py')
    actors('prediction','kx2b_predict.py')
    one('attachments',['kx2b_propagation.py','--attachments'])
    write(OUT/'source_stages_complete.json',dict(complete=True,K2_started=False))

def downstream():
    # Source and K2 numerical workers never overlap; the limit remains two.
    while not (OUT/'source_stages_complete.json').exists():time.sleep(10)
    if not read(OUT/'source_stages_complete.json')['complete']:raise RuntimeError('source_incomplete')
    if not read(OUT/'stage1_gate.json')['accepted']:raise RuntimeError('K2_preconditions_failed')
    one('K2_fitting',['kx2b_k2.py','fit_all'])
    one('K2_evaluation',['kx2b_k2.py','evaluate_all'])
    actors('propagation','kx2b_propagation.py')
    one('science_summary',['kx2b_science.py'])
    one('verify_inputs',['kx2b_verify_inputs.py'])
    write(OUT/'downstream_stages_complete.json',dict(complete=True,parameter_updates=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['source','downstream']);p.add_argument('--resume-serialization',action='store_true');a=p.parse_args();RESUME_SERIALIZATION=a.resume_serialization;globals()[a.phase]()
