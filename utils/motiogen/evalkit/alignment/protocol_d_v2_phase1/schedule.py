"""At most two numerical subprocesses; immutable result per execution attempt."""
import concurrent.futures
import os
import subprocess
import sys
import time
from . import ROOT,read,asset,write_new,require_actor


def batch(run,stage):
    registration=read(asset(run/'registration.json'))
    stamp=str(time.time_ns())
    def one(row):
        actor=row['actor_id'];folder=require_actor(actor,phase='dev')
        path=run/'logs'/('batch_'+stage+'_'+folder+'_'+stamp+'.log')
        env=dict(os.environ,PDV2_RUN=str(run))
        started=time.monotonic()
        full=stage in ('full','resume')
        stages=['native','stress','forces','propagation','xtip'] if full and actor.startswith('han/') else ['native','stress','proxy'] if full else [stage]
        stages_completed=[];skipped=[];exit_code=0
        with path.open('x') as log:
            # The parent is already traced with -f. Nested ptrace is forbidden;
            # children inherit that whole-process trace and the Landlock rules.
            for substage in stages:
                previous=run/folder/(substage+'_result.json')
                if stage=='resume' and previous.exists():
                    doc=read(asset(previous))
                    if doc.get('actor_id')!=actor or not doc.get('complete',doc.get('completed',False)):
                        raise ValueError('invalid_completed_stage_receipt/'+str(previous))
                    skipped.append(substage)
                    continue
                process=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts/protocol_d_v2_phase1.py'),substage,'--actor',actor,'--run',str(run)],
                    cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT)
                exit_code=process.returncode
                if exit_code:break
                stages_completed.append(substage)
        result=dict(actor_id=actor,stage=stage,exit_code=exit_code,stages_completed=stages_completed,skipped_already_complete=skipped,log=asset(path),seconds=time.monotonic()-started)
        print(result,flush=True)
        write_new(run/'execution'/f'{stage}_{folder}_{stamp}.json',result)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(one,registration['actors']))
    write_new(run/'execution'/f'{stage}_batch_{stamp}.json',dict(workers=2,results=results,completed=True))
