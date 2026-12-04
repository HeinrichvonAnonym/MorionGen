"""Claim a queued repair only when an existing numerical worker is idle."""
import os
import subprocess
import sys
import time
from . import ROOT,read,asset,write_new,require_actor


def drain_one(run):
    # Called only after an actor's final numerical stage returns. The calling
    # worker blocks for the entire recovery, so it cannot create a third active
    # numerical worker alongside the two-worker parent executor.
    for task in sorted((run/'recovery_queue').glob('*.json')):
        item=read(asset(task));actor=item['actor_id'];require_actor(actor,phase='dev')
        if item['stages']!=['forces','propagation','xtip']:raise ValueError('unregistered_recovery_chain')
        claim=task.with_suffix('.claim')
        try:
            with claim.open('x') as h:h.write(str(os.getpid()))
        except FileExistsError:continue
        started=time.monotonic();done=[];exit_code=0
        for stage in item['stages']:
            receipt=run/actor.replace('/','__')/(stage+'_result.json')
            if receipt.exists():
                doc=read(asset(receipt))
                if doc['actor_id']!=actor or not doc['complete']:raise ValueError('invalid_recovery_stage_receipt')
                done.append(stage);continue
            result=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts/protocol_d_v2_phase1.py'),stage,
                '--actor',actor,'--run',str(run)],cwd=run,env=os.environ)
            exit_code=result.returncode
            if exit_code:break
            done.append(stage)
        ref=write_new(run/'execution'/('recovery_'+task.stem+'.json'),dict(task=asset(task),actor_id=actor,
            completed_stages=done,exit_code=exit_code,seconds=time.monotonic()-started,
            scheduling='synchronously occupies one existing worker slot; no additional numerical concurrency'))
        print('QUEUED_RECOVERY',ref,flush=True)
        return
