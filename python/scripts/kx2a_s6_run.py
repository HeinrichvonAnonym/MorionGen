"""Two workers, signed roster order, no outcome-driven replacement or retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,ACTORS,write,require_actor


def actor_run(actor,attempt=''):
    require_actor(actor);parent=OUT/actor.replace('/','__');events=[]
    for phase,receipt in [('calibrate','selected_freeze.json'),('solve','solve/result.json'),('audit','audit/result.json')]:
        if (parent/receipt).is_file():
            events.append(dict(phase=phase,status='completed_receipt_reused'));continue
        started=time.monotonic()
        if phase=='calibrate' and (parent/'calibration_geometry').exists():raise RuntimeError('numerical_calibration_already_started_no_retry')
        log=OUT/'logs'/('S6_'+actor.replace('/','__')+'_'+phase+('_'+attempt if attempt else '')+'.log')
        with log.open('x') as stream:
            code=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts/kx2a_s6.py'),phase,'--actor',actor],stdout=stream,stderr=subprocess.STDOUT).returncode
        events.append(dict(phase=phase,exit_code=code,seconds=time.monotonic()-started,log=str(log)))
        print(json.dumps(dict(actor=actor,**events[-1])),flush=True)
        if code:break
    return dict(actor_id=actor,events=events,complete=(parent/'audit/result.json').is_file())


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--initial-pid',type=int);ap.add_argument('--attempt',default='');args=ap.parse_args()
    if args.attempt and args.attempt!='importfix':raise ValueError('unregistered_engineering_attempt')
    def first(actor):
        if actor==ACTORS[0] and args.initial_pid:
            while True:
                try:os.kill(args.initial_pid,0)
                except ProcessLookupError:break
                time.sleep(5)
            if not (OUT/actor.replace('/','__')/'selected_freeze.json').is_file():
                return dict(actor_id=actor,complete=False,reason='initial_calibration_failed_no_automatic_retry')
        return actor_run(actor,args.attempt)
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(first,ACTORS))
    write(OUT/('s6_execution'+('_'+args.attempt if args.attempt else '')+'.json'),dict(workers=2,actors=results,all_complete=all(x['complete'] for x in results),outcome_driven_retries=0,
        engineering_attempt=args.attempt or 'initial',previous_attempt='s6_execution.json' if args.attempt else None,
        correction='Resolve the frozen utils.motion_retarget package before the same-named CLI. Five BVH attempts stopped before any calibration solver call.' if args.attempt else None))
    sys.exit(0 if all(x['complete'] for x in results) else 1)
