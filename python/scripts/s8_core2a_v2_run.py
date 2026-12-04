"""Only cached-demand prediction phases; native ID is not an available phase."""
import argparse,concurrent.futures,subprocess,sys,time
from motiogen.evalkit.alignment.s8_core2a_v2_access import *


def worker(actor,phase):
    require_actor(actor);start=time.monotonic()
    p=subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts'/('s8_core2a_v2_'+phase+'.py')),'--actor',actor],cwd=OUT)
    return dict(actor_id=actor,phase=phase,exit_code=p.returncode,elapsed_seconds=time.monotonic()-start)


if __name__=='__main__':
    install_guard();p=argparse.ArgumentParser();p.add_argument('phase',choices=['predict','propagation','sensitivity']);p.add_argument('--workers',type=int,choices=[1,2],default=1);a=p.parse_args()
    started=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(lambda actor:worker(actor,a.phase),ACTORS))
    write(OUT/(a.phase+'_execution.json'),dict(workers=a.workers,records=rows,elapsed_seconds=time.monotonic()-started))
    if any(r['exit_code'] for r in rows):raise SystemExit(1)
