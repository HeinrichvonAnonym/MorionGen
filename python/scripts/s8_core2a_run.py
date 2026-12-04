"""At most two single-thread actor processes, inheriting syscall tracing."""
import argparse,concurrent.futures,subprocess,sys,time
from motiogen.evalkit.alignment.s8_core2a_access import *


def worker(actor,phase):
    require_actor(actor);start=time.monotonic()
    command=[sys.executable,'-B',str(ROOT/'python/scripts'/('s8_core2a_'+phase+'.py')),'--actor',actor]
    p=subprocess.run(command,cwd=OUT)
    return dict(actor_id=actor,phase=phase,exit_code=p.returncode,elapsed_seconds=time.monotonic()-start)


if __name__=='__main__':
    install_guard();p=argparse.ArgumentParser();p.add_argument('phase',choices=['native','predict','propagation','sensitivity']);args=p.parse_args();started=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(lambda a:worker(a,args.phase),ACTORS))
    write(OUT/(args.phase+'_execution.json'),dict(workers=2,records=rows,elapsed_seconds=time.monotonic()-started))
    if any(r['exit_code'] for r in rows):raise SystemExit(1)
