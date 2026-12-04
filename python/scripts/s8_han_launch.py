"""Bounded process orchestration and actual OS open tracing, all on external disk."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse,json,subprocess,time
from motiogen.evalkit.alignment.core._io import asset,write_new
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS
from s8_han_prepare import ROOT,OUT

def main(phase):
    workers=2 if phase=='audit' else 4;dest=OUT/'logs'/phase;dest.mkdir(parents=True,exist_ok=False)
    def one(actor):
        name=actor.replace('/','__');log=dest/(name+'.log');trace=dest/(name+'.opens.log');start=time.monotonic()
        command=['strace','-f','-e','trace=openat','-o',str(trace),'bash',str(ROOT/'scripts/run_k2_handoff.sh'),str(ROOT/'python/scripts/s8_han_projection.py'),phase,'--actor',actor]
        with log.open('x') as f:r=subprocess.run(command,cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
        return dict(actor_id=actor,returncode=r.returncode,log=asset(log),trace=asset(trace),elapsed_s=time.monotonic()-start)
    rows=[]
    with ThreadPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(one,a) for a in ACTORS]):
            r=future.result();rows.append(r);print(json.dumps(r),flush=True)
    write_new(OUT/(phase+'_execution.json'),dict(workers=workers,records=rows,passed=all(r['returncode']==0 for r in rows)))
    if not all(r['returncode']==0 for r in rows):raise SystemExit('phase failed; inspect retained logs')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibration','solve','audit']);main(p.parse_args().phase)
