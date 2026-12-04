"""Two serial subject workers; every child inherits the traced process guard."""
import argparse
import concurrent.futures
import subprocess
import sys
from motiogen.evalkit.alignment.s8_core2b_access import ROOT,SUBJECTS


def subject(s):
    for task in ('native','predict'):
        subprocess.run([sys.executable,'-B',str(ROOT/'python/scripts'/('s8_core2b_'+task+'.py')),'--subject',str(s)],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,choices=[1,2],default=2);a=p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(subject,SUBJECTS))
