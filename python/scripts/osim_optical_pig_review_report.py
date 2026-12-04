import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_pig_review_report import run
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['solver-index','mask-index','fit-index','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.solver_index,a.mask_index,a.fit_index,a.output)
