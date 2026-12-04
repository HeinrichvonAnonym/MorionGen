import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.optical_pig_review import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mask-index',type=Path);a=p.parse_args()
    run(a.config,a.output,Path(__file__).resolve().parents[2],a.mask_index)
