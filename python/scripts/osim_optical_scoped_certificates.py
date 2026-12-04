#!/usr/bin/env python
"""Apply the frozen Step 1b policy to existing Andy optical results."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.scoped_optical_certificates import run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    run(args.output,ROOT)
