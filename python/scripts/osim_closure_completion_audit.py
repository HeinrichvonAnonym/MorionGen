#!/usr/bin/env python
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.closure_completion_audit import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--statistics',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.index.resolve(),a.statistics.resolve(),a.output.resolve())
