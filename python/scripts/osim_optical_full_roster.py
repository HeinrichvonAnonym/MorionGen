#!/usr/bin/env python
"""Run the authorized complete Andy optical roster with frozen dependencies."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.optical_full_roster import run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.config.resolve(),a.output.resolve(),ROOT)
