#!/usr/bin/env python
"""Publish complete PiG results and common-field historical comparison."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.optical_pig_report import publish

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(publish(a.run.resolve(),a.output.resolve()))
