#!/usr/bin/env python
"""Calibrate fixed optical actors and evaluate native whole-body OSIM IK."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.optical_articulated import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--actor',help='One complete existing actor for targeted implementation verification; no new motion window')
    p.add_argument('--historical-replay',action='store_true',help='Explicit legacy replay only; current Andy workflow uses osim_optical_pig.py')
    a=p.parse_args()
    if not a.historical_replay:
        p.error('Composite optical models are stopped. Use the approved PiG tracking workflow; legacy replay requires --historical-replay.')
    run(a.config.resolve(),a.output.resolve(),ROOT,a.actor)
