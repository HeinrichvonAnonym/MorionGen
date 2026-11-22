#!/usr/bin/env python3
"""Replay all time-local candidates with an exact numerical factorization."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.separable_replay import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True)
p.add_argument('--pilot',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep all replay versions on external disk')
d=run(a.pilot,a.reference,a.output);print(dict(complete_grid=d['complete_grid'],formal_groups_passed=d['formal_groups_passed']))
