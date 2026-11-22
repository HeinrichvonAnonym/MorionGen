#!/usr/bin/env python3
"""Verify unchanged optical root and explicit remaining-joint refit provenance."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.reference_root_trajectory import verify_refit
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--input-root',required=True);p.add_argument('--refit',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep verified reference artifacts on external volume')
d=verify_refit(a.input_root,a.refit,a.output);print(d)
