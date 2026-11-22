#!/usr/bin/env python3
"""Independent optical tracking control for an unchanged static sole envelope."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.sole_optical import build
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--reference',required=True);p.add_argument('--base-regions',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep geometry trajectories on external volume')
d=build(a.reference,a.base_regions,a.output);print(d['optical_tracking'])
