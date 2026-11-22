#!/usr/bin/env python3
"""Versioned recovery; fixed Han inputs and original candidate objectives."""
import argparse
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.pilot_recovery import run

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--prepared',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);p.add_argument('--active-parameterization',action='store_true');p.add_argument('--prepared-input',action='store_true');p.add_argument('--separable-non-temporal',action='store_true');a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Recovery artifacts must remain on the external volume')
print(json.dumps(run(a.prepared,a.reference,a.output,a.active_parameterization,a.prepared_input,a.separable_non_temporal)))
