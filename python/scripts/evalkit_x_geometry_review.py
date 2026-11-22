#!/usr/bin/env python3
"""Review fixed-time optical/mesh footprint controls and native COP."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.geometry_review import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',required=True);p.add_argument('--reference',required=True);p.add_argument('--optical-geometry',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(ROOT/'develop_logs/notes'):raise ValueError('Keep stage figures under develop_logs/notes')
run(a.pilot,a.reference,a.optical_geometry,a.output);print(a.output)
