#!/usr/bin/env python3
"""Render optical root CV without reading external-load diagnostics."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.root_optical_review import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(ROOT/'develop_logs/notes'):raise ValueError('Keep stage reports under develop_logs/notes')
d=run(a.input,a.output);print(dict(originals=d['source_original_records'],formal_reference_qualification=False))
