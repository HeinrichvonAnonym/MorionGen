#!/usr/bin/env python3
"""Review completed matched root, measured-load and X controls."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.root_validation_review import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--specification',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(ROOT/'develop_logs/notes'):raise ValueError('Keep stage reports under develop_logs/notes')
d=run(a.specification,a.output);print(dict(original_records=d['original_records'],formal_groups_passed=d['formal_groups_passed']))
