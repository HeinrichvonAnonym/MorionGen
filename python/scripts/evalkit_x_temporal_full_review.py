#!/usr/bin/env python3
"""Render a complete-original optical and measured-load diagnostic report."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.temporal_full_review import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True)
p.add_argument('--specification',required=True);p.add_argument('--output',required=True);p.add_argument('--review',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep full FK arrays on external volume')
if not Path(a.review).resolve().is_relative_to(ROOT/'develop_logs/notes'):raise ValueError('Keep stage reports under develop_logs/notes')
d=run(a.specification,a.output,a.review);print({k:d[k]for k in ['complete_original_records','formal_groups_passed','user_visual_signoff']})
