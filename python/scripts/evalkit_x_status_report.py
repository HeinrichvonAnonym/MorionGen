#!/usr/bin/env python3
"""Build a traceable X stage report from completed diagnostic receipts."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.status_report import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--specification',required=True);p.add_argument('--review',required=True);a=p.parse_args()
if not Path(a.review).resolve().is_relative_to(ROOT/'develop_logs/notes'):raise ValueError('Keep stage reports under develop_logs/notes')
d=run(a.specification,a.review);print({k:d[k]for k in ['source_original_records','requested_configurations_in_region_controls','scored','continuous_simultaneous_passes','formal_groups_passed']})
