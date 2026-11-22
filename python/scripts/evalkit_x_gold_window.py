#!/usr/bin/env python3
"""Measured per-foot timing baseline; does not call an X estimator."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.gold_window_baseline import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--reference',required=True);p.add_argument('--measurement-audit',required=True);p.add_argument('--native',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep measured-load diagnostics on external volume')
result=run(a.reference,a.measurement_audit,a.native,a.output);print({k:result[k]for k in ['status','formal_record_qualification']if k in result})
