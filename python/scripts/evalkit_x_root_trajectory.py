#!/usr/bin/env python3
"""Fit a complete-original root trajectory using only optical marker holdout."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.root_trajectory import optical_run,CONFIG
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--input-ik',required=True);p.add_argument('--output',required=True);p.add_argument('--config',default=str(CONFIG));a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep root arrays and CV evidence on external volume')
d=optical_run(a.input_ik,a.output,a.config);print({k:d[k]for k in ['frames','selected_tau_s','selected_held_marker_vector_rmse_m','final_uncertainty_budget_pass','elapsed_s']})
