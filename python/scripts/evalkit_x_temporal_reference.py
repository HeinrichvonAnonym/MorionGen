#!/usr/bin/env python3
"""Optical-only temporal reference IK; no external loads or frozen K fitting."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.reference_temporal import run,CONFIG

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--input-ik',required=True);p.add_argument('--output',required=True);p.add_argument('--first',type=int,default=0);p.add_argument('--last',type=int);p.add_argument('--initialization',choices=['raw','before','after'],default='raw');p.add_argument('--config',default=str(CONFIG));p.add_argument('--warm-start');a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Reference artifacts must remain on external volume')
result=run(a.input_ik,a.output,a.first,a.last,a.initialization,a.config,a.warm_start)
print(json.dumps({k:result[k]for k in ['status','frames','body_marker_rms_m','head_in_torso_marker_rms_m','final_costs','optimizer_success','nfev','maximum_observed_body_rotation_step_rad','elapsed_s']},ensure_ascii=False,allow_nan=False))
