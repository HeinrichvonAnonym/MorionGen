#!/usr/bin/env python3
"""Export an optical-root attribution reference using the unchanged model."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.reference_root_trajectory import export
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--input-ik',required=True);p.add_argument('--optical-fit',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep reference arrays on external volume')
d=export(a.input_ik,a.optical_fit,a.output);print({k:d[k]for k in ['status','frames','root_trajectory_selected_tau_s','body_marker_rms_m','root_cluster_rms_m','elapsed_s']})
