#!/usr/bin/env python3
"""Review all optical temporal pilot starts, with complete-body FK."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.temporal_review import run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--review',required=True);p.add_argument('--v2-folder',default='reference_temporal_correlated_pilots_v24');a=p.parse_args();root=data_root(a.data_root)
if not Path(a.output).resolve().is_relative_to(root):raise ValueError('Keep large FK artifacts on external volume')
result=run(root/'outputs/evalkit_x_20261122',a.output,a.review,a.v2_folder);print(dict(originals=result['original_records'],variants=result['variant_runs'],formal_reference_qualification=False))
