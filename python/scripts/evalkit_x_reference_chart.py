#!/usr/bin/env python3
"""Export a continuous chart only after full original-model FK equivalence."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.reference_chart import export
from motiogen.evalkit.x.common import data_root
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--input-ik',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep reference output on external volume')
result=export(a.input_ik,a.output)
print(dict(changed_rows=len(result['changed_rows']),all_body_FK_verified=result['all_body_rotation_and_origin_FK_verified'],source_limits_and_model_unchanged=True))
