#!/usr/bin/env python3
"""Build a source-identity progress ledger without qualifying or excluding records."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root
from motiogen.evalkit.x.denominator import run
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-root',required=True);p.add_argument('--inventory',required=True)
p.add_argument('--measurement-index',required=True);p.add_argument('--reference-index',action='append',default=[])
p.add_argument('--output',required=True);a=p.parse_args()
if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Keep complete evidence ledger on external volume')
d=run(a.inventory,a.measurement_index,a.output,a.reference_index)
print({k:d[k]for k in ['candidate_original_records','source_export_files','missing_provided_reference_original_records','source_qualified_original_records']})
