#!/usr/bin/env python
"""Independent optical A workflow; no inertial poses or cross-modal fitting."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment import optical_pipeline

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['register','quality','repair-benchmark','actors','rigidity'])
    parser.add_argument('--config',type=Path);parser.add_argument('--registration',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.phase=='actors':
        parser.error('The isolated-cluster actor workflow is stopped by user instruction. Historical outputs remain readable; use the articulated optical workflow.')
    if args.phase=='register':optical_pipeline.register(args.config.resolve(),args.output.resolve())
    elif args.phase=='quality':optical_pipeline.quality(args.registration.resolve(),args.output.resolve())
    elif args.phase=='repair-benchmark':
        from motiogen.evalkit.alignment.optical_repair_benchmark import run
        run(args.config.resolve(),args.output.resolve(),ROOT)
    elif args.phase=='actors':
        from motiogen.evalkit.alignment.optical_actor import run
        run(args.config.resolve(),args.output.resolve(),ROOT)
    else:
        from motiogen.evalkit.alignment.optical_invariants import run
        run(args.config.resolve(),args.output.resolve(),ROOT)
