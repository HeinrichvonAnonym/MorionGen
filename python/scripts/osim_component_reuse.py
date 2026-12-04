#!/usr/bin/env python
"""Prove that a model observation revision leaves earlier numerical inputs unchanged."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.component_reuse import audit, bind

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['audit', 'bind'])
    p.add_argument('--config', type=Path)
    p.add_argument('--proof', type=Path)
    p.add_argument('--candidate-index', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.phase == 'audit':
        audit(args.config.resolve(), args.output.resolve(), ROOT)
    else:
        bind(args.proof.resolve(), args.candidate_index.resolve(), args.output.resolve())
