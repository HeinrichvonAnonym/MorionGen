#!/usr/bin/env python
"""Publish a source disposition from complete frozen raw evidence."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.optical_quality_update import register, apply

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['register', 'apply'])
    for name in ('config', 'registration', 'output', 'pointer'):
        p.add_argument('--'+name, type=Path, required=name == 'output')
    a = p.parse_args()
    if a.phase == 'register': result = register(a.config.resolve(), a.output.resolve(), ROOT)
    else: result = apply(a.registration.resolve(), a.output.resolve(), a.pointer.resolve())
    print(json.dumps(result, ensure_ascii=False))
