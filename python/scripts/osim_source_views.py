#!/usr/bin/env python
"""Publish current evidence views without rerunning unchanged calculations."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.source_views import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit-native-entries', action='store_true')
    a = p.parse_args()
    if a.audit_native_entries:
        from motiogen.evalkit.alignment.source_views import audit_native_entries
        print(json.dumps(audit_native_entries(a.config.resolve(),a.output.resolve(),ROOT)))
    else: print(json.dumps(run(a.config.resolve(), a.output.resolve(), ROOT)))
