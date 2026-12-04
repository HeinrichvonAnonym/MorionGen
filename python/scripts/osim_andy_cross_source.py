#!/usr/bin/env python
"""Register or evaluate fixed optical sites on the existing common Andy actor."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'python/scripts')]
from motiogen.evalkit.alignment.cross_source_observations import register,run,summarize

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run','summarize','bind-models','register-observations','summarize-observations','summarize-invariants'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--index',type=Path);p.add_argument('--native-index',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve(),ROOT)
    elif a.phase=='run':run(a.registration.resolve(),a.output.resolve())
    elif a.phase=='summarize':summarize(a.index.resolve(),a.output.resolve())
    elif a.phase=='bind-models':
        from motiogen.evalkit.alignment.source_observations import bind_actor_models
        bind_actor_models(a.native_index.resolve(),a.index.resolve(),a.output.resolve())
    elif a.phase=='register-observations':
        from motiogen.evalkit.alignment.optical_observations import register as register_observations
        register_observations(a.config.resolve(),a.output.resolve(),ROOT)
    elif a.phase=='summarize-invariants':
        from motiogen.evalkit.alignment.rotation_invariants import summarize as summarize_invariants
        summarize_invariants(a.index.resolve(),a.output.resolve())
    else:
        from motiogen.evalkit.alignment.optical_observations import summarize as summarize_observations
        summarize_observations(a.index.resolve(),a.output.resolve())
