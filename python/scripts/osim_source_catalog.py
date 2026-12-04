#!/usr/bin/env python
"""Publish a verified A-work source catalog, retaining every exclusion."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,write_new
from motiogen.evalkit.alignment.source_catalog import assemble

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('admission','models','validation','output'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();result=assemble(a.admission,a.models,a.validation)
    result['generator']={'entrypoint':asset(__file__),'binding_library':asset(ROOT/'utils/motiogen/evalkit/alignment/source_catalog.py')}
    write_new(a.output,result)
    print({'actors':len(result['actors']),'records_including_exclusions':len(result['records']),'k2_0_allowed':False})
