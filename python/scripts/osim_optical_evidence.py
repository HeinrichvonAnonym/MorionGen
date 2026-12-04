#!/usr/bin/env python
"""Verify complete admitted optical evidence and unchanged common calibration."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.optical_evidence import audit

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','decoded','calibration','validation','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--prior-calibration',type=Path);a=p.parse_args()
    identities=[asset(Path(__file__)),asset(ROOT/'utils/motiogen/evalkit/alignment/optical_evidence.py'),
                asset(ROOT/'utils/motiogen/evalkit/alignment/artifacts.py')]
    result=audit(a.registration,a.decoded,a.calibration,a.validation,a.prior_calibration)
    for ref in identities:verify_asset(ref)
    result['implementation']=identities;write_new(a.output,result)
    print('binding audit passed:',result['actors'],'actors,',result['records'],'records; k2_0 remains closed')
