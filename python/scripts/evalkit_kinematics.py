"""Explicit EvalKit K mode. --mode defaults to unchanged legacy_k4 dispatch.

Fixed mode job fields: D, capability, protocol, actor_id, window_id, method,
output, native_inputs (six rotation formats require their declared input rig).
All references are path/sha256 objects. No truth or automatic fallback accepted.
"""
import argparse
import json
from pathlib import Path
from motiogen.evalkit.k.modes import fit,MODES,DEFAULT_MODE


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=MODES,default=DEFAULT_MODE);p.add_argument('--job',type=Path,required=True)
    a=p.parse_args();job=json.loads(a.job.read_text())
    if a.mode=='legacy_k4':
        if set(job)-{'run','work','mass','floor','config'}:raise ValueError('Unexpected legacy job field')
    else:
        if set(job)-{'D','capability','protocol','actor_id','window_id','method','output','native_inputs','settings'}:raise ValueError('Unexpected D-only job field')
    result=fit(mode=a.mode,**job)
    print(json.dumps({'mode':a.mode,'result':'completed','default_changed':False}))
    return result
if __name__=='__main__':main()
