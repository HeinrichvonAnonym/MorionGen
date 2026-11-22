#!/usr/bin/env python3
"""Source event review and physical attribution; no method selection/acceptance."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True)
    subs=p.add_subparsers(dest='command',required=True)
    landing=subs.add_parser('landing-audit');landing.add_argument('--reference',required=True);landing.add_argument('--measured',required=True);landing.add_argument('--output',required=True)
    force=subs.add_parser('force-compatibility');force.add_argument('--pilot',required=True);force.add_argument('--reference',required=True);force.add_argument('--output',required=True)
    root=subs.add_parser('root-sensitivity');root.add_argument('--reference',required=True);root.add_argument('--raw-fk',required=True);root.add_argument('--output',required=True)
    phase=subs.add_parser('phase-audit');phase.add_argument('--pilot',required=True);phase.add_argument('--reference',required=True);phase.add_argument('--output',required=True)
    measured=subs.add_parser('measured-bound');measured.add_argument('--reference',required=True);measured.add_argument('--measured',required=True);measured.add_argument('--baseline',required=True);measured.add_argument('--output',required=True)
    a=p.parse_args()
    if not Path(a.output).resolve().is_relative_to(data_root(a.data_root)):raise ValueError('Diagnostic artifacts must remain on the external volume')
    if a.command=='landing-audit':
        from motiogen.evalkit.x.landing_audit import audit
        result=audit(a.reference,a.measured,a.output)
    elif a.command=='force-compatibility':
        from motiogen.evalkit.x.force_compatibility import audit
        result=audit(a.pilot,a.reference,a.output)
    elif a.command=='root-sensitivity':
        from motiogen.evalkit.x.root_sensitivity import audit
        result=audit(a.reference,a.raw_fk,a.output)
    elif a.command=='phase-audit':
        from motiogen.evalkit.x.phase_audit import audit
        result=audit(a.pilot,a.reference,a.output)
    else:
        from motiogen.evalkit.x.force_compatibility import measured_audit
        result=measured_audit(a.reference,a.measured,a.baseline,a.output)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
