#!/usr/bin/env python
"""Run the unchanged certificate gate with the explicit OrthoLoad round TODO."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.round_gate import round_qualification_gate
from motiogen.evalkit.alignment.requirements import checked_requirements


def run(required_file,scope,certificates,output):
    from osim_alignment import environment
    document=json.loads(required_file.read_text())
    objects=checked_requirements(document)
    certificate_refs=json.loads(certificates.read_text()) if certificates else {}
    receipts={}
    paths=[required_file,scope,Path(__file__),ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('artifacts.py','round_gate.py','certificates.py','requirements.py'))
    if certificates:paths.append(certificates)
    for key,ref in certificate_refs.items():
        verify_asset(ref);receipts[key]=json.loads(Path(ref['path']).read_text());paths.append(Path(ref['path']))
    identity=[asset(p) for p in paths];env=environment()
    output.mkdir(parents=True,exist_ok=False)
    registration=write_new(output/'registration.json',{'identity':identity,'environment':env,
        'required_input':asset(required_file),'scope':asset(scope),'certificate_assets':certificate_refs,
        'preexisting_required_object_set_is_not_silently_reconciled':True,
        'requirement_schema':document['schema'],
        'diagnostics_are_not_certificate_substitutes':True})
    result=round_qualification_gate(objects,receipts,asset(scope))
    if checked_requirements(document)!=objects:raise ValueError('Required object inputs changed during gate evaluation')
    for ref in identity:verify_asset(ref)
    if environment()!=env:raise ValueError('Gate environment changed during evaluation')
    write_new(output/'result.json',{'registration':registration,**result})
    print(json.dumps({k:result[k] for k in ('status','full_program_required_count','current_round_required_count','A_round_passed','k2_0_allowed')}))
    return 0 if result['A_round_passed'] else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--required',type=Path,required=True)
    p.add_argument('--scope',type=Path,required=True);p.add_argument('--certificates',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raise SystemExit(run(a.required.resolve(),a.scope.resolve(),a.certificates.resolve() if a.certificates else None,a.output.resolve()))
