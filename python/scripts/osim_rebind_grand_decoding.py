#!/usr/bin/env python
"""Reuse exact immutable decoding only when changing calibration trial roles."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new


def rebind(previous,new_registration,output):
    data=json.loads(previous.read_text());verify_asset(data['registration'])
    old=json.loads(Path(data['registration']['path']).read_text());new=json.loads(new_registration.read_text())
    a=dict(old['config']);b=dict(new['config']);a.pop('calibration_actions');b.pop('calibration_actions')
    if a!=b or old['environment']!=new['environment']:
        raise ValueError('Only calibration trial roles may change')
    old_identity={ref['path']:ref['sha256'] for ref in old['identity'] if '/config/' not in ref['path']}
    new_identity={ref['path']:ref['sha256'] for ref in new['identity'] if '/config/' not in ref['path']}
    if old_identity!=new_identity:raise ValueError('Decoder implementation or raw source changed')
    for ref in new['identity']:verify_asset(ref)
    if len(old['sources'])!=len(new['sources']) or len(data['rows'])!=len(new['sources']):
        raise ValueError('Complete source denominator changed')
    rows=[];changes=[]
    for before,after,decoded in zip(old['sources'],new['sources'],data['rows']):
        p=dict(before);q=dict(after);p.pop('role');q.pop('role')
        if p!=q or decoded['source']!=after['source']:raise ValueError('Source binding changed')
        if decoded['status']=='decoded':verify_asset(decoded['decoded'])
        row=dict(decoded);row['role']=after['role'];rows.append(row)
        if before['role']!=after['role']:changes.append({'source':after['source'],'old_role':before['role'],'new_role':after['role']})
    output.mkdir(parents=True,exist_ok=False)
    write_new(output/'index.json',{**data,'registration':asset(new_registration),'rows':rows,
        'exact_decoding_reused_from':asset(previous),'role_rebinding_implementation':asset(__file__),
        'role_changes':changes,'independent_untouched_acceptance_claim':False,
        'reason':'Calibration coverage iteration; raw fields and decoder identities unchanged. All old failures remain in the source ledger.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rebind(a.previous.resolve(),a.registration.resolve(),a.output.resolve())
