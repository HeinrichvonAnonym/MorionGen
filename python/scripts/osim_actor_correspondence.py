#!/usr/bin/env python
"""Bind actual virtual baseline bodies and reject implicit gold-actor substitution."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.actor_correspondence import limb_lengths,compare_actor_geometry


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());catalog_path=ROOT/cfg['gold_catalog'];catalog=json.loads(catalog_path.read_text())
    paths={config,catalog_path,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/'utils/motiogen/evalkit/alignment/artifacts.py',ROOT/'utils/motiogen/evalkit/alignment/actor_correspondence.py'}
    protocol=ROOT/cfg['protocol'];paths.add(protocol)
    if set(cfg['baselines'])!=set(json.loads(protocol.read_text())['baseline_representations']):
        raise ValueError('All eight actual baselines must remain in the pair roster')
    gold={};baselines={}
    for actor_id,row in catalog['actors'].items():
        for key in ('receipt','model','mapping','validation'):verify_asset(row[key]);paths.add(Path(row[key]['path']))
        if row['actor_id']!=actor_id:raise ValueError('Actor catalog binding changed')
        gold[actor_id]=row['receipt']
    if len(gold)!=cfg['expected_gold_actors']:raise ValueError('Complete admitted actor roster changed')
    for method,spec in cfg['baselines'].items():
        p=ROOT/spec['actor'];actor=json.loads(p.read_text());verify_asset(actor['model'])
        if not actor['actor_id'].startswith('virtual/'):raise ValueError('Actual template requires an explicit virtual actor')
        paths.update([p,Path(actor['model']['path'])]);baselines[method]=asset(p)
    write_new(output,{'config':cfg,'gold':gold,'baselines':baselines,'identity':[asset(p) for p in sorted(paths)],
        'environment':environment(),'K_used':False,'A_passed':False,'k2_0_allowed':False})


def run(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if r['environment']!=environment():raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    gold={key:json.loads(Path(ref['path']).read_text()) for key,ref in r['gold'].items()}
    native={key:json.loads(Path(ref['path']).read_text()) for key,ref in r['baselines'].items()}
    gl={key:limb_lengths(row['geometry'],r['config']['gold_joint_centres']) for key,row in gold.items()}
    nl={key:limb_lengths(row['geometry'],r['config']['baselines'][key]['joint_centres']) for key,row in native.items()}
    rows=[]
    for actor_id in sorted(gold):
        for method in sorted(native):
            check=compare_actor_geometry(nl[method],gl[actor_id])
            rows.append({'gold_actor_id':actor_id,'baseline':method,'native_actor_id':native[method]['actor_id'],
                'gold_actor':r['gold'][actor_id],'native_actor':r['baselines'][method],**check,
                'same_actor_authorized':False,'implicit_actor_substitution_allowed':False,
                'route_status':'explicit_virtual_actor_route_required' if check['fixed_joint_centre_congruence_refuted'] else 'actor_identity_still_requires_independent_binding'})
    for ref in r['identity']:verify_asset(ref)
    write_new(output,{'registration':asset(registration),'rows':rows,'pair_count':len(rows),
        'all_required_pairs_reported':len(rows)==len(gold)*len(native),
        'unresolved_other_gold_actor_models':r['config']['other_gold_scope'],
        'A_passed':False,'k2_0_allowed':False,
        'next_stage_boundary':'C must explicitly bind R and D to the same accepted actor model. A change to a native virtual body needs a separately registered retargeting/reference route; it is not automatic validity inheritance.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
