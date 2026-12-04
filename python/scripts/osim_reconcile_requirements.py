#!/usr/bin/env python
"""Freeze explicit historical-model transitions; never issue an A certificate."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.requirements import reconcile


def run(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    if cfg.get('schema') == 'osim-modality-object-registry-config-v3':
        from motiogen.evalkit.alignment.modality_registry import build,checked
        inputs={key:asset(ROOT/cfg[key]) for key in ('previous_requirements','policy','original_optical_inventory','protocol')}
        inputs['optical_candidate_indexes']=[asset(ROOT/p) for p in cfg.get('optical_candidate_indexes',[])]
        if cfg.get('optical_workflow_policy'):
            inputs['optical_workflow_policy']=asset(ROOT/cfg['optical_workflow_policy'])
        if cfg.get('preserve_deterministic_precision'):inputs['preserve_deterministic_precision']=True
        output.mkdir(parents=True,exist_ok=False)
        paths=[config,Path(__file__),ROOT/'python/scripts/osim_alignment.py']
        paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/name for name in
                     ('modality_registry.py','requirements.py','object_registry.py','artifacts.py'))
        refs=[asset(p) for p in paths];env=environment()
        registration=write_new(output/'registration.json',{'inputs':inputs,'identity':refs,'environment':env,'A_qualified':False})
        value=build(inputs,output);checked(value)
        for ref in refs:verify_asset(ref)
        write_new(output/'requirements.json',{**value,'registration':registration})
        print(json.dumps({'objects':len(value['required_objects']),'optional':sum(v['participation']=='optional' for v in value['required_objects'].values()),'A_passed':False}))
        return
    if cfg.get('schema') == 'osim-alignment-object-registry-config-v2':
        from motiogen.evalkit.alignment.object_registry import build_registry, checked_registry
        inputs = {key: asset(ROOT/cfg[key]) for key in ('protocol','previous_requirements')}
        inputs['sources'] = [{**row, 'inventory':asset(ROOT/row['inventory'])} for row in cfg['sources']]
        inputs['candidate_indexes'] = [asset(ROOT/p) for p in cfg['candidate_indexes']]
        paths = [config, Path(__file__), ROOT/'python/scripts/osim_alignment.py']
        paths += [ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('artifacts.py','requirements.py','object_registry.py')]
        identities=[asset(p) for p in paths];env=environment()
        output.mkdir(parents=True,exist_ok=False)
        registration=write_new(output/'registration.json',{'inputs':inputs,'identity':identities,'environment':env,
            'new_motion_exposure':False,'A_qualified':False})
        result=build_registry(inputs,output)
        checked_registry(result)
        for ref in identities:verify_asset(ref)
        if environment()!=env:raise ValueError('Registered environment changed')
        write_new(output/'requirements.json',{**result,'registration':registration})
        print(json.dumps({'current':len(result['required_objects']),'contracts':len(result['required_objects']),
                          'source_rosters':len(result['source_rosters']),'A_passed':False}))
        return
    bindings_path = ROOT / cfg['baseline_actor_config']
    bindings = json.loads(bindings_path.read_text())
    inputs = {key: asset(ROOT / cfg[key]) for key in ('legacy_registration', 'bvh_catalog', 'han_b3d_admission')}
    inputs['baseline_actors'] = {method: asset(ROOT / spec['actor']) for method, spec in bindings['baselines'].items()}
    paths = [config, bindings_path, Path(__file__), ROOT / 'python/scripts/osim_alignment.py']
    paths.extend(ROOT / 'utils/motiogen/evalkit/alignment' / n for n in ('artifacts.py', 'requirements.py'))
    identities = [asset(p) for p in paths]
    env = environment()
    output.mkdir(parents=True, exist_ok=False)
    registration = write_new(output / 'registration.json', {
        'inputs': inputs, 'identity': identities, 'environment': env,
        'reuse_only_preexisting_evidence': True, 'new_motion_exposure': False,
    })
    result = reconcile(inputs)
    for ref in identities:
        verify_asset(ref)
    if environment() != env:
        raise ValueError('Registered environment changed')
    write_new(output / 'requirements.json', {**result, 'registration': registration})
    print(json.dumps({'historical': len(result['historical_required_objects']),
        'transitions': len(result['historical_transitions']), 'current': len(result['required_objects']),
        'A_passed': False, 'k2_0_allowed': False}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run(args.config.resolve(), args.output.resolve())
