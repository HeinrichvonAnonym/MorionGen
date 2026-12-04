#!/usr/bin/env python
"""Freeze native-asset experiments and validate their real SDK against OpenSim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import FixedSkeleton, compile_osim, NativeOSIM, assess_transfer
from motiogen.evalkit.alignment.transforms import numerical_precision, inverse, errors


def register(config, output):
    cfg = json.loads(config.read_text()); data = Path(cfg['data_root'])
    methods = []
    for method, setting in cfg['methods'].items():
        row = dict(setting, method=method, repository=str(data / setting['repository']),
                   python=str(data / 'envs' / setting['environment'] / 'bin/python'))
        row['python_paths'] = [str(data / p) for p in setting.get('python_paths', [])]
        if 'asset_directory' in setting:
            row['model_assets'] = [asset(p) for p in sorted((data / setting['asset_directory']).glob('*')) if p.is_file()]
        else:
            path = Path(setting['asset']); path = path if path.is_absolute() else data / path
            ref = asset(path)
            if ref['sha256'] != setting['expected_sha256']: raise ValueError('Native model asset changed')
            row['model_assets'] = [ref]
        methods.append(row)
    paths = {Path(__file__), ROOT / 'python/scripts/osim_native_fixture.py', config,
             ROOT / 'python/scripts/osim_alignment.py'}
    paths.update((ROOT / 'utils/motiogen/evalkit/alignment').glob('*.py'))
    for spec in methods:
        paths.update(Path(ref['path']) for ref in spec['model_assets'])
        paths.add(Path(spec['python']))
        # Freeze source dependencies, not inference weights or training outputs.
        paths.update(Path(spec['repository']).rglob('*.py'))
        for p in spec['python_paths']: paths.update(Path(p).rglob('*.py'))
        for site in (Path(spec['python']).parent.parent / 'lib').glob('python*/site-packages'):
            for name in ('smplx', 'human_body_prior'):
                paths.update((site / name).rglob('*.py'))
    refs = [asset(p) for p in sorted(paths) if p.is_file()]
    snapshot = output.with_name(output.stem + '_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        path = Path(ref['path'])
        if path.is_relative_to(ROOT):
            dest = snapshot / path.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
    from osim_alignment import environment
    write_new(output, {'schema': 'native-baseline-alignment-experiment-v1', 'protocol': cfg['protocol'],
                       'methods': methods, 'identity': refs, 'environment': environment(),
                       'code_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                       'no_gold_rig_substitution': True, 'k_fit_used': False, 'k2_0_allowed': False})
    print(json.dumps({'registered': str(output), 'methods': [s['method'] for s in methods], 'identities': len(refs)}))


def validate(registration_path, method, fixture_dir, output):
    from osim_alignment import environment
    registration = json.loads(registration_path.read_text())
    if environment() != registration['environment']: raise ValueError('Wrong OpenSim validation environment')
    for ref in registration['identity']: verify_asset(ref)
    receipt_path = fixture_dir / 'receipt.json'; receipt = json.loads(receipt_path.read_text())
    if receipt['method'] != method: raise ValueError('Wrong native baseline binding')
    spec = next(s for s in registration['methods'] if s['method'] == method)
    if receipt['native']['assets'] != spec['model_assets']: raise ValueError('Wrong actor or actual model assets')
    verify_asset(receipt['fixture'])
    for ref in receipt['loaded_sdk']: verify_asset(ref)
    with np.load(receipt['fixture']['path']) as z: arrays = {k:z[k] for k in z.files}
    output.mkdir(parents=True, exist_ok=False)
    names = tuple(receipt['names']); parents = arrays['parents'].tolist()
    skeleton = FixedSkeleton(names, tuple(parents), arrays['offsets_m'], ('XYZ',) * len(names))
    # This is template inheritance, not fake multi-recording calibration.
    geometry = {'status': 'passed', 'reference_origin': 'frozen_native_asset', 'assets': spec['model_assets'],
                'shape': spec.get('shape'), 'gender': spec.get('gender'), 'k_fit_used': False,
                'natural_actor_identity': None, 'gold_actor_compatibility': 'not established'}
    model = compile_osim(skeleton, output / 'actor.osim', actor_id=receipt['actor_id'], geometry_evidence=geometry)
    pred = NativeOSIM(model).evaluate(arrays['angles_rad'], arrays['root_m'])
    ref = np.tile(np.eye(4), pred.shape[:2] + (1, 1))
    ref[..., :3, :3] = arrays['rotations']; ref[..., :3, 3] = arrays['positions_m']
    precision = numerical_precision(**registration['protocol']['precision'][receipt['native']['dtype']])
    parts = assess_transfer(pred, ref, names, precision)
    groups = {}
    labels = receipt['labels']
    for group in ('identity', 'micro', 'mixed'):
        mask = np.array([label.split('/')[0] == group for label in labels])
        groups[group] = assess_transfer(pred[mask], ref[mask], names, precision)
    joint_errors = []
    for i, parent in enumerate(parents):
        if parent < 0: continue
        p, r = errors(inverse(pred[:, parent]) @ pred[:, i], inverse(ref[:, parent]) @ ref[:, i], precision)
        joint_errors.append({'part': names[i], 'translation_max_m': float(p.max()), 'rotation_max_rad': float(r.max()),
                             'passed': bool(np.all(p <= precision.translation_m) and np.all(r <= precision.rotation_rad))})
    probe = np.flatnonzero(arrays['response_parent'] >= 0); base = arrays['response_parent'][probe]
    response = assess_transfer(inverse(pred[base]) @ pred[probe], inverse(ref[base]) @ ref[probe], names, precision)
    # These controls exercise the acceptance comparator, not a solver. Each is
    # an error larger than numerical precision and must be detected independently.
    faults = {}
    for name in ('wrong_zero', 'wrong_geometry', 'pose_dependent_drift'):
        bad = pred.copy()
        if name == 'wrong_zero': bad[..., :3, :3] = bad[..., :3, :3] @ np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        elif name == 'wrong_geometry': bad[:, -1, 0, 3] += .01
        else: bad[np.array([l.startswith('mixed') for l in labels]), -1, 0, 3] += .01
        faults[name] = assess_transfer(bad, ref, names, precision)['status'] == 'failed'
    passed = parts['status'] == response['status'] == 'passed' and all(x['passed'] for x in joint_errors) and all(faults.values())
    result = {'method': method, 'actor_id': receipt['actor_id'], 'source': asset(receipt_path), 'model': model['model'],
              'status': 'passed' if passed else 'failed', 'native_asset_kinematics': parts, 'pose_groups': groups,
              'joint_relative': joint_errors, 'micro_response': response, 'comparator_negative_controls': faults,
              'mapping': 'Identity frames in native world basis; XYZ intrinsic coordinate re-expression',
              'scope': 'Frozen native asset and supplied shape only; not natural-actor anatomy, approved ROM, native reader or camera/measurement qualification',
              'observations': receipt['native'].get('observed_rotation_indices', list(range(len(names)))),
              'actor_A_qualified': False, 'k2_0_allowed': False, 'k_fit_used': False}
    for frozen in registration['identity']: verify_asset(frozen)
    write_new(output / 'result.json', result)
    print(json.dumps({'method': method, 'status': result['status'], 'translation_max_m': parts['translation_max_m'],
                      'rotation_max_rad': parts['rotation_max_rad'], 'frames': len(pred), 'parts': len(names)}), flush=True)


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('register'); p.add_argument('--config', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('validate'); p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--method', required=True); p.add_argument('--fixture', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.command == 'register': register(a.config, a.output)
    else: validate(a.registration, a.method, a.fixture, a.output)


if __name__ == '__main__': main()
