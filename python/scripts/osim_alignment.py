#!/usr/bin/env python
"""Register and execute independent A-layer diagnostics; never starts k2_0."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'utils'), str(ROOT / 'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset, sha256, verify_asset, write_new


def environment():
    return {'python': sys.version, 'executable': str(Path(sys.executable).resolve()),
            'packages': sorted([d.metadata['Name'], d.version] for d in importlib.metadata.distributions() if d.metadata['Name']),
            'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}


def register(protocol_path, output):
    from motiogen.evalkit.alignment.audit import required_objects, baseline_inputs
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_path.read_text())
    freeze = ROOT / protocol['legacy_freeze']
    manifest = json.loads(freeze.read_text())
    if manifest['missing_references']:
        raise ValueError('Legacy freeze has missing references')
    if sha256(freeze) != freeze.with_name('manifest.sha256').read_text().split()[0]:
        raise ValueError('Legacy freeze manifest identity changed')
    replay = ROOT / 'develop_logs/test_runs/20261125_osim_alignment/legacy_replay_verification.json'
    if not json.loads(replay.read_text())['passed']:
        raise ValueError('Legacy reproduction must pass before A starts')
    paths = {protocol_path, freeze, replay, Path(__file__).resolve(), ROOT / protocol['baseline_evidence'],
             ROOT / protocol['bvh_windows'], ROOT / protocol['bvh_routes']}
    paths.update((ROOT / 'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update((ROOT / 'utils/motiogen/evalkit/k').rglob('*.py'))
    paths.update((ROOT / 'utils/motiogen/degradation').glob('*.py'))
    paths.update((ROOT / 'utils/motion_retarget').glob('*.py'))
    paths.update((ROOT / 'config/evalkit_k_calibration').glob('*.json'))
    paths.update([ROOT / 'config/evalkit_k_v2.json', ROOT / 'config/evalkit_k4_20261117/input.json'])
    for name in protocol['actor_indexes']:
        path = ROOT / name; paths.add(path)
        for entry in json.loads(path.read_text())['actors'].values():
            receipt = Path(entry['receipt']); paths.add(receipt)
            value = json.loads(receipt.read_text())
            paths.update([Path(value['model']['path']), Path(value['contract']['path'])])
            if value.get('build', {}).get('source_model'):
                paths.add(Path(value['build']['source_model']))
    han_inventory = ROOT / protocol['han_model_inventory']; paths.add(han_inventory)
    for row in json.loads(han_inventory.read_text())['records']:
        paths.add(Path(row['models']['kinematics']['path']))
    routes = json.loads((ROOT / protocol['bvh_routes']).read_text())['routes']
    paths.update(Path(r['reference']) for r in routes)
    # Raw archive members are hashed in the output; the complete archive files are
    # independently fingerprinted before and after the diagnostic.
    archive_root = Path(protocol['data_root']) / 'datasets/collaborate_mingei_mocap_v1/files'
    paths.update(archive_root / r['source']['archive'] for r in json.loads((ROOT / protocol['bvh_windows']).read_text())['records'])
    evidence = json.loads((ROOT / protocol['baseline_evidence']).read_text())
    for entries in evidence['baseline_samples'].values():
        for row in entries:
            value = Path(row['path'])
            if not value.is_absolute():
                candidates = [ROOT / value, Path(protocol['main_checkout']) / value]
                value = next((p for p in candidates if p.is_file()), candidates[0])
            if value.is_file(): paths.add(value)
    # Existing readers disclose every supplementary native/rig file they actually
    # use. Fingerprint those too, not just the canonical position NPZ.
    readers = baseline_inputs(ROOT, protocol)
    for row in readers:
        paths.update(Path(p) for p in (row.get('input_files') or {}))
    paths.add(ROOT / 'utils/motiogen/motion.py')
    paths.add(ROOT / 'utils/motiogen/biomech.py')
    paths.add(ROOT / 'python/tests/test_evalkit_osim_alignment.py')
    identities = [asset(p) for p in sorted(paths)]
    snapshot = output.with_name(output.stem + '_implementation')
    snapshot.mkdir(exist_ok=False)
    snapshots = []
    for ref in identities:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils', 'python', 'config'):
            dest = snapshot / p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            if sha256(dest) != ref['sha256']:
                raise ValueError(f'Code changed while registering: {p}')
            dest.chmod(0o444)
            snapshots.append({'original': ref, 'copy': asset(dest)})
    record = {'schema': 'osim-alignment-run-registration-v1', 'phase': 'A', 'protocol': protocol,
              'identity': identities, 'code_root': str(ROOT), 'environment': environment(),
              'implementation_snapshot': snapshots, 'required_objects': required_objects(ROOT, protocol),
              'baseline_reader_inventory': readers,
              'reference_access': 'original data and declared assets only; fitted K outputs excluded',
              'k2_0_allowed': False, 'new_holdout_uses': 0}
    write_new(output, record)
    print(json.dumps({'registration': str(output), 'identity_files': len(paths)}), flush=True)


def run(registration_path, output):
    from motiogen.evalkit.alignment.audit import preflight
    registration = json.loads(registration_path.read_text())
    if registration['code_root'] != str(ROOT):
        raise ValueError('Registered execution root differs')
    if registration['environment'] != environment():
        raise ValueError('Registered execution environment differs')
    for ref in registration['identity']: verify_asset(ref)
    result = preflight(ROOT, registration['protocol'], registration['required_objects'])
    for ref in registration['identity']: verify_asset(ref)
    if registration['environment'] != environment():
        raise ValueError('Execution environment changed during the experiment')
    result['registration'] = asset(registration_path)
    write_new(output, result)
    print(json.dumps({'output': str(output), 'actors': len(result['actor_models']),
                      'sources': len(result['gold_sources']), 'baselines': len(result['baseline_inputs']),
                      'rigidity': result['bvh_rigid_anchor_diagnostic']['counts'],
                      'A_passed': result['gate']['passed'], 'k2_0_started': False}), flush=True)
    return 0 if result['gate']['passed'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'run'))
    parser.add_argument('--protocol', type=Path, default=ROOT / 'config/evalkit_osim_alignment_v1/protocol_v3.json')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'register': register(args.protocol.resolve(), args.output.resolve()); return 0
    if args.registration is None: parser.error('--registration is required for run')
    return run(args.registration.resolve(), args.output.resolve())


if __name__ == '__main__':
    raise SystemExit(main())
