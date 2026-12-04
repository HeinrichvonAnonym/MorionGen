#!/usr/bin/env python
"""Build fixed multi-recording actor representations and independently test native FK."""
from __future__ import annotations
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'utils'), str(ROOT / 'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import shared_geometry, compile_osim, NativeOSIM, assess_transfer
from motiogen.evalkit.alignment.bvh_source import read as read_bvh
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.alignment.joint_calibration import rigid_geometry_witness

ARCHIVES = {'LAB': 'LAB.zip', 'AirplaneRiveting': 'AirplaneRiveting.zip',
            'Glassblowing_Process': 'Glassblowing_Process.zip', 'MasticCultivation': 'MasticCultivation.zip',
            'SlikWeaving': 'SlikWeaving.zip'}


def action_key(row):
    member=Path(row['member'])
    match=re.search(r'([PG]\d+)R\d+',member.stem)
    if not match: raise ValueError('Cannot establish source action identity: '+row['member'])
    return str(member.parent)+'/'+match.group(1)


def select_actions(rows):
    actions=defaultdict(list)
    for row in rows: actions[action_key(row)].append(row)
    keys=sorted(actions)
    calibration=[actions[k][0] for k in keys[:2]]
    # Prefer entirely uncalibrated actions. Where fewer than four action types
    # exist, distinct repetitions of the remaining uncalibrated action remain
    # explicit same-action segments, never independent capture sessions.
    validation=[actions[k][0] for k in keys[2:4]]
    if len(validation)<2:
        used={r['member'] for r in validation}
        validation += [r for k in keys[2:] for r in actions[k] if r['member'] not in used][:2-len(validation)]
    if len(calibration)<2:
        calibration += [r for r in rows if r['member'] not in {x['member'] for x in calibration}][:2-len(calibration)]
    return calibration,validation


def reconcile_rigid_frames(calibration, source_rows, precision):
    representatives={}
    for source, row in zip(calibration,source_rows): representatives.setdefault(row['family'],source)
    pairs=[]
    for (left_id,left),(right_id,right) in combinations(representatives.items(),2):
        parts=[]
        for body in sorted(set(left['names'])&set(right['names'])):
            clouds=[]
            for source in (left,right):
                i=source['names'].index(body)
                cloud={body:np.zeros(3)}
                for j,parent in enumerate(source['parents']):
                    if parent==i:cloud[source['names'][j]]=source['local_positions_m'][:,j].mean(0)
                clouds.append(cloud)
            witness=rigid_geometry_witness(*clouds,precision.translation_m)
            if witness['status']=='incompatible':parts.append({'body':body,**witness})
        pairs.append({'left_declared_rig':left_id,'right_declared_rig':right_id,
                      'status':'rigid_frame_calibration_refuted' if parts else 'not_refuted', 'incompatible_bodies':parts,
                      'topology_equal':left['names']==right['names'] and left['parents']==right['parents']})
    return {'candidate_repair':'Per-rig fixed local SE(3) frame calibration, allowing arbitrary frame origins and rotations',
            'pairs':pairs, 'scope':'Necessary invariant of corresponding declared joint centres; not proof of which declaration matches real anatomy'}


def register(config, output):
    protocol = json.loads(config.read_text())
    audit_path = ROOT / protocol['existing_bvh_inventory']
    audit = json.loads(audit_path.read_text())
    natural = defaultdict(list)
    for row in audit['per_recording']:
        natural[f"bvh/{row['package']}/{row['subject']}"].append(row)
    selected = set(protocol.get('actors', natural))
    if not selected <= natural.keys():
        raise ValueError('Unknown natural actor requested')
    actors = []
    for actor_id in sorted(selected):
        families = defaultdict(list)
        for row in sorted(natural[actor_id], key=lambda r: r['member']): families[row['family']].append(row)
        # Every known body declaration participates in calibration; do not select
        # only the compatible one after seeing errors. Validation uses different
        # complete recordings, never another time slice from a calibration clip.
        if protocol.get('selection') == 'disjoint_action_types':
            splits=[select_actions(rows) for rows in families.values()]
            calibration=[r for pair in splits for r in pair[0]]
            validation=[r for pair in splits for r in pair[1]]
        else:
            calibration = [r for rows in families.values() for r in rows[:2]]
            validation = [r for rows in families.values() for r in rows[2:4]]
        actors.append({'actor_id': actor_id, 'declared_body_families': sorted(families),
                       'calibration': calibration, 'validation': validation,
                       'calibration_actions':sorted({action_key(r) for r in calibration}),
                       'validation_actions':sorted({action_key(r) for r in validation}),
                       'independent_capture_sessions':False,
                       'short_families': {k: len(v) for k, v in families.items() if len(v) < 4}})
    archive_root = Path(protocol['archive_root'])
    paths = {config, audit_path, Path(__file__)}
    paths.update((ROOT / 'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update([ROOT / p for p in ('utils/motion_retarget/bvh.py', 'utils/motiogen/degradation/reference.py',
                                     'utils/motiogen/evalkit/k/motion.py', 'utils/motiogen/evalkit/k/geometry.py',
                                     'utils/motiogen/evalkit/k/config.py', 'utils/motiogen/motion.py')])
    paths.update(archive_root / ARCHIVES[r['package']] for actor in actors for r in actor['calibration'] + actor['validation'])
    refs = [asset(p) for p in sorted(paths)]
    snapshots = []
    snapshot = output.with_name(output.stem + '_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python', 'utils', 'config'):
            dest = snapshot / p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
            snapshots.append(asset(dest))
    from osim_alignment import environment
    write_new(output, {'schema': 'articulated-actor-calibration-experiment-v1', 'config': protocol, 'actors': actors,
                       'identity': refs, 'implementation': snapshots, 'environment': environment(),
                       'base_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                       'data_use': 'Existing S0-exposed segments; cross-action development validation, NOT blind acceptance. Distinct BVH files are not proven independent capture sessions.',
                       'k_fit_used': False, 'k2_0_started': False})
    print(json.dumps({'registered': str(output), 'natural_actors': len(actors)}), flush=True)


def run(registration_path, output):
    from osim_alignment import environment
    registration = json.loads(registration_path.read_text())
    if registration['environment'] != environment(): raise ValueError('Experiment environment changed')
    for ref in registration['identity']: verify_asset(ref)
    output.mkdir(parents=True, exist_ok=False)
    protocol = registration['config']; precision = numerical_precision(**protocol['numerical_budget'])
    archive_root = Path(protocol['archive_root']); results = []
    def read(row):
        with zipfile.ZipFile(archive_root / ARCHIVES[row['package']]) as z: payload = z.read(row['member'])
        source = read_bvh(payload, row['package'] + '/' + row['member'])
        if source['payload_sha256'] != row['sha256']: raise ValueError('Registered raw recording changed')
        return source
    for actor in registration['actors']:
        folder = output / actor['actor_id'].replace('/', '__'); folder.mkdir()
        row = {'actor_id': actor['actor_id'], 'declared_body_families': actor['declared_body_families'],
               'short_families': actor['short_families'], 'actor_A_qualified': False, 'K_allowed': False,
               'calibration_actions':actor.get('calibration_actions'), 'validation_actions':actor.get('validation_actions'),
               'independent_capture_sessions':False}
        try:
            calibration = [read(r) for r in actor['calibration']]
            row['rig_frame_reconciliation']=reconcile_rigid_frames(calibration,actor['calibration'],precision)
            skeleton, evidence = shared_geometry(calibration, precision.translation_m)
            row['shared_geometry'] = evidence
            if evidence['status'] != 'passed':
                row['status'] = 'common_geometry_conflict'
            else:
                receipt = compile_osim(skeleton, folder / 'actor.osim', actor_id=actor['actor_id'], geometry_evidence=evidence)
                evaluator = NativeOSIM(receipt); checks = []
                for source_row in actor['validation']:
                    source = read(source_row)
                    if source['names'] != list(skeleton.names) or source['orders'] != list(skeleton.orders):
                        raise ValueError('Validation skeleton layout differs from the frozen actor')
                    prediction = evaluator.evaluate(source['angles_rad'], source['root_translation_m'])
                    check = assess_transfer(prediction, source['reference'], skeleton.names, precision)
                    check.update(recording_family=source['family'], raw_sha256=source['payload_sha256'])
                    checks.append(check)
                row.update(model=receipt['model'], checks=checks,
                           status='representation_mapping_passed' if len(checks) >= 2 and all(c['status'] == 'passed' for c in checks)
                           else 'mapping_failed_or_insufficient_coverage',
                           actor_qualification_pending=['anatomical_or_template_parameter_provenance', 'approved_ROM_and_coupling_mapping',
                                                        'gold_and_actual_baseline_actor_binding', 'independent_acceptance'])
        except (ValueError, RuntimeError, KeyError) as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_new(folder / 'result.json', row); results.append(row)
        print(json.dumps({'actor': actor['actor_id'], 'status': row['status']}, ensure_ascii=False), flush=True)
    for ref in registration['identity']: verify_asset(ref)
    if registration['environment'] != environment(): raise ValueError('Experiment environment changed')
    write_new(output / 'index.json', {'registration': asset(registration_path), 'actors': results,
                                      'A_passed': False, 'k2_0_started': False,
                                      'scope': 'Actual OSIM model builds and native FK mapping validation; remaining actor A prerequisites remain mandatory'})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['register', 'run'])
    parser.add_argument('--config', type=Path, default=ROOT/'config/evalkit_osim_alignment_v1/articulated_bvh_v1.json')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'register': register(args.config.resolve(), args.output.resolve()); return 0
    if args.registration is None: parser.error('--registration required')
    return run(args.registration.resolve(), args.output.resolve())


if __name__ == '__main__': raise SystemExit(main())
