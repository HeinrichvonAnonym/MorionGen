"""Extend source-quality coverage without changing the frozen defect policy."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil

from .admission import admit_quality_records
from .artifacts import asset, verify_asset, write_new
from .optical_catalog import OpticalSourceAdmission
from .source_catalog import ExcludedSource


def read(path):
    return json.loads(Path(path).read_text())


def extend_exact_coverage(previous, evidence, maximum_tail_fraction):
    """Keep all old decisions; require a complete independently checked roster."""
    if maximum_tail_fraction != previous['policy']['maximum_tail_fraction']:
        raise ValueError('The frozen source tail policy changed')
    expected = {r['member']: r for r in previous['records'] if r['decision'] == 'admit'}
    actual = {r['member']: r for r in evidence}
    if not expected or set(actual) != set(expected) or len(actual) != len(evidence):
        raise ValueError('Complete retained source evidence required')
    rows = deepcopy(previous['records']); confirmations = []
    for row in rows:
        if row['member'] not in expected:
            continue
        result = actual[row['member']]
        original = {k: v for k, v in result['source'].items() if k != 'role'}
        if original != row or result['actor_id'] != row['actor_id'] or result['frames'] != row['frames']:
            raise ValueError('Original source identity or frame extent differs')
        quality = result['exact_correspondence']; names = result['original_column_order']
        if (not names or len(set(names)) != len(names)
                or quality['coverage'] != {'all_original_fields': {'missing_named_markers': []}}
                or quality['distance_tolerance_m'] != 0.
                or type(quality['source_quality_passed']) is not bool
                or quality['source_quality_passed'] != (not quality['faults'])):
            raise ValueError('Complete original-field exact-identity criterion required')
        for fault in quality['faults']:
            if (fault['group'] != 'all_original_fields' or len(set(fault['markers'])) != 2
                    or not set(fault['markers']) <= set(names)
                    or fault['frames'] != len(fault['frame_indices']) or not fault['frames']
                    or any(i < 0 or i >= row['frames'] for i in fault['frame_indices'])):
                raise ValueError('Invalid original marker identity witness')
        row['all_marker_identity'] = {'evidence': result['evidence'], 'quality': quality,
                                      'calibration_role': result['role']}
        if quality['faults']:
            row['source_quality_passed'] = False
            confirmations.append({'member': row['member'], 'actor_id': row['actor_id'],
                'role': result['role'], 'evidence': result['evidence'], 'faults': quality['faults']})
    result = admit_quality_records(rows, maximum_tail_fraction)
    old = {r['member']: r for r in previous['records']}
    if any(r['decision'] == 'admit' and old[r['member']]['decision'] != 'admit' for r in result['records']):
        raise ValueError('Prior excluded source was restored')
    result.update(original_frames=sum(r['frames'] for r in rows), original_recordings=len(rows),
        retained_frames=sum(r['frames'] for r in result['records'] if r['decision'] == 'admit'),
        rejected_frames=sum(r['frames'] for r in result['records'] if r['decision'] == 'exclude'),
        original_csv_confirmations=confirmations, source_repaired=False,
        calibration_defects=[r for r in confirmations if r['role'] == 'calibration'],
        other_source_admission_changed=False, anatomical_bone_length_claimed=False)
    return result


def raw_evidence(index_path, previous):
    index = read(index_path); verify_asset(index['registration']); registration = read(index['registration']['path'])
    if registration['previous_admission'] != read(previous.reference['path'])['admission']:
        raise ValueError('Different prior source admission')
    verify_asset(registration['previous_admission'])
    if read(registration['previous_admission']['path']) != previous.document:
        raise ValueError('Different prior source admission')
    if (registration['archive'] != previous.document['archive']
            or registration['config'].get('distinct_marker_scope') != 'all_original_fields'
            or registration['original_record_count'] != len(previous.document['records'])):
        raise ValueError('Wrong source archive or incomplete exact-marker scope')
    registered = {r['member']: r for r in registration['records']}; rows = []
    if len(index['records']) != len(registered) or index['frames'] != sum(r['frames'] for r in registered.values()):
        raise ValueError('Raw run did not finish the registered source extent')
    for entry in index['records']:
        verify_asset(entry['result']); row = read(entry['result']['path'])
        if row['source'] != registered.get(entry['member']) or row['actor_id'] != entry['actor_id']:
            raise ValueError('Raw result source binding changed')
        rows.append({**row, 'evidence': entry['result']})
    return index, registration, rows


def register(config, output, root):
    from osim_alignment import environment
    cfg = read(config); previous = OpticalSourceAdmission(root/cfg['previous_admission'])
    index_path = root/cfg['raw_index']; index, raw_registration, rows = raw_evidence(index_path, previous)
    # Check live dependencies before closing this experiment. Later historical
    # reuse is bound to its immutable registration/results and saved source.
    for ref in raw_registration['identity'] + [raw_registration['archive']]:
        verify_asset(ref)
    extend_exact_coverage(previous.document, rows, cfg['maximum_tail_fraction'])
    paths = [config, Path(__file__), root/'python/scripts/osim_optical_quality_update.py',
             root/'python/scripts/osim_alignment.py']
    paths += [root/'utils/motiogen/evalkit/alignment'/n for n in
              ('artifacts.py', 'admission.py', 'optical_catalog.py', 'source_catalog.py')]
    refs = [asset(p) for p in paths] + previous.references + [asset(index_path), index['registration']]
    refs += [r['evidence'] for r in rows]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs[:len(paths)]:
        path = Path(ref['path']); target = snapshot/path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
    return write_new(output, {'config': cfg, 'identity': refs, 'environment': environment(),
        'previous_admission': previous.reference, 'raw_index': asset(index_path),
        'archive': previous.document['archive'], 'new_motion_exposure': False,
        'K_used': False, 'A_qualified': False, 'k2_0_allowed': False})


def apply(registration, output, pointer):
    from osim_alignment import environment
    r = read(registration)
    if r['environment'] != environment():
        raise ValueError('Registered environment changed')
    for ref in r['identity']:
        verify_asset(ref)
    previous = OpticalSourceAdmission(r['previous_admission']['path'])
    _, _, rows = raw_evidence(r['raw_index']['path'], previous)
    result = extend_exact_coverage(previous.document, rows, r['config']['maximum_tail_fraction'])
    result.update(registration=asset(registration), archive=r['archive'], previous_admission=previous.reference,
                  raw_index=r['raw_index'], policy=r['config'])
    write_new(output, result)
    write_new(pointer, {'schema': 'active-optical-source-admission-v1', 'registration': asset(registration),
        'admission': asset(output), 'A_passed': False, 'k2_0_allowed': False})
    gate = OpticalSourceAdmission(pointer); accepted = excluded = 0
    for row in result['records']:
        try:
            gate.resolve_for_alignment(row['member'], row['sha256'], actor_id=row['actor_id'])
        except ExcludedSource:
            if row['decision'] != 'exclude': raise
            excluded += 1
        else:
            if row['decision'] != 'admit': raise ValueError('Excluded source entered mapping')
            accepted += 1
    write_new(output.with_name(output.stem+'_routing.json'), {'pointer': asset(pointer),
        'all_original_records': len(result['records']), 'retained_resolved': accepted, 'excluded_rejected': excluded,
        'new_original_csv_defects': result['original_csv_confirmations'], 'A_passed': False, 'k2_0_allowed': False})
    return {'original': len(result['records']), 'retained': accepted, 'excluded': excluded,
            'new_defects': len(result['original_csv_confirmations']), 'actors': result['actors']}
