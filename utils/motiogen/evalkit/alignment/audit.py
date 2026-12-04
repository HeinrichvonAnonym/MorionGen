"""A-layer preflight and exact rigidity witnesses on existing development data.

This module never calls a K fitter and never reads fitted coordinates. Evidence
of a missing certificate is not claimed as a numerical alignment failure.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .artifacts import asset, identity, sha256, verify_asset
from .rigidity import fixed_parent_point, pair_distance_witness
from .transforms import numerical_precision


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def actors(root, protocol):
    from ..k.actor_prior.receipt import load
    rows = []
    for index_name in protocol['actor_indexes']:
        index = json.loads(resolve(root, index_name).read_text())
        for actor_id, entry in sorted(index['actors'].items()):
            row = {'actor_id': actor_id, 'receipt': entry['receipt'], 'status': 'unqualified'}
            try:
                receipt, contract = load(entry['receipt'])
                model = receipt['model']['path']
                bodies = [b.get('name') for b in ET.parse(model).getroot().find('Model/BodySet/objects')]
                row.update(model=asset(model), contract_sha256=contract['contract_sha256'],
                           existing_identity_valid=True, construction_condition=receipt['condition'], bodies=bodies,
                           variable_mapping_formats=sorted(k for k, v in receipt['mappings'].items()
                                                           if v['source'] == 'clip_input_rig'),
                           explicit_head_body=any('head' in name.lower() for name in bodies))
                # Legacy receipts were never A certificates. Do not reinterpret a construction
                # condition or a matching hash as evidence of independent calibration accuracy.
                row['missing_evidence'] = ['actor_parameter_identifiability', 'independent_cross_pose_model_validation',
                                           'frozen_source_to_osim_alignment', 'real_baseline_to_osim_alignment']
                if not row['explicit_head_body']:
                    row['missing_evidence'].append('head_chain_inside_actor_osim')
                if row['variable_mapping_formats']:
                    row['missing_evidence'].append('fixed_mapping_parameters_across_clips')
            except (ValueError, KeyError, OSError) as exc:
                row.update(existing_identity_valid=False, error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
    if len({r['actor_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate actor identities')
    return rows


def source_catalog(protocol):
    data = Path(protocol['data_root'])
    counts = {}
    for source in protocol['gold_sources']:
        folder = data / 'datasets' / source['dataset']
        if str(folder) not in counts:
            counts[str(folder)] = dict(Counter(p.suffix.lower() or '[no suffix]' for p in folder.rglob('*') if p.is_file())) if folder.is_dir() else {}
    return [{**s, 'root': str(data / 'datasets' / s['dataset']),
             'present': (data / 'datasets' / s['dataset']).is_dir(),
             'file_extension_counts': counts[str(data / 'datasets' / s['dataset'])],
             'status': 'unqualified', 'independent_alignment_receipt': None,
             'scope': 'Inventory and declared candidate capability only; neither presence nor file counts qualify A'}
            for s in protocol['gold_sources']]


def baseline_inputs(root, protocol):
    from ..k.motion import load
    evidence = json.loads(resolve(root, protocol['baseline_evidence']).read_text())
    rows = []
    for method, profile in protocol['baseline_representations'].items():
        row = {'method': method, **profile, 'status': 'unqualified'}
        declared = evidence['baseline_samples'][method][0]
        candidates = [resolve(root, declared['path']), resolve(protocol['main_checkout'], declared['path'])]
        path = next((p for p in candidates if p.is_file()), candidates[0])
        row['input'] = str(path)
        try:
            row['input_identity'] = asset(path)
            row['matches_historical_evidence'] = row['input_identity']['sha256'] == declared['sha256']
            if not row['matches_historical_evidence']:
                raise ValueError('Actual sample changed since its evidence registration')
            motion = load(path, method, config=Path(root) / 'config/evalkit_k4_20261117/input.json')
            row.update(reader_status='read', frames=len(motion.times), position_names=motion.names,
                       rotation_names=motion.rotation_names, has_rotations=motion.rotations is not None,
                       custom_rig_supplied=bool(motion.provenance.get('input_rig')),
                       input_files=motion.provenance.get('inputs'),
                       missing_evidence=['frozen_actor_binding', 'real_asset_to_osim_mapping', 'independent_cross_pose_acceptance'])
        except (ValueError, KeyError, OSError, ImportError) as exc:
            row.update(reader_status='failed', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return rows


def bvh_rigidity(root, protocol):
    from motiogen.degradation.reference import read_bvh, window
    windows = json.loads(resolve(root, protocol['bvh_windows']).read_text())['records']
    routes = json.loads(resolve(root, protocol['bvh_routes']).read_text())['routes']
    route_by_window = {r['key']: r for r in routes}
    actor_receipts = {}
    for index_name in protocol['actor_indexes']:
        actor_receipts.update({k: v['receipt'] for k, v in json.loads(resolve(root, index_name).read_text())['actors'].items()})
    rule = protocol['rigid_anchor_diagnostic']
    precision = numerical_precision(**rule['numerical_budget'])
    archive_root = Path(protocol['data_root']) / 'datasets/collaborate_mingei_mocap_v1/files'
    rows = []
    for entry in windows:
        key = entry['window_key']; route = route_by_window[key]
        actor = json.loads(Path(actor_receipts[route['actor_id']]).read_text())
        verify_asset({k: actor['model'][k] for k in ('path', 'sha256')})
        row = {'window': key, 'actor_id': actor['actor_id'], 'source': entry['source'],
               'source_window_s': entry['source_window_s'], 'model': actor['model'],
               'data_use': 'previously exposed development; necessary-condition diagnosis only',
               'new_limit_admission': 'not_established; A mapping is a prerequisite for that decision'}
        try:
            left = fixed_parent_point(actor['model']['path'], rule['left_joint'], rule['body'])
            right = fixed_parent_point(actor['model']['path'], rule['right_joint'], rule['body'])
            with zipfile.ZipFile(archive_root / entry['source']['archive']) as archive:
                payload = archive.read(entry['source']['member'])
            import hashlib
            row['raw_member_sha256'] = hashlib.sha256(payload).hexdigest()
            reference = window(read_bvh(payload), entry['source_window_s'])
            # Verify raw-source reconstruction against the existing R cache. The raw
            # reconstruction, never an OSIM projection, supplies the witness below.
            with np.load(route['reference']) as saved:
                if (list(saved['names']) != reference.names or not np.array_equal(saved['times'], reference.times)
                        or not np.allclose(saved['positions'], reference.positions, atol=precision.translation_m, rtol=0)
                        or not np.allclose(saved['rotations'], reference.rotations, atol=precision.matrix_element, rtol=0)):
                    raise ValueError('Raw source reconstruction disagrees with registered reference cache')
            li, ri = (reference.names.index(rule[k]) for k in ('left_source_point', 'right_source_point'))
            row.update(reference_cache_matches=True,
                       witness=pair_distance_witness(reference.positions[:, li], reference.positions[:, ri],
                                                     np.linalg.norm(left - right), precision.translation_m))
            row['status'] = row['witness']['status']
        except (ValueError, OSError, KeyError) as exc:
            row.update(status='diagnostic_error', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return {'rows': rows, 'precision': vars(precision), 'counts': dict(Counter(r['status'] for r in rows)),
            'interpretation': 'A rigid-anchor prerequisite only. not_refuted is not an A pass. Static recalibration lower bounds use an optimistic oracle and never become calibration truth.',
            'k_fit_runs': 0, 'new_holdout_uses': 0}


def required_objects(root, protocol):
    """Freeze requirements before experiments, including currently missing inventories.

    Legacy actors are only existing candidates. They cannot stand in for all gold
    actors or for the actual template actors of the eight baselines.
    """
    required = {}
    for index_name in protocol['actor_indexes']:
        index = json.loads(resolve(root, index_name).read_text())
        for actor_id, entry in index['actors'].items():
            receipt = json.loads(Path(entry['receipt']).read_text())
            required['actor:' + actor_id] = {'actor_id': actor_id, 'model': asset(receipt['model']['path']),
                                           'kind': 'legacy_model_candidate; natural actor reconciliation required'}
    for row in protocol['gold_sources']:
        required['gold:' + row['id']] = {'source': row['id'], 'protocol': identity(protocol)}
        required['actor_catalog:' + row['id']] = {'source': row['id'], 'protocol': identity(protocol),
                                                'requires': 'complete natural actor roster and all per-actor model/map certificates'}
    for method in protocol['baseline_representations']:
        required['baseline:' + method] = {'method': method, 'protocol': identity(protocol),
                                         'requires': 'actual assets, body identity, fixed map and independent validation'}
        required['actor_compatibility:' + method] = {'method': method, 'protocol': identity(protocol),
                                                   'requires': 'complete gold actor pairings; virtual actors and incompatibilities explicit'}
    required['scope:independent_acceptance_inventory'] = {
        'protocol': identity(protocol), 'requires': 'all data-use histories and untouched acceptance recording families'}
    return required


def preflight(root, protocol, required):
    from .artifacts import qualification_gate
    from .native import natural_actor_consistency, han_transfers
    if required != required_objects(root, protocol):
        raise ValueError('Mandatory A scope changed since registration')
    actor_rows = actors(root, protocol)
    sources = source_catalog(protocol)
    baseline_rows = baseline_inputs(root, protocol)
    rigidity = bvh_rigidity(root, protocol)
    han_consistency = natural_actor_consistency(resolve(root, protocol['han_model_inventory']))
    transfers = han_transfers(root, protocol)
    gate = qualification_gate(required, {})
    return {'schema': 'osim-alignment-preflight-v1', 'actor_models': actor_rows, 'gold_sources': sources,
            'baseline_inputs': baseline_rows, 'bvh_rigid_anchor_diagnostic': rigidity, 'required_objects': required,
            'han_natural_actor_consistency': han_consistency, 'han_native_transfer_diagnostic': transfers,
            'gate': gate, 'scope': 'Independent A preflight and structural refutation; no positive alignment certificates issued',
            'k_fit_runs': 0, 'new_holdout_uses': 0}
