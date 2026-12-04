"""Replace historical model candidates without dropping source obligations.

Reconciliation is identity/accounting evidence, never an A certificate. Every
active body still needs its own complete certificate. Exclusions are scoped to
the source admission ledger and do not blacklist a person in another source.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from .artifacts import identity, verify_asset


def _read(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


def _unique(rows, key='actor_id'):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate actor in a frozen roster')
    return result


def reconcile(inputs):
    """Derive the current requirement set from immutable, approved inputs."""
    legacy = _read(inputs['legacy_registration'])
    protocol = legacy['protocol']
    historical = legacy['required_objects']
    protocol_id = identity(protocol)
    mandatory = {}
    for source in protocol['gold_sources']:
        sid = source['id']
        for prefix in ('gold:', 'actor_catalog:'):
            key = prefix + sid
            row = historical.get(key, {})
            if row.get('source') != sid or row.get('protocol') != protocol_id:
                raise ValueError('Historical gold/source roster is incomplete or changed')
            mandatory[key] = deepcopy(row)
    methods = set(protocol['baseline_representations'])
    if set(inputs['baseline_actors']) != methods:
        raise ValueError('All eight registered baseline bindings are required')
    for method in methods:
        for prefix in ('baseline:', 'actor_compatibility:'):
            key = prefix + method
            row = historical.get(key, {})
            if row.get('method') != method or row.get('protocol') != protocol_id:
                raise ValueError('Historical baseline obligation is missing or changed')
            mandatory[key] = deepcopy(row)
    scope_key = 'scope:independent_acceptance_inventory'
    if historical.get(scope_key, {}).get('protocol') != protocol_id:
        raise ValueError('Independent acceptance history obligation is missing')
    mandatory[scope_key] = deepcopy(historical[scope_key])
    candidates = {key: value for key, value in historical.items() if key.startswith('actor:')}
    if set(historical) != set(mandatory) | set(candidates):
        raise ValueError('Unrecognized historical obligation cannot be discarded')

    catalog = _read(inputs['bvh_catalog'])
    admission = _read(catalog['inputs']['admission'])
    for ref in catalog['inputs'].values():
        verify_asset(ref)
    decisions = _unique(admission['actors'])
    admitted = {'bvh/' + key for key, row in decisions.items() if row['decision'] == 'admit'}
    if set(catalog['actors']) != admitted:
        raise ValueError('Current BVH catalog omitted or added an admitted actor')
    if (catalog['records'] != admission['records']
            or catalog['original_counts'] != admission['counts']):
        raise ValueError('Source motion/exclusion denominator changed')
    for actor_id, row in sorted(catalog['actors'].items()):
        receipt = _read(row['receipt'])
        if row['actor_id'] != actor_id or receipt['actor_id'] != actor_id or receipt['model'] != row['model']:
            raise ValueError('Current BVH actor/model identity differs')
        for name in ('model', 'mapping', 'validation'):
            verify_asset(row[name])
        mandatory['actor:' + actor_id] = {
            'actor_id': actor_id, 'source': 'collaborate_bvh',
            'model': row['model'], 'actor_receipt': row['receipt'], 'mapping': row['mapping'],
            'requires': 'complete actor/ROM and independent A acceptance; numerical mapping is supporting evidence only',
        }

    han = _read(inputs['han_b3d_admission'])
    if han.get('optical_source_excluded') is not False or han.get('limit_m') != .005 or han.get('maximum_tail_fraction') != .1:
        raise ValueError('Han source-only admission or approved geometry rule changed')
    han_decisions = _unique(han['actors'])
    transitions = {}
    for key, binding in sorted(candidates.items()):
        actor_id = binding.get('actor_id', '')
        if key != 'actor:' + actor_id or binding.get('kind') != 'legacy_model_candidate; natural actor reconciliation required':
            raise ValueError('Only explicitly historical candidate models can be replaced')
        verify_asset(binding['model'])
        if actor_id.startswith('bvh/'):
            natural, suffix = actor_id.rsplit('/', 1)
            if not re.fullmatch('[0-9a-f]{12}', suffix) or natural[4:] not in decisions:
                raise ValueError('Legacy BVH identity has no source admission decision')
            decision = decisions[natural[4:]]
            source = 'collaborate_bvh'
            evidence = catalog['inputs']['admission']
        elif re.fullmatch(r'han/s\d+/s\d+_split\d+', actor_id):
            natural = actor_id.rsplit('/', 1)[0]
            if actor_id.rsplit('/', 1)[1].split('_')[0] != natural.split('/')[-1]:
                raise ValueError('Legacy Han split belongs to another natural actor')
            decision = han_decisions[natural]
            source = 'han_native_osim'
            evidence = inputs['han_b3d_admission']
        else:
            raise ValueError('Unknown historical actor cannot be silently renamed')
        if decision['decision'] == 'admit':
            target = 'actor:' + natural
            if target not in mandatory:
                raise ValueError('Admitted actor has no current common model')
            status = 'superseded_by_common_actor'
        elif decision['decision'] == 'exclude':
            target = None
            status = 'excluded_in_this_source'
        else:
            raise ValueError('Unknown source disposition')
        transitions[key] = {
            'historical_binding': binding, 'natural_actor_id': natural, 'source': source,
            'status': status, 'replacement': target, 'admission': evidence,
            'reason': decision['reason'], 'grants': [], 'historical_A_passed': False,
            'excluded_in_other_sources': False,
        }

    virtual_bodies = {}
    for method, ref in sorted(inputs['baseline_actors'].items()):
        actor = _read(ref)
        actor_id = actor['actor_id']
        if not actor_id.startswith('virtual/'):
            raise ValueError('A native baseline asset needs its explicit virtual actor identity')
        verify_asset(actor['model'])
        if actor_id in virtual_bodies and virtual_bodies[actor_id]['actor_receipt'] != ref:
            raise ValueError('One actor identity is bound to multiple body versions')
        row = virtual_bodies.setdefault(actor_id, {
            'actor_id': actor_id, 'model': actor['model'], 'actor_receipt': ref,
            'methods': [], 'requires': 'complete frozen virtual actor/ROM and independent A acceptance',
        })
        row['methods'].append(method)
    for actor_id, row in virtual_bodies.items():
        mandatory['actor:' + actor_id] = row

    return {
        'schema': 'osim-alignment-reconciled-requirements-v1', 'inputs': inputs,
        'historical_required_objects': historical, 'historical_transitions': transitions,
        'required_objects': dict(sorted(mandatory.items())),
        'preserved_non_actor_obligations': sorted(set(historical) - set(candidates)),
        'unexpanded_actor_catalogs': sorted(s['id'] for s in protocol['gold_sources'] if s['id'] != 'collaborate_bvh'),
        'source_denominators': {'collaborate_bvh': admission['counts'],
            'han_native_osim': {key: han[key] for key in ('original_files', 'known_original_motion_families', 'empty_source_unknown_motion_denominator')}},
        'reconciliation_is_A_qualification': False, 'A_passed': False, 'k2_0_allowed': False,
    }


def checked_requirements(document):
    """Rebuild, rather than trust an editable list passed to the round gate."""
    if document.get('schema') == 'osim-modality-object-registry-v3':
        from .modality_registry import checked
        return checked(document)
    if document.get('schema') == 'osim-alignment-object-registry-v2':
        from .object_registry import checked_registry
        return checked_registry(document)
    if document.get('schema') == 'osim-alignment-reconciled-requirements-v1':
        expected = reconcile(document['inputs'])
        if any(document.get(key) != value for key, value in expected.items()):
            raise ValueError('Reconciled requirements or historical accounting changed')
        return expected['required_objects']
    if document.get('schema') == 'osim-alignment-run-registration-v1':
        return document['required_objects']
    raise ValueError('A registered historical or reconciled requirement set is required')
