"""Source-only, explicitly authorized exclusions; never mapping certificates."""
from __future__ import annotations

import json
from pathlib import Path

from .artifacts import verify_asset


def excluded_sources(required, policies):
    """Resolve the approved empty Han B3D cohort without inventing A grants.

    Other sources, natural-person identities shared with optical data, and
    baseline obligations cannot be settled through this exception.
    """
    if set(policies)-{'han_native_osim'}:
        raise ValueError('Unapproved whole-source exclusion')
    sources, objects = {}, {}
    for source, policy in policies.items():
        if (policy.get('authority') != 'explicit_user_instruction'
                or policy.get('disposition') != 'excluded_all_actors'
                or policy.get('scope') != 'B3D_source_only'
                or policy.get('mapping_qualified') is not False
                or policy.get('downstream_use_allowed') is not False
                or policy.get('grants') != []
                or policy.get('is_todo') is not False):
            raise ValueError('Approved source exclusion boundary changed')
        verify_asset(policy['admission'])
        admission = json.loads(Path(policy['admission']['path']).read_text())
        actors = admission['actors']
        roster = {a['actor_id'] for a in actors}
        if (not actors or len(roster) != len(actors) or roster != set(policy['actor_roster'])
                or len(roster) != len(policy['actor_roster'])
                or any(a['decision'] != 'exclude' for a in actors)
                or admission.get('optical_source_excluded') is not False
                or admission.get('limit_m') != .005
                or admission.get('maximum_tail_fraction') != .1):
            raise ValueError('Whole-source disposition requires the complete approved exclusion ledger')
        selected = {key: value for key, value in required.items() if value.get('source') == source}
        if set(selected) != {'gold:'+source, 'actor_catalog:'+source}:
            raise ValueError('Original source and catalog obligations must remain in the ledger')
        for key, binding in selected.items():
            if (binding.get('method') or key.startswith('actor:')
                    or set(binding.get('sources', [source])) != {source}):
                raise ValueError('Source disposition cannot exclude a shared actor or another source')
            objects[key] = {'binding': binding, 'status': 'resolved_excluded',
                            'mapping_qualified': False, 'grants': [], 'downstream_use_allowed': False,
                            'admission': policy['admission']}
        sources[source] = {
            'status': 'excluded_all_actors', 'accounting_complete': True,
            'mapping_qualified': False, 'grants': [], 'downstream_use_allowed': False, 'is_todo': False,
            'actors': sorted(roster), 'admission': policy['admission'], 'objects': sorted(selected),
            'original_denominator': {key: admission[key] for key in
                ('original_files', 'known_original_motion_families', 'empty_source_unknown_motion_denominator')},
        }
    return sources, objects
