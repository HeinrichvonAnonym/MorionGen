"""Reuse exact frozen results after an independently justified source exclusion.

Aggregates may be reused only when a retained actor's entire old record set is
unchanged. A partial motion change requires a fresh aggregation, not this view.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from .artifacts import asset, verify_asset, write_new
from .optical_catalog import OpticalSourceAdmission


def read(path): return json.loads(Path(path).read_text())


def require_same_retained_members(gate, actor, members):
    expected = {r['member'] for r in gate.document['records'] if r['actor_id'] == actor and r['decision'] == 'admit'}
    if not expected or len(members) != len(set(members)) or set(members) != expected:
        raise ValueError('Whole retained actor record set must be unchanged before aggregate reuse')


def index_view(index_path, gate, output):
    original = read(index_path); kept = []; count = 0; states = Counter()
    for entry in original['actors']:
        if gate.actor_decisions[entry['actor_id']] != 'admit': continue
        verify_asset(entry['result']); actor = read(entry['result']['path'])
        require_same_retained_members(gate, entry['actor_id'], [r['member'] for r in actor['records']])
        if actor['actor_id'] != entry['actor_id']: raise ValueError('Actor evidence identity changed')
        for record in actor['records']:
            verify_asset(record['result']); value = read(record['result']['path'])
            row = gate.rows[record['member']]
            source = value.get('source', {})
            # All three current optical result schemas preserve the original
            # source row. Never infer a source identity from its basename.
            if (source.get('member') != row['member'] or source.get('sha256') != row['sha256']
                    or value['actor_id'] != row['actor_id'] or value['role'] != record['role']
                    or value['original_frames'] != row['frames']):
                raise ValueError('Original record identity or frame extent differs')
        kept.append(deepcopy(entry)); count += len(actor['records']); states[actor['status']] += 1
    retained = {a for a, decision in gate.actor_decisions.items() if decision == 'admit'}
    if {a['actor_id'] for a in kept} != retained or len(kept) != len(retained):
        raise ValueError('Current retained actor coverage incomplete')
    result = dict(original, actors=kept, original_index=asset(index_path), source_admission=gate.reference,
        original_records=len(gate.document['records']), retained_records=count, actor_status_counts=dict(states),
        historical_elapsed_s=original['elapsed_s'], numerical_reexecution=False,
        all_kept_record_results_exactly_preserved=True, A_qualified=False, K_allowed=False)
    return write_new(output, result)


def legacy_view(path, gate, output):
    original = read(path); verify_asset(original['registration']); registration = read(original['registration']['path'])
    calibration = {a['actor_id']: a['calibration'] for a in registration['actors']}; kept = []; ncal = 0; nval = 0
    for actor in original['actors']:
        aid = actor['actor_id']
        if gate.actor_decisions[aid] != 'admit': continue
        refs = [s['companion_csv'] for s in calibration[aid]]
        refs += [r['source']['companion_csv'] for r in actor['validation']]
        require_same_retained_members(gate, aid, [r['member'] for r in refs])
        for ref in refs: gate.resolve_for_alignment(ref['member'], ref['sha256'], actor_id=aid)
        verify_asset(actor['calibration']); kept.append(deepcopy(actor))
        ncal += len(calibration[aid]); nval += len(actor['validation'])
    if {a['actor_id'] for a in kept} != {a for a, d in gate.actor_decisions.items() if d == 'admit'}:
        raise ValueError('Missing current actor in legacy optical evidence')
    return write_new(output, dict(original, actors=kept, original_unfiltered_result=asset(path),
        source_admission=gate.reference, original_denominator=len(gate.document['records']),
        retained_records=ncal+nval, calibration_records=ncal, validation_records=nval,
        retained_frames=gate.document['retained_frames'], numerical_reexecution=False,
        all_kept_record_results_exactly_preserved=True, all_kept_common_calibrations_exactly_preserved=True,
        A_qualified=False, k2_0_allowed=False))


def candidate_view(path, gate, output):
    original = read(path); entries = []; retired = []
    for entry in original['actors']:
        verify_asset(entry['result']); value = read(entry['result']['path']); aid = entry['actor_id']
        if gate.actor_decisions[aid] != 'admit' and value.get('source_mappings', {}).get('andy_optical:CSV'):
            value['historical_optical_mapping'] = value['source_mappings'].pop('andy_optical:CSV')
            if 'observation_bundle' in value:
                value['historical_observation_bundle'] = value.pop('observation_bundle')
                value['model_observation_bundle'] = value['historical_observation_bundle']
            if 'optical_evidence' in value: value['historical_optical_evidence'] = value.pop('optical_evidence')
            value.update(parent_candidate=entry['result'], source_admission=gate.reference,
                status='native_candidate_optical_source_excluded', optical_source_allowed=False,
                model_observation_bundle_role='Frozen model-site validation only; excluded optical mapping is not an active source')
            target = output.parent/(aid.replace('/', '_')+'.json')
            entries.append({'actor_id': aid, 'result': write_new(target, value)}); retired.append(aid)
        else: entries.append(deepcopy(entry))
    return write_new(output, dict(original, actors=entries, source_admission=gate.reference,
        previous_candidate_index=asset(path), retired_optical_sources=retired, model_bytes_changed=False,
        native_mapping_changed=False, numerical_reexecution=False, A_qualified=False, K_allowed=False))


def run(config, output, root):
    from osim_alignment import environment
    from .cross_source_observations import summarize as cross_summary
    from .optical_observations import summarize as optical_summary
    from .rotation_invariants import summarize as invariant_summary
    cfg = read(config); gate = OpticalSourceAdmission(root/cfg['source_admission'])
    paths = [config, Path(__file__), root/'python/scripts/osim_source_views.py', root/'python/scripts/osim_alignment.py']
    paths += [root/'utils/motiogen/evalkit/alignment'/p for p in
        ('artifacts.py', 'optical_catalog.py', 'source_catalog.py', 'cross_source_observations.py',
         'optical_observations.py', 'rotation_invariants.py')]
    refs = [asset(p) for p in paths] + gate.references + [asset(root/p) for p in cfg['inputs'].values()]
    output.mkdir(parents=True, exist_ok=False)
    import shutil
    for path in paths:
        target=output/'implementation'/path.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    write_new(output/'registration.json', {'config': cfg, 'identity': refs, 'environment': environment(),
        'new_motion_exposure': False, 'numerical_reexecution': False, 'A_qualified': False})
    published = {}
    for key, summarize in [('cross', cross_summary), ('optical', optical_summary), ('invariants', invariant_summary)]:
        index = output/(key+'_index.json')
        index_view(root/cfg['inputs'][key], gate, index)
        published[key] = summarize(index, output/(key+'_summary.json'))
    published['legacy'] = legacy_view(root/cfg['inputs']['legacy'], gate, output/'legacy_validation.json')
    published['candidates'] = candidate_view(root/cfg['inputs']['candidates'], gate, output/'candidates/index.json')
    for ref in refs: verify_asset(ref)
    return write_new(output/'receipt.json', {'registration': asset(output/'registration.json'), 'published': published,
        'retained_actors': sum(d == 'admit' for d in gate.actor_decisions.values()),
        'retained_records': sum(r['decision'] == 'admit' for r in gate.document['records']),
        'frames': gate.document['retained_frames'], 'no_numerical_reexecution': True,
        'source_admission': gate.reference, 'A_qualified': False, 'K_allowed': False})


def audit_native_entries(config, output, root):
    """Check every current native source definition without rerunning motion."""
    import numpy as np
    from osim_alignment import environment
    from .source_observations import native_observation_map
    cfg=read(config); inputs={k:asset(root/p) for k,p in cfg['inputs'].items()}
    documents={k:read(ref['path']) for k,ref in inputs.items()}
    current={r['actor_id']:r['result'] for r in documents['current']['actors']}
    previous={r['actor_id']:r['result'] for r in documents['previous']['actors']}
    reference={r['actor_id']:r['result'] for r in documents['reference']['actors']}
    admission={a['actor_id']:a['decision'] for a in documents['native_admission']['actors']}
    refs=[asset(config),asset(Path(__file__)),asset(root/'python/scripts/osim_source_views.py'),
        asset(root/'python/scripts/osim_alignment.py'),*inputs.values()]
    refs += [asset(root/'utils/motiogen/evalkit/alignment'/p) for p in
             ('artifacts.py','source_observations.py','declared_observations.py','mvnx_kinematics.py')]
    specs=[]
    for row in documents['corpus']['records']:
        if admission[row['actor_id']]!='admit':continue
        aid=row['actor_id']; verify_asset(row['result']); source=read(row['result']['path'])
        candidates={key:read(ref['path']) for key,ref in
                    [('current',current[aid]),('previous',previous[aid]),('reference',reference[aid])]}
        refs.extend([row['result'],current[aid],previous[aid],reference[aid]])
        for value in candidates.values():
            for key in ('model','mapping','observation_bundle','model_observation_bundle'):
                if value.get(key):refs.append(value[key]);verify_asset(value[key])
        specs.append((row,candidates,source))
    output.mkdir(parents=True,exist_ok=False)
    import shutil
    for ref in refs:
        path=Path(ref['path'])
        if path.is_relative_to(root) and path.relative_to(root).parts[0] in ('config','utils','python'):
            target=output/'implementation'/path.relative_to(root)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    registration=write_new(output/'registration.json',{'config':cfg,'identity':refs,'environment':environment(),
        'motion_reexecution':False,'known_states_replayed':False,'A_qualified':False})
    rows=[]
    for row,candidates,source in specs:
        aid=row['actor_id']; before=candidates['reference'];after=candidates['current']
        lhs=native_observation_map(before,source['definition']);rhs=native_observation_map(after,source['definition'])
        if before['model']!=after['model'] or before['mapping']!=after['mapping'] or lhs.site_names!=rhs.site_names:
            raise ValueError('Actor model or native observation map changed')
        for name in ('transforms','body_indices','original_local','target_local'):
            if not np.array_equal(getattr(lhs,name),getattr(rhs,name)):
                raise ValueError('Native numerical input changed: '+name)
        failure=None
        try:native_observation_map(candidates['previous'],source['definition'])
        except ValueError as exc:failure=str(exc)
        rows.append({'actor_id':aid,'member':row['member'],'source':row['result'],
            'candidate':current[aid],'sites':len(rhs.site_names),'current_entry_passed':True,
            'previous_entry_error':failure,'model_and_native_numeric_inputs_unchanged':True,
            'active_optical_mapping':'andy_optical:CSV' in after.get('source_mappings',{})})
    for ref in refs:verify_asset(ref)
    return write_new(output/'result.json',{'registration':registration,'rows':rows,
        'original_records':len(documents['corpus']['records']),'retained_records':len(rows),
        'retained_actors':len({r['actor_id'] for r in rows}),
        'reproduced_previous_entry_failures':sum(r['previous_entry_error'] is not None for r in rows),
        'all_current_entries_passed':all(r['current_entry_passed'] for r in rows),
        'no_motion_reexecution':True,'A_qualified':False,'K_allowed':False})
