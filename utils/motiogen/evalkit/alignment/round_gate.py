"""User-authorized A round scope; a deferred source gains no qualification."""
from __future__ import annotations
import json
from pathlib import Path
from .artifacts import qualification_gate, verify_asset


def round_qualification_gate(required, receipts, scope_asset):
    verify_asset(scope_asset)
    scope=json.loads(Path(scope_asset['path']).read_text())
    if scope.get('schema')!='osim-alignment-round-scope-v1' or scope.get('phase')!='A':
        raise ValueError('Unknown A round scope')
    deferred=scope.get('deferred_gold_sources',{})
    # This implementation binds the one actual user-approved exception. A
    # configuration edit must not silently exempt another failing data source.
    if set(deferred)!={'orthoload'}:
        raise ValueError('Only the user-authorized OrthoLoad TODO is supported')
    row=deferred['orthoload']
    if (row.get('authority')!='explicit_user_instruction' or row.get('status')!='deferred_not_qualified'
            or row.get('A_qualified') is not False or row.get('K_reference_qualified') is not False
            or row.get('use_by_downstream_K_allowed') is not False or not row.get('todo')
            or scope.get('conditional_pass_authority')!='explicit_user_instruction'
            or scope.get('accepted_round_status_when_all_other_objects_pass')!='passed_with_todo'
            or (scope.get('acceptance_threshold_changes') is not False and not scope.get('modality_policy'))
            or scope.get('other_gold_sources_remain_mandatory') is not True
            or scope.get('all_eight_baselines_remain_mandatory') is not True):
        raise ValueError('The approved TODO/qualification boundary changed')
    excluded={key:value for key,value in required.items() if value.get('source')=='orthoload'}
    if not excluded or any(value.get('method') for value in excluded.values()):
        raise ValueError('Source-scoped OrthoLoad obligations missing or mixed with a baseline')
    from .source_disposition import excluded_sources
    dispositions, settled = excluded_sources(required, scope.get('approved_source_exclusions', {}))
    if set(settled) & set(excluded):
        raise ValueError('A source cannot be both deferred and excluded')
    certificate_required={key:value for key,value in required.items() if key not in settled}
    optional={}
    if scope.get('modality_policy'):
        from .modality_registry import policy_checked
        policy_checked(scope['modality_policy'])
        for key,value in required.items():
            eligible=(value.get('source')=='andy_xsens' or
                (value.get('object_kind')=='actor' and value.get('modality')=='imu'
                 and value.get('sources')==['andy_xsens']))
            if value.get('participation')=='optional':
                if not eligible or value.get('qualification_policy')!=scope['modality_policy']:
                    raise ValueError('Optional modality cannot hide another source or actor')
                optional[key]=value
            elif eligible:raise ValueError('Supplementary IMU obligation was not explicitly separated')
    elif any(v.get('participation')=='optional' for v in required.values()):
        raise ValueError('Optional source requires the approved modality policy')
    active={key:value for key,value in certificate_required.items() if key not in excluded and key not in optional}
    if not active:raise ValueError('An empty remaining A round cannot pass')
    full=qualification_gate(certificate_required,{key:value for key,value in receipts.items() if key not in settled})
    current=qualification_gate(active,{key:value for key,value in receipts.items() if key in active})
    return {'schema':'osim-alignment-round-gate-v1','scope':scope_asset,
        'full_program_gate':full,'current_round_gate':current,
        'full_program_required_count':len(required),'current_round_required_count':len(active),
        'deferred_objects':{key:{'binding':value,'status':'deferred_not_qualified','grants':[],
            'todo':row['todo'],'downstream_use_allowed':False} for key,value in excluded.items()},
        'status':'passed_with_todo' if current['passed'] else 'not_passed',
        'A_round_passed':current['passed'],'A_full_program_passed':full['passed'],
        'source_dispositions':dispositions, 'resolved_excluded_objects':settled,
        'source_disposition_count':len(settled),
        'optional_objects':{key:{'binding':value,'status':'optional_separate_qualification','grants':[],
            'blocks_mandatory_A':False,'is_todo':False} for key,value in optional.items()},
        'k2_0_allowed':current['passed'],'forbidden_downstream_sources':sorted({'orthoload'} | set(dispositions)),
        'extra_receipts':sorted(set(receipts)-set(required))}
