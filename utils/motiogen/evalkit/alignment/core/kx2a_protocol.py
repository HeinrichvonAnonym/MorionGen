"""One-shot identity adapters; the frozen numerical functions stay byte-identical."""
from types import FunctionType
from .kx1_freeze import HELDOUT


def scoped_function(function, replacements):
    """Clone only explicitly registered authorization globals, never algorithms.

    No frozen module/global is mutated. The numerical code object is identical;
    this is the external entry boundary needed to exercise newly signed actors.
    """
    allowed={
        'freeze_readout':{'DEV_ACTORS'},
        'authorize_source':{'partition_of'},
        'evaluate':{'DEV_ACTORS'},
        'execute':{'require_development','load_capability'},
    }
    if set(replacements)!=allowed.get(function.__name__):raise PermissionError('unregistered_scope_adapter')
    if 'DEV_ACTORS' in replacements and set(replacements['DEV_ACTORS'])!=set(HELDOUT):
        raise PermissionError('exact_signed_nine_actor_scope')
    fn=FunctionType(function.__code__,dict(function.__globals__,**replacements),function.__name__,function.__defaults__,function.__closure__)
    fn.__kwdefaults__=function.__kwdefaults__
    if fn.__code__ is not function.__code__:raise AssertionError('frozen_bytecode_changed')
    return fn


def validate_runtime_protocol(runtime,frozen):
    permitted={'baseline','output_root','actors','windows','routes','workers','registry','kx2a_authorization','kx2a_signed_protocol','scope_note'}
    if set(runtime)-set(frozen)-permitted:raise ValueError('unregistered_runtime_field')
    if any(runtime.get(k)!=v for k,v in frozen.items() if k not in permitted):
        raise ValueError('frozen_S7_parameters_changed')
    if set(runtime['actors'])!=set(HELDOUT) or len(runtime['actors'])!=9:
        raise PermissionError('Track_A_only')
    if runtime['windows']!=18 or runtime['routes']!=144 or runtime['workers']!=2:
        raise ValueError('registered_panel_denominator')
    return True


def midpoint_windows(rows):
    """Frozen S7 no-historical-overlap fallback: lexicographic distinct motions.

    No Benchmark window index is consulted. Short motions remain in S6 but do
    not become replacement/shortened windows; insufficient coverage is a FAIL.
    """
    chosen=[];excluded=[]
    for row in sorted(rows,key=lambda r:r['motion_id']):
        if row['role']!='validation':continue
        lo,hi=row['source_support_s']
        if hi-lo<5:
            excluded.append(dict(motion_id=row['motion_id'],duration_s=hi-lo,reason='frozen_S7_less_than_5s'))
            continue
        start=(lo+hi-5)/2
        chosen.append(dict(motion_id=row['motion_id'],bounds_s=[start,start+5]))
        if len(chosen)==2:break
    return dict(windows=chosen,short_motion_ledger=excluded,coverage_complete=len(chosen)==2)


def validate_route_exception(gate,authorization,rows,audits):
    """One explicitly signed missing-history export, never a quality waiver."""
    if authorization['approved_action']!='execute_B_C_for_successful_exports_only':raise PermissionError('route_exception_not_authorized')
    if (authorization['planned_exports'],authorization['authorized_exports'],authorization['planned_B_C_routes'],authorization['authorized_B_C_routes'])!=(144,143,288,286):
        raise PermissionError('route_exception_denominator_changed')
    if authorization['failed_export_routes']!=['w016_primal'] or authorization['failed_B_C_routes_retained']!=2:
        raise PermissionError('route_exception_scope_changed')
    if any(authorization[k] for k in ('source_or_window_replacement_allowed','history_fabrication_allowed','frozen_numerical_changes_allowed','conversion_threshold_changes_allowed','Track_B_authorized')):
        raise PermissionError('route_exception_cannot_change_science_or_scope')
    failures=gate['failures']
    if gate['accepted'] or gate['fit_started'] or (gate['expected_routes'],gate['attempted_routes'],gate['successful_exports'])!=(144,144,143) or len(failures)!=1:
        raise ValueError('original_failed_gate_required')
    f=failures[0]
    if f['route']!='w016_primal' or f['actor_id']!=authorization['failed_actor_id'] or f['method']!='primal' or f['reason']!="ValueError('Insufficient strictly past PRIMAL context')":
        raise PermissionError('only_registered_missing_history_exception')
    methods=('ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol')
    expected={f'w{i:03d}_{m}' for i in range(18) for m in methods}-{'w016_primal'}
    if len(rows)!=143 or {r['route'] for r in rows}!=expected or len(audits)!=143 or {r['route'] for r in audits}!=expected:
        raise ValueError('successful_route_denominator_changed')
    if any(r['status']!='passed' or r['D_minus_R_A']['position_mm']['rms']>20 for r in rows) or any(r['status']!='passed' for r in audits):
        raise PermissionError('conversion_quality_gate_not_waived')
    return True
