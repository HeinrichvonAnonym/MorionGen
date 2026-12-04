"""Pre-register original KX2-B windows before validation outcomes, with frozen exclusions."""
from . import *
from ..s8_core2a_source import nonflat
from x_tipping_v2_geometry import CASES

def prepare(run):
    reg=read(asset(run/'registration.json'));panel=read(asset(run/'panel.json'))
    source=read(reg['force_registration']);lookup={(r['actor_id'],r['motion_id']):r for r in source['records']}
    routes=[];excluded=[];available={};planned={};missing=[]
    for group in panel['actors']:
        actor=group['actor_id']
        if not actor.startswith('han/'):continue
        start=len(routes)
        for window in group['windows']:
            original=lookup[(actor,window['motion_id'])]
            if nonflat(original['action']):
                excluded.append(dict(**window,action=original['action'],reason='frozen_nonflat_rule'));continue
            for label in ['R_K']+[r['method'] for r in group['routes'] if r['window_id']==window['window_id']]:
                routes.append(dict(**window,label=label))
        available[actor]=len(routes)-start
        # Four original windows, excluding only registered nonflat actions.
        planned[actor]=9*(4-sum(r['actor_id']==actor for r in excluded))
        missing.extend(r for r in panel['missing_original_routes'] if r.get('actor_id')==actor)
    return write_new(run/'xtip_registration.json',dict(label=LABEL,source_panel=asset(run/'panel.json'),
        routes=routes,available_routes_per_actor=available,planned_routes_per_actor=planned,
        planned_cases=2*len(CASES)*sum(planned.values()),available_cases=2*len(CASES)*len(routes),
        excluded_nonflat=excluded,original_missing=missing,cases=CASES,source_plate_mask_used=False,
        selection_uses_regression_results=False,model_parameters_changed=0,
        policy='Original registered windows only; fixed nonflat exclusion; missing routes retained; no selection by new K/X outcome'))
