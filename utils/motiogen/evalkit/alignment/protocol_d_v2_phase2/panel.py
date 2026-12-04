"""Reuse only original KX2 exported observations; never Benchmark task rows."""
from pathlib import Path
from . import *
from .access import require_actor,forbidden


def prepare_panel(run):
    reg=read(asset(run/'registration.json'));lookup={r['actor_id']:r for r in reg['actors']};groups=[];missing=[]
    for track,root in [('A',LEGACY_A),('B',LEGACY_B)]:
        caps=read(asset(root/'capabilities.json'));pref=asset(root/'panel.json');panel=read(pref)
        gref=asset(root/'conversion_gate.json');gate=read(gref);protocol=read(caps['protocol'])
        conversions=[read(ref) for ref in gate['records']]
        for c in conversions:
            require_actor(c['actor_id'])
            if not Path(c['D']['path']).is_relative_to(root) or forbidden(c['D']['path']):raise PermissionError('D_must_be_KX2_actor_export_not_Benchmark')
        missing.extend(dict(track=track,**r) for r in gate.get('failures',[]))
        missing.extend(dict(track=track,**r) for r in panel.get('missing_windows',[]))
        for a in panel['actors']:
            actor=a['actor_id'];require_actor(actor)
            windows=[{k:w[k] for k in ('actor_id','window_id','motion_id','role','bounds_s','family') if k in w} for w in panel['windows'] if w['actor_id']==actor]
            if any(w['role']!='validation' or w['motion_id'] not in lookup[actor]['validation_motions'] for w in windows):raise ValueError('original_validation_window_only')
            routes=[{k:r[k] for k in ('actor_id','window_id','method','route','D','frames')} for r in conversions if r['actor_id']==actor]
            entries={r['arm']:r['capability'] for r in caps['entries'] if r['actor_id']==actor}
            if set(entries)!=set(('B','C')):raise ValueError('original_BC_capabilities')
            groups.append(dict(actor_id=actor,track=track,windows=windows,routes=routes,legacy_capabilities=entries,
                legacy_protocol=caps['protocol'],position_initialization=protocol['position_initialization'],foot_proxy=a['foot_proxy'],
                source_panel=pref,source_conversion=gref,planned_windows=4 if track=='B' else 2,
                planned_D_routes=32 if track=='B' else 16,successful_D_routes=len(routes)))
    if {g['actor_id'] for g in groups}!=set(ACTORS):raise ValueError('twelve_panel_identities')
    doc=dict(schema='protocol-d-v2-phase2-panel',label=LABEL,actors=groups,planned_windows=30,
        windows=sum(len(g['windows']) for g in groups),planned_D_routes=240,D_routes=sum(len(g['routes']) for g in groups),
        planned_fits=720,executable_fits=sum(len(g['routes'])*3 for g in groups),arms=['B','C_old','C_new'],missing_original_routes=missing,
        replacement=False,source_policy='original KX2 actor observations exported before this repair; no Benchmark task payloads or historical K trajectories reused')
    write_new(run/'panel.json',doc);print('PHASE2_PANEL',{k:v for k,v in doc.items() if k not in ('actors','missing_original_routes')},'missing',missing,flush=True)
