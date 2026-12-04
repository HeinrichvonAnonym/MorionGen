"""Frozen Dev window/encoding declarations, without any benchmark task reads."""
from pathlib import Path
from . import ROOT,HISTORY,read,asset,write_new,verify_asset,require_actor


def prepare_panel(run):
    registration=read(asset(run/'registration.json'));actors={r['actor_id']:r for r in registration['actors']}
    groups=[]
    for label,folder in [('dev','20261129_s7_v2_k2_core_fix'),('han','20261129_s8_prep_part2_han_k2_stress')]:
        root=HISTORY/folder
        capref=asset(root/'capabilities.json');caps=read(capref)
        panelref=caps.get('panel') or asset(ROOT/'config/evalkit_osim_alignment_v1/s7_development_panel_v2.json')
        panel=read(panelref);conversion_ref=asset(root/'conversion_gate.json');conversions=read(conversion_ref)
        if not conversions['accepted']:raise ValueError('historical_conversion_not_accepted')
        protocols=read(caps['protocol'])
        for a in panel['actors']:
            actor=a['actor_id']
            if actor not in actors:continue
            require_actor(actor,phase='dev')
            windows=[]
            for w in panel['windows']:
                if w['actor_id']!=actor:continue
                if w['role']!='validation' or w['motion_id'] not in actors[actor]['validation_motions']:
                    raise ValueError('unregistered_window')
                windows.append({k:w[k] for k in ('actor_id','window_id','motion_id','role','bounds_s','family') if k in w})
            window_ids={w['window_id'] for w in windows};rows=[]
            for ref in conversions['records']:
                # Conversion manifests contain only the whitelisted Dev panel.
                r=read(ref)
                if r['actor_id']!=actor:continue
                if r['window_id'] not in window_ids:raise ValueError('window_identity')
                # Read only already-exported Dev observations. Historical
                # benchmark inputs, task rows and fitted trajectories are never
                # followed, even when referenced in conversion provenance.
                dpath=Path(r['D']['path'])
                allowed_roots=[HISTORY/'20261129_s7_v2_k2_core_fix',HISTORY/'20261129_s7_fixed_actor_benchmark',root]
                if not any(dpath.is_relative_to(p) for p in allowed_roots):
                    # The exact original S7 output root is registered in its
                    # Dev protocol, never inferred by filesystem discovery.
                    parent=read(protocols['parent_protocol']) if 'parent_protocol' in protocols else None
                    if parent is None or not dpath.is_relative_to(Path(parent['output_root'])):
                        raise PermissionError('D_not_exported_Dev_observation/'+str(dpath))
                rows.append({k:r[k] for k in ('actor_id','window_id','method','route','D','frames')})
            entries={r['arm']:r['capability'] for r in caps['entries'] if r['actor_id']==actor}
            if len(rows)!=8*len(windows) or set(entries)!=set(('B','C')):raise ValueError('full_BC_eight_representation_denominator')
            groups.append(dict(actor_id=actor,windows=windows,routes=rows,legacy_capabilities=entries,
                legacy_protocol=caps['protocol'],position_initialization=protocols['position_initialization'],
                foot_proxy=a['foot_proxy'],source_panel=panelref,source_conversion=conversion_ref))
    if len(groups)!=20:raise ValueError('20_Dev_panel_required')
    write_new(run/'panel.json',dict(schema='protocol-d-v2-phase1-Dev-panel',actors=groups,
        reference_policy='new and old R_K recomputed; only model-independent exported Dev D observations reused',
        windows=sum(len(g['windows']) for g in groups),D_routes=sum(len(g['routes']) for g in groups),arms=['B','C_old','C_new']))
    print('DEV_PANEL',len(groups),sum(len(g['windows']) for g in groups),sum(len(g['routes']) for g in groups),flush=True)
