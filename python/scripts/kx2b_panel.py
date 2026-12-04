"""Frozen Han source-clock selection, then detached B/C model capabilities."""
import argparse
import copy
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,ACTORS,AUTH_SHA,read,write,asset,verify,grant,require_actor
from motiogen.evalkit.alignment.kx2b_sources import grant_refs
from motiogen.evalkit.alignment.core.handoff_contract import CACHE_FIELDS,FLAGS,cache_key,target_fingerprint,verify_model
from s7_publish_assets import template

def select():
    reg=read(OUT/'registration.json');cfg=read(reg['Han_protocol']);rule=cfg['panel_rule'];windows=[];considered=[];missing=[];slot=0
    if (OUT/'selected_panel.json').exists():raise RuntimeError('selection_already_frozen')
    for actor in reg['actors']:
        aid=actor['actor_id'];require_actor(aid);grant_refs(aid,actor)
        for family,labels in rule['classes'].items():
            chosen=None
            for row in sorted((r for r in actor['motions'] if r['role']=='validation' and r['action'] in labels),key=lambda r:r['motion_id']):
                rec=read(row['record']);grant_refs(aid,rec);verify(rec['states'])
                with np.load(rec['states']['path'],allow_pickle=False) as z:t=z['time']
                start=float(t[0]+rule['start_offset_seconds']);end=float(t[-1]) if family=='walk' else start+rule['window_seconds']
                enough=end<=t[-1]+1e-10 and end>start
                considered.append(dict(actor_id=aid,motion_id=row['motion_id'],family=family,source_states=rec['states'],first=float(t[0]),last=float(t[-1]),eligible=enough))
                if enough:chosen=row;break
            window_id=f'h{slot:03d}';slot+=1
            if chosen is None:
                missing.append(dict(window_id=window_id,actor_id=aid,family=family,status='no_frozen_validation_window',reason='No noncalibration action satisfies frozen label and source-clock rules'))
                continue
            windows.append(dict(window_id=window_id,actor_id=aid,motion_id=chosen['motion_id'],action=chosen['action'],family=family,
                role='validation',bounds_s=[start,end],duration_s=end-start,short_walk_exception=family=='walk',source_record=chosen['record'],source_states=rec['states'],source_index=actor['motions'].index(chosen),k4_window_key=None))
    if len(windows)+len(missing)!=12:raise ValueError('twelve_window_denominator')
    write(OUT/'selected_panel.json',dict(windows=windows,missing_windows=missing,considered=considered,rule=rule,selected_before_K2=True,selected_using_errors=False,
        user_approved_short_walk_windows=True,expected_exports=96,expected_B_C_routes=192,failed_exports_kept_in_denominator=True))
    for w in windows:print(w['window_id'],w['actor_id'],w['family'],w['motion_id'],w['duration_s'],flush=True)

def publish():
    reg=read(OUT/'registration.json');original=read(reg['Han_protocol'])
    cfg=dict(original,actors=list(ACTORS),output_root=str(OUT))
    contract=write(OUT/'Han_contract.json',cfg)
    selected=read(OUT/'selected_panel.json');actors=[];entries=[];windows=[]
    for a in reg['actors']:
        actor=a['actor_id'];require_actor(actor);grant_refs(actor,a);parent=OUT/actor.replace('/','__')
        fref=read(parent/'selected_freeze.json');f=read(fref)
        for ref in f['immutable_assets']:verify(ref)
        if verify_model(f['model']['path'],read(cfg['model_contract'])):raise ValueError('frozen_native_domain_changed')
        evidence=write(parent/'target_evidence.json',dict(actor_id=actor,version='han-kxtest-v1',partition='KX-test',m_k_actor=f['model'],head_neck_attachment=f['attachment'],mapping=f['mapping'],source_certificate=a['certificate'],m_a_native=a['model'],projection_audit=asset(parent/'audit/result.json'),contract=contract,solver_identity=cfg['continuity_protocol'],calibrated_motions=f['calibration_motions'],frozen=True,geometry_updates_after_freeze=0,**FLAGS))
        hashes=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],f['attachment']['sha256'],f['mapping']['sha256'],contract['sha256'],cfg['continuity_protocol']['sha256']]))
        receipt=write(parent/'frozen_actor_receipt.json',dict(actor_id=actor,version='han-kxtest-v1',target_evidence=evidence,cache_fields=hashes,cache_key=cache_key(actor_id=actor,actor_version='han-kxtest-v1',**hashes),**FLAGS))
        entries.append(dict(actor_id=actor,partition='KX-test',state='target_ready',receipt=evidence,cache_receipt=receipt,freeze=fref))
        binding=copy.deepcopy(read(a['certificate'])['binding']);binding['public_features']=asset(parent/'canonical_source_features.json')
        declaration=write(parent/'export_source_declaration.json',dict(schema='han17-to-canonical-input-declaration-v1',source_certificate=a['certificate'],binding=binding,new_A_certificate=False,model_bytes_unchanged=True,auxiliary_girdles_not_independent_observations=True))
        actors.append(dict(actor_id=actor,partition='KX-test',freeze=fref,cache_receipt=receipt,source_model=a['model'],source_certificate=declaration,original_A_certificate=a['certificate'],foot_proxy=asset(parent/'foot_proxy_definition.json'),calibration_motion_ids=[x['motion_id'] for x in a['motions'] if x['role']=='calibration'],validation_motions=[x['motion_id'] for x in a['motions'] if x['role']=='validation']))
    registry=write(OUT/'registry.json',dict(actors=entries,authorization_sha256=AUTH_SHA,**FLAGS))
    frozen=read(cfg['parent_s7']);runtime=dict(frozen,output_root=str(OUT),actors=list(ACTORS),windows=12,routes=96,contract=contract,registry=registry,version='KX2-B-Han-blind-v1',baseline='2d19e73f5e7f18ebf355c35310dfd8d591b9696d',parent_s7=cfg['parent_s7'])
    pref=write(OUT/'runtime_protocol.json',runtime)
    for w in selected['windows']:
        parent=OUT/w['actor_id'].replace('/','__');i=w['source_index'];source=read(parent/f'source/record_{i:03d}.json');target=read(parent/f'solve/record_{i:03d}.json')
        if source['motion_id']!=w['motion_id'] or target['motion_id']!=w['motion_id']:raise ValueError('selected_window_identity')
        windows.append(dict(w,source=source['arrays'],reference_k=target['states']))
    panel=write(OUT/'panel.json',dict(actors=actors,windows=windows,missing_windows=selected['missing_windows'],protocol=pref,selection=asset(OUT/'selected_panel.json')))
    generic=template(runtime,OUT);caps=[]
    for a in entries:
        for arm,fref in [('B',generic),('C',a['freeze'])]:
            f=read(fref);receipt=copy.deepcopy(read(a['cache_receipt']))
            if arm=='B':
                receipt['version']='s7-template';receipt['cache_fields'].update(m_k_actor_sha256=f['model']['sha256'],head_neck_attachment_sha256=f['attachment']['sha256'],mapping_sha256=f['mapping']['sha256'])
                receipt['cache_key']=cache_key(actor_id=a['actor_id'],actor_version=receipt['version'],**receipt['cache_fields'])
            cap=write(OUT/'capabilities'/f'{a["actor_id"].replace("/","__")}_{arm}.json',dict(schema='k2-fixed-actor-capability-v1',actor_id=a['actor_id'],partition='KX-test',arm=arm,freeze=fref,model_contract=runtime['model_contract'],protocol=pref,frozen_cache_receipt=receipt,source_receipt=a['cache_receipt'],fixed_configuration_sha256=target_fingerprint(f['model']['path']),validation_windows=[w['window_id'] for w in windows if w['actor_id']==a['actor_id']],archival_evidence_expansion_permitted=False,models_updated=0,**FLAGS))
            caps.append(dict(actor_id=a['actor_id'],arm=arm,capability=cap))
    write(OUT/'capabilities.json',dict(protocol=pref,panel=panel,entries=caps,template=generic))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','publish']);a=p.parse_args();globals()[a.phase]()
