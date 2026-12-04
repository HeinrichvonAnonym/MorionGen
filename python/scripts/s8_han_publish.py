"""Publish detached seven-hash identities and a reference-free Han capability."""
import copy
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,install_seal
from motiogen.evalkit.alignment.core.handoff_contract import CACHE_FIELDS,FLAGS,cache_key,target_fingerprint,verify_model
from s7_publish_assets import template
from s8_han_prepare import ROOT,CFG,OUT

def publish(path,value):
    """Resume a partial publication only if its existing bytes are identical."""
    import json
    path=Path(path)
    if path.exists():
        expected=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        if path.read_text()!=expected:raise PermissionError('published_identity_changed')
        return asset(path)
    return write_new(path,value)

def main():
    install_seal();rr=asset(OUT/'registration.json');reg=read(rr);cfg=read(reg['protocol']);actors=[];panel_actors=[]
    assert read(asset(OUT/'audit_execution.json'))['passed']
    selected_ref=asset(CFG/'s8_prep_han_stress_panel_v1.json');selected=read(selected_ref)
    for a in reg['actors']:
        actor=a['actor_id'];assert actor in ACTORS;root=OUT/actor.replace('/','__');fref=read(asset(root/'selected_freeze.json'));f=read(fref)
        auditref=asset(root/'audit/result.json');audit=read(auditref)
        assert audit['frames']==sum(r['expected_frames'] for r in a['motions']) and len(audit['records'])==len(a['motions'])
        assert not verify_model(f['model']['path'],read(cfg['model_contract']))
        for r in f['immutable_assets']:verify_asset(r)
        for ref in audit['records']:
            r=read(ref);n=r['native_audit'];assert max(n['canonical_position_max_m'],n['native_export_position_max_m'])<=1e-10
            assert n['constraint_satisfaction_fraction']==1 and not any(n['locked_coordinate_movement_rad'].values())
        e=publish(root/'target_evidence.json',dict(actor_id=actor,version='han-kxdev-v1',partition='KX-dev',m_k_actor=f['model'],head_neck_attachment=f['attachment'],mapping=f['mapping'],
            source_certificate=a['certificate'],m_a_native=a['model'],projection_audit=auditref,source_protocol=reg['source_protocol'],contract=reg['protocol'],solver_identity=cfg['continuity_protocol'],
            calibrated_motions=f['calibration_motions'],frozen=True,geometry_updates_after_freeze=0,**FLAGS))
        hashes=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],f['attachment']['sha256'],f['mapping']['sha256'],reg['protocol']['sha256'],cfg['continuity_protocol']['sha256']]))
        receipt=publish(root/'frozen_actor_receipt_v1.json',dict(actor_id=actor,version='han-kxdev-v1',target_evidence=e,cache_fields=hashes,
            cache_key=cache_key(actor_id=actor,actor_version='han-kxdev-v1',**hashes),**FLAGS))
        actors.append(dict(actor_id=actor,partition='KX-dev',state='target_ready',receipt=e,cache_receipt=receipt,freeze=fref))
        # A source adapter declaration adds only canonical names to the signed
        # public mapping. It is explicitly not a newly issued A certificate.
        b=copy.deepcopy(read(a['certificate'])['binding']);b['public_features']=asset(root/'canonical_source_features.json')
        declaration=publish(root/'export_source_declaration.json',dict(schema='han17-to-canonical-input-declaration-v1',source_certificate=a['certificate'],binding=b,
            new_A_certificate=False,model_bytes_unchanged=True,auxiliary_girdles_not_independent_observations=True))
        panel_actors.append(dict(actor_id=actor,partition='KX-dev',freeze=fref,cache_receipt=receipt,source_model=a['model'],source_certificate=declaration,
            original_A_certificate=a['certificate'],foot_proxy=asset(root/'foot_proxy_definition.json'),
            calibration_motion_ids=[r['motion_id'] for r in a['motions'] if r['role']=='calibration'],validation_motions=[r['motion_id'] for r in a['motions'] if r['role']=='validation']))
    registry_ref=write_new(CFG/'han_kxdev_k_actor_registry_v1.json',dict(schema='han-kxdev-target-registry-v1',contract=reg['protocol'],actors=actors,
        sealed_actor_ids=['han/s003','han/s005','han/s007'],K_heldout_sealed=True,target_ready=4,no_X_qualification=True,**FLAGS))
    parent=read(cfg['parent_s7']);runtime=dict(parent,output_root=str(OUT),actors=list(ACTORS),windows=16,routes=128,contract=reg['protocol'],registry=registry_ref,
        version='S8-Han-stress-v1',baseline=cfg['baseline'],parent_s7=cfg['parent_s7'])
    runtime_ref=write_new(OUT/'stress_protocol.json',runtime)
    windows=[]
    for w in selected['windows']:
        root=OUT/w['actor_id'].replace('/','__');index=w['source_index'];source=read(asset(root/f'source/record_{index:03d}.json'));target=read(asset(root/f'solve/record_{index:03d}.json'))
        assert source['motion_id']==w['motion_id']==target['motion_id'] and target['role']=='validation'
        windows.append(dict(w,source=source['arrays'],reference_k=target['states']))
    panelref=write_new(OUT/'stress_panel.json',dict(schema='s8-han-runtime-panel-v1',selection=selected_ref,protocol=runtime_ref,actors=panel_actors,windows=windows))
    generic=template(runtime,OUT);caps=[]
    for a in actors:
        original=read(a['cache_receipt'])
        for arm,fref in [('B',generic),('C',a['freeze'])]:
            f=read(fref);receipt=copy.deepcopy(original)
            if arm=='B':
                receipt['version']='s7-template';receipt['cache_fields'].update(m_k_actor_sha256=f['model']['sha256'],head_neck_attachment_sha256=f['attachment']['sha256'],mapping_sha256=f['mapping']['sha256'])
                receipt['cache_key']=cache_key(actor_id=a['actor_id'],actor_version=receipt['version'],**receipt['cache_fields'])
            ref=write_new(OUT/'capabilities'/f'{a["actor_id"].replace("/","__")}_{arm}.json',dict(schema='k2-fixed-actor-capability-v1',actor_id=a['actor_id'],partition='KX-dev',arm=arm,
                freeze=fref,model_contract=runtime['model_contract'],protocol=runtime_ref,frozen_cache_receipt=receipt,source_receipt=a['cache_receipt'],
                fixed_configuration_sha256=target_fingerprint(f['model']['path']),validation_windows=[w['window_id'] for w in windows if w['actor_id']==a['actor_id']],
                archival_evidence_expansion_permitted=False,models_updated=0,**FLAGS))
            caps.append(dict(actor_id=a['actor_id'],arm=arm,capability=ref))
    write_new(OUT/'capabilities.json',dict(protocol=runtime_ref,panel=panelref,entries=caps,template=generic))
    print('4 targets published; 8 B/C capabilities; 16 preregistered windows')

if __name__=='__main__':main()
