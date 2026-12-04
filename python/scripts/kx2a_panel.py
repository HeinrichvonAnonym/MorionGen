"""Register deterministic heldout windows and detached B/C geometry capabilities."""
import copy
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,ACTORS,AUTH_SHA,read,write,asset,verify,require_actor
from motiogen.evalkit.alignment.core.kx2a_protocol import midpoint_windows,validate_runtime_protocol
from motiogen.evalkit.alignment.core.handoff_contract import CACHE_FIELDS,FLAGS,cache_key,target_fingerprint
from motiogen.evalkit.alignment.kx2a_sources import grant_refs
from s7_publish_assets import template


def main():
    reg=read(OUT/'registration.json');frozen=read(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json')
    actors=[];windows=[];entries=[];selection=[]
    for actor in ACTORS:
        require_actor(actor);a=next(x for x in reg['actors'] if x['actor_id']==actor);grant_refs(actor,a)
        parent=OUT/actor.replace('/','__');freeze=read(parent/'selected_freeze.json');f=read(freeze)
        run=read(parent/'solve/result.json');records=[read(r) for r in run['records']]
        chosen=midpoint_windows(records);selection.append(dict(actor_id=actor,**chosen))
        if not chosen['coverage_complete']:
            write(OUT/'panel_coverage_failure.json',dict(selection=selection,no_replacement=True));raise ValueError('two_frozen_windows_unavailable')
        for ref in f['immutable_assets']:verify(ref)
        for key in ('model','certificate'):verify(a[key])
        evidence=write(parent/'target_evidence.json',dict(actor_id=actor,m_k_actor=f['model'],mapping=f['mapping'],head_neck_attachment=f['attachment'],
            projection=asset(parent/'solve/result.json'),signed_track='A',**FLAGS))
        hashes=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],f['attachment']['sha256'],f['mapping']['sha256'],
            frozen['contract']['sha256'],frozen['continuity_protocol']['sha256']]))
        receipt=write(parent/'frozen_actor_receipt.json',dict(actor_id=actor,version='v3.3',target_evidence=evidence,cache_fields=hashes,
            cache_key=cache_key(actor_id=actor,actor_version='v3.3',**hashes),**FLAGS))
        entries.append(dict(actor_id=actor,partition='heldout_test',state='target_ready',receipt=evidence,authorization_sha256=AUTH_SHA))
        actors.append(dict(actor_id=actor,partition='heldout_test',freeze=freeze,cache_receipt=receipt,foot_proxy=asset(parent/'foot_proxy_definition.json'),
            source_mapping=a['source_mapping'],source_model=a['model'],source_certificate=a['certificate'],
            validation_motions=[r['motion_id'] for r in a['motions'] if r['role']=='validation'],
            calibration_motion_ids=[r['motion_id'] for r in a['motions'] if r['role']=='calibration']))
        for row in chosen['windows']:
            index=next(i for i,r in enumerate(records) if r['motion_id']==row['motion_id']);r=records[index]
            source=read(parent/f'source/record_{index:03d}.json')
            assert source['motion_id']==r['motion_id'] and source['role']==r['role']=='validation'
            windows.append(dict(window_id=f'w{len(windows):03d}',actor_id=actor,motion_id=r['motion_id'],role='validation',bounds_s=row['bounds_s'],
                source=source['arrays'],reference_k=r['states'],k4_window_key=None,k4_routes={},
                selection='frozen S7 lexicographic validation midpoint fallback; no Benchmark task index access'))
    registry=write(OUT/'registry.json',dict(actors=entries,authorization_sha256=AUTH_SHA,**FLAGS))
    cfg=dict(frozen,baseline='814ecf5497ec7c617810efce91480382a23e5854',output_root=str(OUT),actors=list(ACTORS),windows=18,routes=144,workers=2,registry=registry,
        kx2a_authorization=asset(ROOT/'config/evalkit_osim_alignment_v1/kx2a_user_authorization_v1.json'),
        kx2a_signed_protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/kx2_blind_unsealing_protocol_v1.json'),
        scope_note='Signed Track A only. Historical stage-gate text names the 256-route Dev panel; this heldout panel has 144 routes under identical numerical gates.')
    validate_runtime_protocol(cfg,frozen);pref=write(OUT/'runtime_protocol.json',cfg)
    write(OUT/'panel.json',dict(protocol=pref,actors=actors,windows=windows,selection_ledger=selection,selected_before_K2=True,selected_using_errors=False))
    generic=template(cfg,OUT);caps=[]
    for a in actors:
        for arm,fref in [('B',generic),('C',a['freeze'])]:
            f=read(fref);receipt=copy.deepcopy(read(a['cache_receipt']))
            if arm=='B':
                receipt['version']='s7-template';receipt['cache_fields'].update(m_k_actor_sha256=f['model']['sha256'],head_neck_attachment_sha256=f['attachment']['sha256'],mapping_sha256=f['mapping']['sha256'])
                receipt['cache_key']=cache_key(actor_id=a['actor_id'],actor_version=receipt['version'],**receipt['cache_fields'])
            cap=write(OUT/'capabilities'/f'{a["actor_id"].replace("/","__")}_{arm}.json',dict(schema='k2-fixed-actor-capability-v1',actor_id=a['actor_id'],partition='heldout_test',
                arm=arm,freeze=fref,model_contract=cfg['model_contract'],protocol=pref,frozen_cache_receipt=receipt,source_receipt=a['cache_receipt'],
                fixed_configuration_sha256=target_fingerprint(f['model']['path']),validation_windows=[w['window_id'] for w in windows if w['actor_id']==a['actor_id']],
                archival_evidence_expansion_permitted=False,models_updated=0,kx2a_authorization_sha256=AUTH_SHA,**FLAGS))
            caps.append(dict(actor_id=a['actor_id'],arm=arm,capability=cap))
    write(OUT/'capabilities.json',dict(protocol=pref,entries=caps,template=generic))
    print('18 windows and 18 B/C capabilities registered before any K2 fit',flush=True)


if __name__=='__main__':main()
