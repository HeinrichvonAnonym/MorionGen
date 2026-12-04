"""Track A identity adapter for the unchanged S7 fixed-capability checks.

The only changed acceptance fields are the signed actor allowlist and the true
heldout partition. All geometry, seven-hash, lock, domain and solver checks are
copied verbatim from the frozen loader. No motion arrays are expanded here.
"""
from .core.k2_fixed_actor import (METHODS,CONTRACT_SHA,CONTINUITY_SHA,CACHE_FIELDS,FLAGS,
    CANONICAL_BODIES,cache_key,target_fingerprint,verify_model,HandoffRejected,
    FixedCapability,identity)
from .kx2a_access import ROOT,AUTH_SHA,require_actor,read
from .core.kx2a_protocol import validate_runtime_protocol


def load_capability(ref, *, actor_id, window_id, method, protocol_ref):
    """All trust roots are supplied as path + expected content hash.

    No source arrays, A model, calibration data, prior residuals or R_K are read.
    The offline publication step checks the source-certificate side of the
    seven-hash receipt; runtime checks its pinned identity and all target bytes.
    """
    require_actor(actor_id)
    if method not in METHODS: raise HandoffRejected('uncertified_representation')
    protocol=read(protocol_ref); cap=read(ref)
    validate_runtime_protocol(protocol,read(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json'))
    if cap['kx2a_authorization_sha256']!=AUTH_SHA:raise HandoffRejected('unsigned_track_A_capability')
    if (protocol['contract']['sha256']!=CONTRACT_SHA or protocol['continuity_protocol']['sha256']!=CONTINUITY_SHA
            or cap['schema']!='k2-fixed-actor-capability-v1' or cap['actor_id']!=actor_id
            or cap['protocol']!=protocol_ref or cap['partition']!='heldout_test'
            or window_id not in cap['validation_windows'] or cap['arm'] not in ('B','C')):
        raise HandoffRejected('capability_identity')
    if cap['model_contract']!=protocol['model_contract'] or any(cap.get(k) is not v for k,v in FLAGS.items()):
        raise HandoffRejected('fixed_contract_or_global_flags_changed')
    frozen=read(cap['freeze']); receipt=cap['frozen_cache_receipt']
    original=read(cap['source_receipt'])
    registry=read(protocol['registry']);entries=[r for r in registry['actors'] if r['actor_id']==actor_id]
    if len(entries)!=1 or entries[0]['state']!='target_ready' or entries[0]['partition']!='heldout_test':
        raise HandoffRejected('target_not_ready')
    evidence=read(entries[0]['receipt'])
    if original['target_evidence']!=entries[0]['receipt'] or original['actor_id']!=actor_id:
        raise HandoffRejected('frozen_receipt_identity')
    if cap['arm']=='C' and (receipt!=original or any(frozen[k]!=evidence[v] for k,v in
            [('model','m_k_actor'),('attachment','head_neck_attachment'),('mapping','mapping')])):
        raise HandoffRejected('frozen_geometry_identity')
    if cap['arm']=='B' and any(receipt['cache_fields'][k]!=original['cache_fields'][k] for k in
            ('actor_cert_sha256','m_a_native_sha256','contract_sha256','solver_config_sha256')):
        raise HandoffRejected('template_source_identity')
    hashes=receipt['cache_fields']
    if set(hashes)!=set(CACHE_FIELDS): raise HandoffRejected('incomplete_cache_identity')
    if cache_key(actor_id=actor_id,actor_version=receipt['version'],**hashes)!=receipt['cache_key']:
        raise HandoffRejected('cache_identity_changed')
    expected=dict(m_k_actor_sha256=frozen['model']['sha256'],head_neck_attachment_sha256=frozen['attachment']['sha256'],
        mapping_sha256=frozen['mapping']['sha256'],contract_sha256=CONTRACT_SHA,solver_config_sha256=CONTINUITY_SHA)
    if any(hashes[k]!=v for k,v in expected.items()): raise HandoffRejected('cache_target_identity_changed')
    if cap['arm']=='C' and (frozen['actor_id']!=actor_id or frozen['version']!='v3'):
        raise HandoffRejected('wrong_actor_geometry')
    if not frozen['frozen'] or frozen['variant']!='subtalar_locked': raise HandoffRejected('unfrozen_or_unlocked_target')
    domain=read(cap['model_contract'])
    if verify_model(frozen['model']['path'],domain): raise HandoffRejected('native_domain_or_lock_changed')
    if target_fingerprint(frozen['model']['path'])!=cap['fixed_configuration_sha256']:
        raise HandoffRejected('fixed_geometry_changed')
    attachment=read(frozen['attachment']); mapping=read(frozen['mapping'])
    if (attachment['m_k_actor']!=frozen['model'] or mapping['m_k_actor']!=frozen['model']
            or attachment['fixed'] is not True or attachment['estimated_per_motion'] is not False
            or set(mapping['segments'])!=set(CANONICAL_BODIES)):
        raise HandoffRejected('attachment_or_mapping_identity')
    if list(mapping['segments'])!=list(CANONICAL_BODIES):
        raise HandoffRejected('canonical_segment_order')
    protected=(ref,protocol_ref,cap['freeze'],cap['model_contract'],frozen['model'],frozen['mapping'],frozen['attachment'])
    result=FixedCapability(actor_id,cap['arm'],cap['freeze'],cap['model_contract'],protocol['continuity_protocol'],
        identity(dict(seven_hash_key=receipt['cache_key'],s7_protocol=protocol_ref['sha256'],capability=ref['sha256'])),
        protected,tuple(cap['validation_windows']),protocol.get('position_initialization','legacy_mask_safe'))
    if result.position_initialization not in ('legacy_mask_safe','current_D_geometry_v2'):
        raise HandoffRejected('unregistered_position_initialization')
    result.verify()
    return result
