"""One preregistered change: root/whole-person masks define global segments.

The v3.1 state machine, safe initialization, G1 objective, holding semantics and
offline segment derivative implementation are reused without numerical changes.
"""
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from ._io import read,verify_asset
from . import continuity_projection_v3_1 as previous
from .development_projection_v3 import DEV_ACTORS

PRIOR_PROTOCOL_SHA='9c8977d996434a95f8696a49857652fecb19f2e6af2b847e63c5a86e730c2a9a'
PRIOR_CONTRACT_SHA='5279a493c5ab0fe2d7725e3fd88b4528aba52cd672ce0ecb9121e812aad664e3'
MASK_CHANNELS=['any_observation','pelvis_position_valid','pelvis_rotation_valid']
REASONS=('root_or_whole_person_mask_change',*previous.REASONS[1:])


def validate_protocol(ref):
    cfg=read(ref)
    if cfg['schema']!='s6-root-break-refresh-v3.2' or cfg['version']!='v3.2' or cfg['v3_1_protocol']['sha256']!=PRIOR_PROTOCOL_SHA or cfg['v3_1_contract']['sha256']!=PRIOR_CONTRACT_SHA:
        raise PermissionError('unregistered_v3_2_protocol')
    old=previous.validate_protocol(cfg['v3_1_protocol'])
    changed={'schema','version','baseline','output_root'}
    if any(cfg.get(k)!=v for k,v in old.items() if k not in changed):raise PermissionError('v3_2_only_mask_rule_may_change')
    if (cfg['mask_break']['channels']!=MASK_CHANNELS or cfg['reuse']['always_rerun_actors']!=list(DEV_ACTORS[11:])
            or cfg['reuse']['expected_bvh_motions']!=855 or cfg['reuse']['expected_bvh_events']!=791):raise PermissionError('v3_2_scope_changed')
    return cfg


def source_break(old,current):
    bits=previous.source_break(old,current)
    obs=lambda r:bool(r['position_valid'].any() or r['rotation_valid'].any())
    mask=(obs(old)!=obs(current) or old['position_valid'][0]!=current['position_valid'][0]
          or old['rotation_valid'][0]!=current['rotation_valid'][0])
    return (bits&~1)|int(mask)


class ContinuityProjector(previous.ContinuityProjector):
    protocol_validator=staticmethod(validate_protocol)
    break_detector=staticmethod(source_break)


def source_events(record):
    """Offline vectorized independent checker; never used by the online solver."""
    t=record['time'];dt=np.diff(t);pv=record['position_valid'];rv=record['rotation_valid'];T=record['frames']
    if not np.isfinite(t).all() or np.any(dt<=0):raise ValueError('Noncausal source clock')
    observed=pv.any(1)|rv.any(1)
    mask=(observed[1:]!=observed[:-1])|(pv[1:,0]!=pv[:-1,0])|(rv[1:,0]!=rv[:-1,0])
    root=np.zeros(len(dt),bool);valid=pv[:-1,0]&pv[1:,0]
    distance=np.linalg.norm(T[1:,0,:3,3][valid]-T[:-1,0,:3,3][valid],axis=1)
    root[valid]=(distance>.5)&(distance/dt[valid]>15)
    valid=rv[:-1]&rv[1:];angles=np.full(valid.shape,np.nan)
    if valid.any():
        a=T[:-1,:,:3,:3][valid];b=T[1:,:,:3,:3][valid]
        angles[valid]=np.degrees(Rotation.from_matrix(a.transpose(0,2,1)@b).magnitude())
    pelvis=(angles[:,0]>60)&(angles[:,0]/dt>1000)
    coherent=np.sum((angles>90)&(angles/dt[:,None]>2000),axis=1)>=3
    bits=np.r_[0,mask.astype(np.uint8)|(root.astype(np.uint8)<<1)|(pelvis.astype(np.uint8)<<2)|(coherent.astype(np.uint8)<<3)].astype(np.uint8)
    return dict(time=t,source_break=bits!=0,source_break_reasons=bits,observed=observed)


def paired_source_audit(ledger,source,events_ref):
    verify_asset(events_ref)
    events=source_events(source)
    with np.load(events_ref['path'],allow_pickle=False) as z:
        for key,value in events.items():
            np.testing.assert_array_equal(value,z[key]);np.testing.assert_array_equal(value,ledger[key])
        old=z['v3_1_source_break_reasons'];same=np.array_equal(old,events['source_break_reasons'])
    bits=events['source_break_reasons']
    return dict(registered_events=events_ref,all_events_identical=True,v3_1_events_identical=bool(same),source_breaks=int(np.count_nonzero(bits)),
        old_v3_1_source_breaks=int(np.count_nonzero(old)),removed_peripheral_mask_edges=int(np.sum((old!=0)&(bits==0))),
        reasons={key:int(np.sum((bits&(1<<i))!=0)) for i,key in enumerate(REASONS)})


def validate_reuse(receipt_ref):
    """Fail closed on identity/hash changes; never compute projection/FK/ID."""
    r=read(receipt_ref)
    if (r['actor_id'] not in DEV_ACTORS[:11] or not r['all_events_identical'] or r['projection_calls']!=0
            or r['native_readback_calls']!=0 or r['new_ID_calls']!=0):raise PermissionError('v3_2_unproven_reuse')
    check=read(r['event_check'])
    if check['actor_id']!=r['actor_id'] or not check['all_events_identical'] or check['motions']!=r['motions']:raise PermissionError('v3_2_reuse_event_identity')
    for ref in [r['previous_audit'],r['previous_solve'],r['freeze'],*r['inputs_and_geometry']]:verify_asset(ref)
    old=read(r['previous_audit'])
    if old['actor_id']!=r['actor_id'] or old['frames']!=check['frames'] or old['freeze']!=r['freeze']:raise PermissionError('v3_2_reuse_actor_identity')
    for ref in check['records']:
        row=read(ref);verify_asset(row['events']);verify_asset(row['previous_states']);verify_asset(row['source_cache'])
        if not row['all_events_identical']:raise PermissionError('v3_2_reuse_mismatched_event')
        with np.load(row['events']['path'],allow_pickle=False) as events, np.load(row['previous_states']['path'],allow_pickle=False) as prior:
            for key in ('time','source_break','source_break_reasons','observed'):np.testing.assert_array_equal(events[key],prior[key])
    return r


def request_v3_2_actor(contract_ref,source_id,actor_id,motion_id,solver_config):
    from .handoff_contract import request_actor,HandoffRejected
    doc=read(contract_ref);cfg=validate_protocol(solver_config)
    if (doc.get('actor_version')!='v3.2' or doc.get('development_projection_actors')!=list(DEV_ACTORS)
            or doc.get('solver_identity')!=solver_config or doc.get('reused_geometry_contract')!=cfg['v3_contract']
            or doc.get('previous_projection_contract')!=cfg['v3_1_contract']
            or doc.get('reused_projection_run_roots')!=[str(Path(cfg['v3_1_registration']['path']).parent)]):raise HandoffRejected('v3_2_protocol_identity')
    target=request_actor(contract_ref,source_id,actor_id,motion_id,actor_version='v3.2',solver_config=solver_config)
    receipt=read(target.receipt.as_dict())
    check=read(receipt['source_event_check'])
    if check['actor_id']!=actor_id or check['protocol']!=solver_config:raise HandoffRejected('v3_2_source_event_identity')
    if receipt.get('projection_mode')=='reused_v3_1':
        reuse=validate_reuse(receipt['reused_projection'])
        if reuse['event_check']!=receipt['source_event_check'] or reuse['actor_id']!=actor_id:raise HandoffRejected('v3_2_reuse_identity')
    elif receipt.get('projection_mode')!='rerun' or (actor_id in DEV_ACTORS[:11] and check['all_events_identical']):
        raise HandoffRejected('v3_2_execution_scope')
    return target


def verify_final_receipt(target,receipt_ref):
    from .handoff_contract import CACHE_FIELDS,HandoffRejected
    r=read(receipt_ref)
    hashes=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,target.model.sha256,
        target.attachment.sha256,target.mapping.sha256,target.admission.contract.sha256,target.solver_config.sha256]))
    if (r['actor_id']!=target.admission.actor_id or r['version']!='v3.2' or r['geometry_version']!='v3'
            or r['target_evidence']!=target.receipt.as_dict() or r['cache_fields']!=hashes or r['cache_key']!=target.cache_identity):
        raise HandoffRejected('v3_2_cache_receipt_identity')
    return r
