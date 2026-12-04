"""The explicitly authorized 16-Dev scope; old two-pilot APIs stay unchanged."""
from pathlib import Path
import copy
import numpy as np
from ._io import read,asset,verify_asset,write_new
from .pilot_access import PilotAccess
from .handoff_contract import authorize_source,CANONICAL_BODIES,FLAGS,request_actor,CACHE_FIELDS,HandoffRejected,verify_model
from .actor_projection_v2 import proper_rotation
from .partitions import official_partition

DEV_ACTORS=tuple('bvh/'+x for x in ('AirplaneRiveting/S01','AirplaneRiveting/S02','LAB/S2','LAB/S4','LAB/S5','LAB/S6','LAB/S9','LAB/S10',
    'MasticCultivation/S01','MasticCultivation/S02','SlikWeaving/S01'))+tuple('andy/'+x for x in ('2274','3327','5319','5521','8410'))
PROTOCOL_SHA='4784a9f14d5a160742c0fcd60ec728dd59bb08d32e6f75c2806e5032a4072594'


def validate_protocol(config_ref):
    cfg=read(config_ref);old=read(cfg['causal_protocol'])
    if cfg['schema']!='s6-16dev-projection-v3' or cfg['actors']!=list(DEV_ACTORS) or cfg['group']!='g1_locked_causal':raise ValueError('Unregistered v3 scope')
    if cfg['causal_protocol']['sha256']!=PROTOCOL_SHA or old['groups'][cfg['group']]!={'variant':'subtalar_locked','neutral_prior':False}:raise ValueError('Frozen G1 protocol changed')
    return cfg


class DevelopmentAccess(PilotAccess):
    def __init__(self,registration_ref,actor_id,audit_path):
        if actor_id not in DEV_ACTORS:raise PermissionError('sixteen_development_only')
        self.registration_ref=registration_ref;self.registration=read(registration_ref);self.actor_id=actor_id
        cfg=validate_protocol(self.registration['protocol']);contract=read(self.registration['source_contract'])
        expected={r['actor_id'] for r in contract['allowlist'] if r['partition']=='development'}
        if expected!=set(DEV_ACTORS):raise PermissionError('admitted_development_scope_changed')
        self.actor=next(r for r in self.registration['actors'] if r['actor_id']==actor_id)
        if self.actor['partition']!='development' or official_partition(read(self.registration['official_split']),self.actor['source_id'],actor_id)!='development':raise PermissionError('heldout_test_sealed')
        row=next(r for r in contract['allowlist'] if r['actor_id']==actor_id)
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        if set(self.rows)!=set(row['motions']) or len(self.rows)!=len(self.actor['motions']):raise PermissionError('registered_motion_scope_changed')
        if any(r['role'] not in ('calibration','validation') for r in self.rows.values()):raise PermissionError('registered_motion_roles_changed')
        if sum(r['role']=='calibration' for r in self.rows.values())!=2:raise ValueError('Exactly two calibration motions')
        authorize_source(self.registration['source_contract'],self.actor['source_id'],actor_id,next(iter(self.rows)))
        binding=read(row['certificate'])['binding']
        if self.actor['certificate']!=row['certificate'] or self.actor['gate']!=row['gate'] or any(self.actor[k]!=binding[k] for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation')):
            raise PermissionError('registered_source_identity_changed')
        source=read(binding['source_validation'])
        actual_cal={m for m,r in self.rows.items() if r['role']=='calibration'}
        if self.actor['source_id']=='collaborate_bvh':
            required=set(sorted(self.rows)[:2]);original={r['member']:r for r in source['recordings']}
            if any(r['payload_sha256']!=original[m]['sha256'] or r['expected_frames']!=original[m]['all_source_frames'] for m,r in self.rows.items()):raise PermissionError('registered_source_identity_changed')
        else:
            original={r['motion']:(r['role'],ref) for r,ref in zip(source['original_roles'],source['records']) if r['motion'] in self.rows}
            required={m for m,(role,_) in original.items() if role=='calibration'}
            masks={r['motion']:r['mask'] for r in read(binding['observability'])['records'] if r['motion'] in self.rows}
            if any(r['record']!=original[m][1] or r['record'] not in source['retained_records'] or r['observability_mask']!=masks[m] for m,r in self.rows.items()):raise PermissionError('registered_source_identity_changed')
        if actual_cal!=required:raise PermissionError('registered_calibration_roles_changed')
        self._phase='calibration';self._freeze_ref=None;self.audit=Path(audit_path)
        if not self.audit.resolve().is_relative_to(Path(registration_ref['path']).resolve().parent):raise PermissionError('external_audit_only')
        self.audit.parent.mkdir(parents=True,exist_ok=True);self.seen={};self.data_refs={}


def calibrate_nonfoot_frames(records,expected):
    """Exactly v2's non-foot equal-motion SO(3) mean; v1 feet stay identity."""
    if len(records)!=2 or len(set(expected))!=2 or {r['motion_id'] for r in records}!=set(expected) or any(r['role']!='calibration' for r in records):raise PermissionError('exact_two_calibration_motions_required')
    segments={}
    for j,name in enumerate(CANONICAL_BODIES):
        if name in ('Head','LFoot','RFoot'):
            segments[name]=dict(rotation=np.eye(3).tolist(),status='inherited_v1_foot' if name.endswith('Foot') else 'independent_head_pose',counts=[0,0]);continue
        H=np.zeros((3,3));counts=[]
        for r in records:
            valid=r['rotation_valid'][:,j];counts.append(int(valid.sum()))
            if valid.any():H+=(r['v1_target'][valid,j,:3,:3].transpose(0,2,1)@r['frames'][valid,j,:3,:3]).mean(0)/2
        C,s=proper_rotation(H) if all(counts) else (np.eye(3),np.zeros(3))
        segments[name]=dict(rotation=C.tolist(),counts=counts,singular_values=s.tolist(),status='calibrated_observable_tracking_SO3' if all(counts) else 'inherited_unobservable_full_rotation')
    return dict(schema='fixed-nonfoot-local-frames-v3',calibration_motions=list(expected),motion_weights=[.5,.5],validation_frames_used=0,segments=segments,physical_joint_axes_changed=False)


def freeze_readout(output,actor,geometry_ref,conventions,registration,reuse=False):
    """New version/path identity, byte-identical physical geometry and locks."""
    output=Path(output).resolve()
    if actor not in DEV_ACTORS or not output.is_relative_to(Path(registration['path']).resolve().parent):raise PermissionError('v3_external_output_and_development_scope_only')
    reg=read(registration);old=read(geometry_ref);row=next(r for r in reg['actors'] if r['actor_id']==actor)
    required={m['motion_id'] for m in row['motions'] if m['role']=='calibration'}
    if old['actor_id']!=actor or not old['frozen'] or set(old['calibration_motions'])!=required:raise PermissionError('v3_geometry_calibration_identity')
    if not reuse and (set(conventions['calibration_motions'])!=required or conventions['validation_frames_used']!=0):raise PermissionError('v3_readout_calibration_identity')
    verify_asset(old['model'])
    if verify_model(old['model']['path'],read(reg['model_contract'])):raise PermissionError('v3_native_domain_and_locks_required')
    output.mkdir(parents=True,exist_ok=False)
    modelpath=output/'M_K_actor.osim';verify_asset(old['model']);modelpath.write_bytes(Path(old['model']['path']).read_bytes());model=asset(modelpath)
    mapping=copy.deepcopy(read(old['mapping']));head=copy.deepcopy(read(old['attachment']))
    if reuse:
        cref=write_new(output/'local_frame_conventions.json',dict(inherited_frozen_nonfoot_and_v1_foot=True,source=geometry_ref,calibration_motions=old['calibration_motions'],validation_frames_used=0))
    else:
        cref=write_new(output/'local_frame_conventions.json',conventions)
        for name,spec in mapping['segments'].items():
            frame=np.array(spec['local_frame']);frame[:3,:3]=frame[:3,:3]@np.array(conventions['segments'][name]['rotation']);spec['local_frame']=frame.tolist()
        C=np.array(conventions['segments']['Thorax']['rotation']);neck=np.array(head['parameters']['thorax_to_neck']);neck[:3,3]=C.T@neck[:3,3];head['parameters']['thorax_to_neck']=neck.tolist()
    mapping.update(m_k_actor=model,version='v3',local_frame_calibration=cref,foot_frame_policy='v1 local frame; no foot Wahba',independent_axial_rotation_promoted=False)
    head.update(m_k_actor=model,version='v3');head['provenance'].update(v3_source=geometry_ref,v3_conventions=cref,geometry_recalibrated=False)
    mr=write_new(output/'canonical_mapping.json',mapping);hr=write_new(output/'head_neck_attachment.json',head)
    pr=write_new(output/'parameter_sources.json',dict(actor_id=actor,version='v3',geometry_source=geometry_ref,local_frame_source=cref,
        calibrated=['two-motion source segment lengths and anchor means inherited from geometry source','observable non-foot readout frames'],
        inherited=['native joint axes and knee functions','mass, inertia and muscle paths; not qualified','v1 foot frames'],
        locked=['all original locked coordinates including subtalar'],calibration_motions=old['calibration_motions'],noncalibration_records_used=0,reused_pilot_geometry=reuse,**FLAGS))
    return write_new(output/'freeze.json',dict(actor_id=actor,version='v3',variant='subtalar_locked',frozen=True,model=model,attachment=hr,mapping=mr,provenance=pr,
        calibration_motions=old['calibration_motions'],registration=registration,immutable_assets=[model,hr,mr,pr,cref,geometry_ref],noncalibration_records_used=0,**FLAGS))


def verify_final_receipt(target,receipt_ref):
    """Detached final receipt avoids a registry/contract/receipt hash cycle."""
    r=read(receipt_ref)
    fields=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,target.model.sha256,
        target.attachment.sha256,target.mapping.sha256,target.admission.contract.sha256,target.solver_config.sha256]))
    if (r['actor_id']!=target.admission.actor_id or r['version']!='v3' or r['target_evidence']!=target.receipt.as_dict()
            or r['cache_fields']!=fields or r['cache_key']!=target.cache_identity):raise HandoffRejected('v3_cache_receipt_identity')
    return r


def request_v3_actor(contract_ref,source_id,actor_id,motion_id,solver_config):
    doc=read(contract_ref)
    if doc.get('actor_version')!='v3' or doc.get('development_projection_actors')!=list(DEV_ACTORS) or doc.get('solver_identity')!=solver_config:
        raise HandoffRejected('v3_protocol_identity')
    validate_protocol(solver_config)
    return request_actor(contract_ref,source_id,actor_id,motion_id,actor_version='v3',solver_config=solver_config)
