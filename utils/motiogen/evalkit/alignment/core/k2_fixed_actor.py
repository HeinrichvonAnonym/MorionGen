"""D-only K2.0 capability, immutable geometry and causal current-frame API.

This deliberately does not call the archival full-evidence loader: that loader
opens calibration/validation trajectories. A pinned S7 capability contains only
frozen geometry, declarations and the already signed seven-hash identity.
Offline reference evaluation belongs to a different process, not this module.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import sys
import numpy as np
from ._io import read, verify_asset, identity
from .handoff_contract import (CACHE_FIELDS, FLAGS, CANONICAL_BODIES, cache_key,
    target_fingerprint, verify_model, HandoffRejected)
from .development_projection_v3 import DEV_ACTORS
from .actor_projection import Projector
from .actor_projection_v2 import bend
from .continuity_projection_v3_3 import ContinuityProjector
from ...k.actor_prior.fixed_settings import FORBIDDEN, validate_settings as legacy_guard

ROTATION_METHODS = ('ardy','chois','closd','dart','kimodo','primal')
POSITION_METHODS = ('motionlcm','omnicontrol')
METHODS = ROTATION_METHODS + POSITION_METHODS
CONTRACT_SHA = 'af1bc4dda6f923ec21072874de867a4d181c3da6e01b8d5a56d9e23de5a914c0'
CONTINUITY_SHA = 'e129d32379d7ac7125536037ed17307db45eeeae7fcfc4644041337428d7c3a6'
CURRENT_KEYS = frozenset(('time','frames','position_valid','rotation_valid'))
DISALLOWED = set(FORBIDDEN) | {'reference','truth','reference_bone_lengths','residual_hint',
    'calibrate','scale_model','unlock','range_extension','multi_start','candidates_pool'}


def validate_settings(settings):
    legacy_guard(settings)
    def check(value):
        if isinstance(value,dict):
            if DISALLOWED.intersection(value): raise HandoffRejected('forbidden_fixed_actor_setting')
            for item in value.values(): check(item)
        elif isinstance(value,(list,tuple)):
            for item in value: check(item)
    check(settings)
    if settings.get('mode','k2_0_fixed_actor')!='k2_0_fixed_actor' or set(settings)-{'mode','marker_registration'}:
        raise HandoffRejected('unregistered_solver_override')


def require_development(actor_id):
    # Reject before resolving or reading any actor-specific path.
    if actor_id not in DEV_ACTORS: raise HandoffRejected('sealed_or_uncertified_actor')


@dataclass(frozen=True)
class FixedCapability:
    actor_id: str
    arm: str
    freeze: dict
    model_contract: dict
    protocol: dict
    identity: str
    protected: tuple
    allowed_windows: tuple
    position_initialization: str = 'legacy_mask_safe'

    def verify(self):
        for ref in self.protected: verify_asset(ref)

    def check_output(self,path):
        p=Path(path)
        for ref in self.protected:
            original=Path(ref['path'])
            if p.resolve()==original.resolve() or (p.exists() and p.samefile(original)):
                raise HandoffRejected('immutable_output_alias')
        if p.exists(): raise FileExistsError(p)


def load_capability(ref, *, actor_id, window_id, method, protocol_ref):
    """All trust roots are supplied as path + expected content hash.

    No source arrays, A model, calibration data, prior residuals or R_K are read.
    The offline publication step checks the source-certificate side of the
    seven-hash receipt; runtime checks its pinned identity and all target bytes.
    """
    require_development(actor_id)
    if method not in METHODS: raise HandoffRejected('uncertified_representation')
    protocol=read(protocol_ref); cap=read(ref)
    if (protocol['contract']['sha256']!=CONTRACT_SHA or protocol['continuity_protocol']['sha256']!=CONTINUITY_SHA
            or cap['schema']!='k2-fixed-actor-capability-v1' or cap['actor_id']!=actor_id
            or cap['protocol']!=protocol_ref or cap['partition']!='development'
            or window_id not in cap['validation_windows'] or cap['arm'] not in ('B','C')):
        raise HandoffRejected('capability_identity')
    if cap['model_contract']!=protocol['model_contract'] or any(cap.get(k) is not v for k,v in FLAGS.items()):
        raise HandoffRejected('fixed_contract_or_global_flags_changed')
    frozen=read(cap['freeze']); receipt=cap['frozen_cache_receipt']
    original=read(cap['source_receipt'])
    registry=read(protocol['registry']);entries=[r for r in registry['actors'] if r['actor_id']==actor_id]
    if len(entries)!=1 or entries[0]['state']!='target_ready' or entries[0]['partition']!='development':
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


def domain_diagnostic(current):
    """D geometric bend, never bounded q or a reference-dependent selector."""
    p=current['frames'][...,:3,3]; mask=current['position_valid']; values=[]; valid=[]
    for ids in ((9,11,13),(10,12,14)):
        a,b,c=(p[:,i] for i in ids); ok=mask[:,ids].all(1)
        ok &= (np.linalg.norm(b-a,axis=1)>1e-12)&(np.linalg.norm(c-b,axis=1)>1e-12)
        values.append(np.where(ok,bend(a,b,c),np.nan));valid.append(ok)
    angle=np.stack(values,1); visible=np.stack(valid,1)
    return dict(input_geometric_knee_deg=angle,input_geometric_knee_valid=visible,
        outside_musculoskeletal_domain=np.any((angle>140)&visible,axis=1),
        domain_diagnostic_complete=visible.all(1))


class FixedActorSolver:
    """Streaming only: the optimizer cannot accept R or a future-frame array."""
    def __init__(self,capability,method,settings=None):
        validate_settings(settings or {})
        if method not in METHODS: raise HandoffRejected('uncertified_representation')
        capability.verify(); self.capability=capability;self.method=method
        self.projector=Projector(capability.freeze,dict(model_contract=capability.model_contract,
            solver=dict(orientation_lever_m=.1,position_RMS_target_m=.02,observable_rotation_RMS_target_deg=5)))
        self.solver=ContinuityProjector(self.projector,capability.protocol)
        if capability.position_initialization=='current_D_geometry_v2':
            from .k2_position_initialization import PositionGeometrySeed
            self.position_solver=ContinuityProjector(self.projector,capability.protocol)
            seed=PositionGeometrySeed(self.projector)
            self.position_solver.p=seed;self.position_solver.base.p=seed

    def step(self,window_ids,current):
        return self.step_routes(window_ids,window_ids,[self.method]*len(window_ids),current)

    def step_routes(self,route_ids,window_ids,methods,current):
        """Numerical batching only; each route retains its own causal state."""
        if set(current)!=CURRENT_KEYS: raise HandoffRejected('D_only_current_frame_required')
        if len(route_ids)!=len(window_ids) or len(methods)!=len(window_ids) or any(m not in METHODS for m in methods):
            raise HandoffRejected('unregistered_representation_route')
        if any(w not in self.capability.allowed_windows for w in window_ids): raise HandoffRejected('unregistered_validation_window')
        position_rows=np.array([m in POSITION_METHODS for m in methods])
        if np.any(current['rotation_valid'][position_rows]):
            raise HandoffRejected('position_only_full_rotation_forbidden')
        if not hasattr(self,'routes'):self.routes={}
        for key,w,m in zip(route_ids,window_ids,methods):
            if key in self.routes and self.routes[key]!=(w,m):raise HandoffRejected('route_identity_changed')
            self.routes[key]=(w,m)
        if not hasattr(self,'position_solver') or not position_rows.any():
            out=self.solver.step(route_ids,current)
        else:
            out={}
            for selected,solver in ((~position_rows,self.solver),(position_rows,self.position_solver)):
                ids=np.flatnonzero(selected)
                if not len(ids):continue
                batch=solver.step([route_ids[i] for i in ids],{k:v[ids] for k,v in current.items()})
                for k,v in batch.items():
                    if k not in out:out[k]=np.empty((len(route_ids),)+v.shape[1:],dtype=v.dtype)
                    out[k][ids]=v
        out.update(domain_diagnostic(current))
        return out

    def close(self): self.capability.verify()


def architecture_channels(method):
    if method not in METHODS: raise HandoffRejected('uncertified_representation')
    return dict(native_kinematics=method in ROTATION_METHODS,
        native_knee_clipped=False,mechanical_projection=True,
        axial_twist_observed=method in ROTATION_METHODS,**FLAGS)


class RuntimeReadSeal:
    """Process-local exact file allowlist for D-only execution, including aliases.

    Install after importing dependencies and validating immutable geometry. The
    native engine only receives the previously validated model pathname. This
    audit hook governs Python file opens; it is not an OS sandbox claim.
    """
    def __init__(self,read_paths=(),output_root=None):
        self.allowed={Path(p).resolve() for p in read_paths}
        self.output=None if output_root is None else Path(output_root).resolve()
        self.active=False;self.opens=[];self.denials=[]
        sys.addaudithook(self._audit)

    def _audit(self,event,args):
        if not self.active or event!='open' or isinstance(args[0],int):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        writing=bool(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT))
        allowed=(self.output is not None and path.is_relative_to(self.output)) if writing else path in self.allowed
        if not allowed:
            self.denials.append(str(path));raise PermissionError('D_only_file_capability_denied: '+str(path))
        self.opens.append(dict(path=str(path),write=writing))

    def __enter__(self):self.active=True;return self
    def __exit__(self,*args):self.active=False
