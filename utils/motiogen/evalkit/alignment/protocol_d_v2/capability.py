"""Versioned, content-pinned v2 capability; historical loaders are unchanged."""
from ..artifacts import write_new, identity, verify_asset
from ..core._io import read
from ..core.handoff_contract import CACHE_FIELDS, cache_key, HandoffRejected, verify_model
from ..core.k2_fixed_actor import FixedCapability, FixedActorSolver, METHODS, CONTINUITY_SHA, validate_settings
from ..core.continuity_projection_v3_3 import ContinuityProjector
from .calibration import AnatomicalProjector, IDS
from ..core.continuity_projection_v3_1 import MaskSafeProjector, safe_observation
import numpy as np
from .access import require_actor
from . import VERSION


def publish(path, *, actor, freeze, source_registration, protocol, solver, windows):
    require_actor(actor)
    if solver['sha256']!=CONTINUITY_SHA:raise HandoffRejected('frozen_solver_required')
    f=read(freeze);reg=read(source_registration);a=next(a for a in reg['actors'] if a['actor_id']==actor)
    if f['version']!=VERSION or f['protocol']!=protocol:raise HandoffRejected('v2_freeze_required')
    hashes=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],
        f['attachment']['sha256'],f['mapping']['sha256'],protocol['sha256'],solver['sha256']]))
    return write_new(path,dict(schema=VERSION+'-capability',version=VERSION,actor_id=actor,freeze=freeze,
        source_registration=source_registration,protocol=protocol,solver=solver,model_contract=reg['model_contract'],
        allowed_windows=list(windows),cache_fields=hashes,
        cache_key=cache_key(actor_id=actor,actor_version=VERSION,**hashes)))


def load(ref, *, actor, freeze, protocol, source_registration, method, window):
    require_actor(actor)
    if method not in METHODS:raise HandoffRejected('unregistered_method')
    cap=read(ref);f=read(freeze);reg=read(source_registration)
    if cap.get('solver',{}).get('sha256')!=CONTINUITY_SHA:raise HandoffRejected('frozen_solver_required')
    if (cap['schema']!=VERSION+'-capability' or cap['version']!=VERSION or cap['actor_id']!=actor
            or cap['freeze']!=freeze or cap['protocol']!=protocol or cap['source_registration']!=source_registration
            or f['version']!=VERSION or f['actor_id']!=actor or f['protocol']!=protocol or not f['frozen']):
        raise HandoffRejected('v2_capability_identity')
    if window not in cap['allowed_windows']:raise HandoffRejected('unregistered_window')
    a=next(a for a in reg['actors'] if a['actor_id']==actor)
    expected=dict(zip(CACHE_FIELDS,[a['certificate']['sha256'],a['model']['sha256'],f['model']['sha256'],
        f['attachment']['sha256'],f['mapping']['sha256'],protocol['sha256'],cap['solver']['sha256']]))
    if cap['cache_fields']!=expected or cap['cache_key']!=cache_key(actor_id=actor,actor_version=VERSION,**expected):
        raise HandoffRejected('v2_cache_identity')
    if cap['model_contract']!=reg['model_contract'] or verify_model(f['model']['path'],read(reg['model_contract'])):
        raise HandoffRejected('model_domain_changed')
    protected=(ref,freeze,protocol,source_registration,cap['solver'],reg['model_contract'],*f['immutable_assets'])
    result=FixedCapability(actor,'C',freeze,reg['model_contract'],cap['solver'],identity(expected),protected,tuple(cap['allowed_windows']))
    result.verify();return result


class AnatomicalMaskSafeProjector(MaskSafeProjector):
    def initialize(self,record):
        corrected=safe_observation(record)
        for name in self.p.mapping['segments']:
            j=IDS[name]
            if name=='Head':continue
            L=np.asarray(self.p.mapping['segments'][name]['local_frame'])
            corrected['frames'][:,j]=corrected['frames'][:,j]@np.linalg.inv(L)
            if np.any(L[:3,3]):
                corrected['position_valid'][:,j] &= corrected['rotation_valid'][:,j]
        return super().initialize(corrected)


def anatomical_continuity(projector,solver_ref):
    solver=ContinuityProjector(projector,solver_ref)
    solver.p=AnatomicalMaskSafeProjector(projector)
    solver.base.p=solver.p
    return solver


class AnatomicalFixedActorSolver(FixedActorSolver):
    """Reuse the frozen streaming optimizer and route checks, adapting only frames."""
    def __init__(self,capability,method,settings=None):
        validate_settings(settings or {})
        if method not in METHODS:raise HandoffRejected('uncertified_representation')
        capability.verify();self.capability=capability;self.method=method
        self.projector=AnatomicalProjector(capability.freeze,dict(model_contract=capability.model_contract,
            solver=dict(orientation_lever_m=.1,position_RMS_target_m=.02,observable_rotation_RMS_target_deg=5)))
        self.solver=anatomical_continuity(self.projector,capability.protocol)
