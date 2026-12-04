"""Track A source identity and calibration seal around frozen source mechanics."""
from pathlib import Path
from .kx2a_access import require_actor,grant,grant_bvh_archive
from .core._io import read,verify_asset
from .core.pilot_access import PilotAccess
from .projection_sources import ProjectionSource
from .projection_sources_v3 import DevelopmentSource,foot_proxy


def grant_refs(actor,value):
    require_actor(actor)
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:grant(actor,value)
        else:
            for v in value.values():grant_refs(actor,v)
    elif isinstance(value,list):
        for v in value:grant_refs(actor,v)


class BlindAccess(PilotAccess):
    def __init__(self,registration_ref,actor_id,audit_path):
        require_actor(actor_id)
        self.registration_ref=registration_ref;self.registration=read(registration_ref);self.actor_id=actor_id
        self.actor=next(r for r in self.registration['actors'] if r['actor_id']==actor_id)
        if self.actor['partition']!='heldout_test' or self.registration['authorized_track']!='A':raise PermissionError('blind_partition_required')
        grant_refs(actor_id,self.actor)
        if self.actor['source_id']=='collaborate_bvh':grant_bvh_archive(actor_id,self.actor['archive_ref'])
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        if len(self.rows)!=len(self.actor['motions']) or sum(r['role']=='calibration' for r in self.rows.values())!=2:
            raise ValueError('unique_motion_denominator_and_two_calibration_records')
        self._phase='calibration';self._freeze_ref=None;self.audit=Path(audit_path)
        if not self.audit.is_relative_to(Path(registration_ref['path']).parent):raise PermissionError('external_actor_audit_only')
        self.audit.parent.mkdir(parents=True,exist_ok=True);self.seen={};self.data_refs={}

    def record(self,motion,ref,kind):
        self.check(motion)
        grant(self.actor_id,ref)
        return super().record(motion,ref,kind)

    def verify_inputs(self):
        super().verify_inputs()
        if self.actor.get('archive_ref'):verify_asset(self.actor['archive_ref'])


class BlindSource(DevelopmentSource):
    # Inherit the unchanged frozen load/evaluation/verification implementation.
    def __init__(self,registration,actor,audit_path):
        self.access=BlindAccess(registration,actor,audit_path);self.actor=self.access.actor
        self.native=ProjectionSource(self.access);self.mapping=self.native.mapping;self.proxy=foot_proxy(self.native)
        self.root=Path(registration['path']).parent/actor.replace('/','__')/'source';self.root.mkdir(parents=True,exist_ok=True)
        self.cache={};self.opened={}
