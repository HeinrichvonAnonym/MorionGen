"""Track B identity gate; frozen Han source loading and equations are inherited."""
from pathlib import Path
from .kx2b_access import require_actor,grant
from .core._io import read,verify_asset
from .core.pilot_access import PilotAccess
from .core.kx2b_protocol import scoped
from .han_projection_source import HanProjectionSource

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
        self.registration_ref=registration_ref;self.registration=read(registration_ref)
        self.actor_id=actor_id;self.actor=next(a for a in self.registration['actors'] if a['actor_id']==actor_id)
        if self.actor['partition']!='KX-test':raise PermissionError('sealed_partition')
        grant_refs(actor_id,self.actor)
        cert=read(self.actor['certificate']);binding=cert['binding'];grant_refs(actor_id,binding)
        if cert['status']!='passed' or binding['actor_id']!=actor_id:raise PermissionError('uncertified_source')
        for key in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation'):
            if self.actor[key]!=binding[key]:raise PermissionError('source_identity_changed')
        source=read(binding['source_validation']);grant_refs(actor_id,source)
        CALIBRATION={actor_id:tuple(m.rsplit('_',2)[-2]+'_'+m.rsplit('_',1)[-1] for m in source['production_calibration_motions'])}
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        if set(self.rows)!=set(cert['retained_motions']) or len(self.rows)!=len(self.actor['motions']):raise PermissionError('retained_scope_changed')
        expected={m for m,r in self.rows.items() if r['role']=='calibration'}
        if expected!=set(source['production_calibration_motions']) or len(expected)!=3 or not all(any(m.endswith('_'+suffix) for m in expected) for suffix in CALIBRATION[actor_id]):raise PermissionError('calibration_scope_changed')
        if any(r['record'] not in source['records'] for r in self.rows.values()):raise PermissionError('unregistered_motion')
        obs=read(binding['observability']);grant_refs(actor_id,obs)
        masks={r['motion']:r['mask'] for r in obs['records']}
        for motion,row in self.rows.items():
            meta=read(row['record']);grant_refs(actor_id,meta);role='calibration' if motion in expected else 'validation'
            if (meta['actor_id']!=actor_id or meta['motion']!=motion or row['role']!=role or meta['role']!=role
                    or row['expected_frames']!=meta['frames'] or row['observability_mask']!=meta['observability_mask']
                    or row['observability_mask']!=masks[motion]):raise PermissionError('source_record_or_mask_identity_changed')
        self._phase='calibration';self._freeze_ref=None;self.seen={};self.data_refs={}
        self.audit=Path(audit_path)
        if not self.audit.resolve().is_relative_to(Path(registration_ref['path']).resolve().parent):raise PermissionError('external_outputs_only')
        self.audit.parent.mkdir(parents=True,exist_ok=True)

    def record(self,motion,ref,kind):
        self.check(motion);grant(self.actor_id,ref)
        return super().record(motion,ref,kind)

class BlindSource(HanProjectionSource):
    __init__=scoped(HanProjectionSource.__init__,{'HanAccess':BlindAccess,'require_actor':require_actor})
