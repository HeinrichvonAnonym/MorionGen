"""S8 Han KX-dev capability. Actor refusal precedes any pathname resolution."""
from pathlib import Path
import os
import re
import sys
from ._io import read,verify_asset
from .pilot_access import PilotAccess

ACTORS=('han/s001','han/s002','han/s004','han/s006')
CALIBRATION={
 'han/s001':('static_1','jumpingjack_1','squat_2'),
 'han/s002':('static_1','jumpingjack_2','squat_1'),
 'han/s004':('walk_2','squat_1','squat_3'),
 'han/s006':('jumpingjack_1','walk_1','squat_1')}

def require_actor(actor):
    if actor not in ACTORS:raise PermissionError('sealed_or_unregistered_Han_KX_dev_actor')

def forbidden_path(path):
    s=os.fsdecode(path)
    return bool('Television_AssemblyPackaging' in s or
        re.search(r'(?:han[/_]+|/raw/|/)(?:s003|s005|s007)(?:[/_.]|$)',s) or
        re.search(r'(?:andy[/_]+|Participant_)(?:541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)',s) or
        ('5319' in s and 'S2T2' in s))

def install_seal():
    """Veto explicit sealed names before resolve; also catch symlink aliases."""
    denied=[]
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=args[0]
        if forbidden_path(p) or forbidden_path(str(Path(os.fsdecode(p)).resolve())):
            denied.append(os.fsdecode(p));raise PermissionError('S8_sealed_payload')
    sys.addaudithook(hook)
    return denied

class HanAccess(PilotAccess):
    def __init__(self,registration_ref,actor_id,audit_path):
        require_actor(actor_id)
        self.registration_ref=registration_ref;self.registration=read(registration_ref)
        self.actor_id=actor_id;self.actor=next(a for a in self.registration['actors'] if a['actor_id']==actor_id)
        if self.actor['partition']!='KX-dev':raise PermissionError('sealed_partition')
        cert=read(self.actor['certificate']);binding=cert['binding']
        if cert['status']!='passed' or binding['actor_id']!=actor_id:raise PermissionError('uncertified_source')
        for key in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation'):
            if self.actor[key]!=binding[key]:raise PermissionError('source_identity_changed')
        source=read(binding['source_validation'])
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        if set(self.rows)!=set(cert['retained_motions']) or len(self.rows)!=len(self.actor['motions']):raise PermissionError('retained_scope_changed')
        expected={m for m,r in self.rows.items() if r['role']=='calibration'}
        if expected!=set(source['production_calibration_motions']) or len(expected)!=3 or not all(any(m.endswith('_'+suffix) for m in expected) for suffix in CALIBRATION[actor_id]):raise PermissionError('calibration_scope_changed')
        if any(r['record'] not in source['records'] for r in self.rows.values()):raise PermissionError('unregistered_motion')
        masks={r['motion']:r['mask'] for r in read(binding['observability'])['records']}
        for motion,row in self.rows.items():
            meta=read(row['record']);role='calibration' if motion in expected else 'validation'
            if (meta['actor_id']!=actor_id or meta['motion']!=motion or row['role']!=role or meta['role']!=role
                    or row['expected_frames']!=meta['frames'] or row['observability_mask']!=meta['observability_mask']
                    or row['observability_mask']!=masks[motion]):raise PermissionError('source_record_or_mask_identity_changed')
        self._phase='calibration';self._freeze_ref=None;self.seen={};self.data_refs={}
        self.audit=Path(audit_path)
        if not self.audit.resolve().is_relative_to(Path(registration_ref['path']).resolve().parent):raise PermissionError('external_outputs_only')
        self.audit.parent.mkdir(parents=True,exist_ok=True)
