"""Actor/motion capability gate with a one-way calibration -> evaluation seal."""
import hashlib
import json
from pathlib import Path
import sys
import os
import re
import zipfile
from ._io import read, verify_asset
from .partitions import PILOT_ACTORS


class PilotAccess:
    def __init__(self, registration_ref, actor_id, audit_path):
        self.registration_ref=registration_ref
        self.registration=read(registration_ref); self.actor_id=actor_id
        if actor_id not in PILOT_ACTORS:raise PermissionError('pilot_scope_only')
        self.actor=next(r for r in self.registration['actors'] if r['actor_id']==actor_id)
        if self.actor['partition']!='development':raise PermissionError('heldout_test_sealed')
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        self._phase='calibration'; self._freeze_ref=None; self.audit=Path(audit_path)
        if not self.audit.resolve().is_relative_to(Path(registration_ref['path']).resolve().parent):
            raise PermissionError('pilot_audit_outside_registered_run')
        self.audit.parent.mkdir(parents=True,exist_ok=True)
        self.seen={};self.data_refs={}

    @property
    def phase(self):
        return self._phase

    @property
    def freeze(self):
        return read(self._freeze_ref) if self._freeze_ref else None

    def check(self,motion):
        if motion not in self.rows:raise PermissionError('unregistered_pilot_motion')
        row=self.rows[motion]
        if self.phase=='calibration' and row['role']!='calibration':
            raise PermissionError('validation_before_target_freeze')
        if self.freeze:
            for ref in self.freeze['immutable_assets']:verify_asset(ref)
        return row

    def record(self,motion,ref,kind):
        row=self.check(motion)
        if kind=='motion_metadata':
            allowed=[row.get('record')]
        else:
            allowed=[row.get('observability_mask')]
            if row.get('record'):allowed.append(read(row['record'])['states'])
        if ref not in allowed:raise PermissionError('unregistered_motion_asset')
        verify_asset(ref)
        self.data_refs[ref['path']]=ref
        with self.audit.open('a') as h:
            h.write(json.dumps({'actor_id':self.actor_id,'motion_id':motion,'role':self.rows[motion]['role'],
                'phase':self.phase,'kind':kind,'asset':ref,'frozen_model':None if self.freeze is None else self.freeze['model']})+'\n')

    def array(self,motion,ref):
        import numpy as np
        self.record(motion,ref,'motion_array')
        with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}

    def metadata(self,motion,ref):
        self.record(motion,ref,'motion_metadata');return read(ref)

    def bvh(self,motion,archive):
        row=self.check(motion)
        with zipfile.ZipFile(archive) as z:payload=z.read(motion)
        digest=hashlib.sha256(payload).hexdigest()
        if digest!=row['payload_sha256']:raise ValueError('Frozen BVH member changed')
        with self.audit.open('a') as h:
            h.write(json.dumps({'actor_id':self.actor_id,'motion_id':motion,'role':row['role'],
                'phase':self.phase,'kind':'bvh_member','archive':archive,'sha256':digest})+'\n')
        self.seen[motion]=(archive,digest)
        return payload

    def enable_evaluation(self,freeze_ref):
        if self._phase!='calibration':raise PermissionError('evaluation_already_frozen')
        freeze=read(freeze_ref)
        expected={m for m,r in self.rows.items() if r['role']=='calibration'}
        if (freeze['actor_id']!=self.actor_id or not freeze['frozen']
                or set(freeze['calibration_motions'])!=expected):
            raise PermissionError('Invalid actor calibration freeze')
        for ref in freeze['immutable_assets']:verify_asset(ref)
        self._freeze_ref=dict(freeze_ref);self._phase='evaluation'

    def verify_inputs(self):
        for key in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets'):
            verify_asset(self.actor[key])
        for ref in self.data_refs.values():verify_asset(ref)
        for member,(archive,digest) in self.seen.items():
            with zipfile.ZipFile(archive) as z:
                if hashlib.sha256(z.read(member)).hexdigest()!=digest:raise ValueError('BVH input changed')


def sealed_path(contract, path):
    s=str(Path(path).resolve())
    if 'Television_AssemblyPackaging' in s:return True
    for r in contract['allowlist']:
        if r['partition']=='heldout_test' and r['source_id']=='andy_optical':
            sid=r['actor_id'].split('/')[1]
            if re.search(r'(?:andy[/_]|Participant_)'+re.escape(sid)+r'(?:[^0-9]|$)',s):return True
    return False


def install_heldout_read_seal(contract, audit_path, inventory=()):
    """Process-wide read veto, including path aliases resolved to real paths.

    Held-out registration IDs remain readable in the small contract/split. Their
    actor files, models, raw data and historical actor statistics cannot open.
    The hook cannot be uninstalled in the process; run probes in subprocesses.
    """
    # stat is permitted by the zero-read seal. Pin inodes to reject hardlinks,
    # including aliases whose filename no longer identifies the actor.
    blocked=set()
    for ref in inventory:
        if sealed_path(contract,ref['path']):
            st=Path(ref['path']).stat();blocked.add((st.st_dev,st.st_ino))
    events=[]
    def hook(event,args):
        if event!='open':return
        if isinstance(args[0],int):
            try:st=os.fstat(args[0]);s='/proc/self/fd/'+str(args[0])
            except OSError:return
            deny=(st.st_dev,st.st_ino) in blocked
        elif isinstance(args[0],(str,bytes)):
            p=Path(os.fsdecode(args[0])).resolve();s=str(p);deny=sealed_path(contract,p)
            try:st=p.stat();deny|=(st.st_dev,st.st_ino) in blocked
            except FileNotFoundError:pass
        else:return
        if deny:
            events.append({'path':s,'event':'denied_heldout_open'})
            raise PermissionError('heldout_test_sealed: '+s)
    sys.addaudithook(hook)
    return events
