"""Content-pinned native A replay for exactly the two registered Dev pilots.

The cached transforms were read from native OpenSim in the reviewed forensic
run. No producer, new actor, raw archive expansion or historical runner is used.
"""
import json
from pathlib import Path
import numpy as np
from .core._io import read, verify_asset, asset
from .core.handoff_contract import CANONICAL_BODIES
from .core.partitions import PILOT_ACTORS
from .core import certification


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


class FrozenPilotSourceV2:
    def __init__(self,registration,actor_id,audit_path):
        if actor_id not in PILOT_ACTORS:raise PermissionError('two_development_pilots_only')
        self.reg=read(registration);self.actor=next(a for a in self.reg['actors'] if a['actor_id']==actor_id)
        if self.actor['partition']!='development':raise PermissionError('heldout_test_sealed')
        self.actor_id=actor_id;self.audit=Path(audit_path);self.phase='calibration';self.freeze=None
        if not self.audit.resolve().is_relative_to(Path(registration['path']).resolve().parent):raise PermissionError('external_run_audit_only')
        self.rows={r['motion_id']:r for r in self.actor['motions']}
        self.cache=read(self.actor['source_cache']);self.entries={r['motion_id']:r for r in self.cache['records']}
        self.v1_freeze=read(self.actor['v1_freeze']);self.mapping=read(self.v1_freeze['mapping'])['public_features']
        self.proxy=read(self.actor['foot_proxy_definition'])
        self.seen={}

    def enable_evaluation(self,freeze):
        f=read(freeze)
        if (self.phase!='calibration' or f['actor_id']!=self.actor_id or f['version']!='v2' or not f['frozen']
                or set(f['calibration_motions'])!={r['motion_id'] for r in self.actor['motions'] if r['role']=='calibration'}):
            raise PermissionError('v2_calibration_freeze_required')
        for ref in f['immutable_assets']:verify_asset(ref)
        self.phase='evaluation';self.freeze=freeze

    def load(self,motion):
        if motion not in self.rows:raise PermissionError('unregistered_motion')
        row=self.rows[motion]
        if self.phase=='calibration' and row['role']!='calibration':raise PermissionError('validation_before_v2_freeze')
        entry=self.entries[motion];data=arrays(entry['cache']);old=read(entry['target_record']);v1=arrays(old['states'])
        refs=[entry['cache'],entry['target_record'],old['states']]
        if not np.array_equal(data['time'],v1['time']):raise ValueError('Frozen source/target clock mismatch')
        foot=np.ones((len(data['time']),2),bool)
        if self.actor_id=='andy/2274':
            meta=read(row['record']);az=arrays(meta['states']);refs += [row['record'],meta['states']]
            for j,side in enumerate(('L','R')):
                ids=[az['marker_names'].tolist().index(side+k) for k in ('HEE','TOE')]
                foot[:,j]=np.isfinite(az['marker_residual_m'][:,ids]).all(1)
        view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
        data.update(actor_id=self.actor_id,motion_id=motion,role=row['role'],foot_line_valid=foot,
                    features=certification.evaluate(view,data['frames'],self.mapping),v1_target=v1['target_transforms'])
        for ref in refs:self.seen[ref['path']]=ref
        self.audit.parent.mkdir(parents=True,exist_ok=True)
        with self.audit.open('a') as h:h.write(json.dumps(dict(actor_id=self.actor_id,motion=motion,role=row['role'],phase=self.phase,assets=refs))+'\n')
        return data,v1

    def verify_inputs(self):
        for ref in self.seen.values():verify_asset(ref)
        for ref in self.v1_freeze['immutable_assets']:verify_asset(ref)
