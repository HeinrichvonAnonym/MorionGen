"""Read only the hash-frozen v3 native-A Dev caches; never regenerate source."""
import json
from pathlib import Path
import numpy as np
from .core._io import read,verify_asset
from .core.development_projection_v3 import DevelopmentAccess,DEV_ACTORS
from .core.continuity_projection_v3_2 import validate_protocol
from .core.handoff_contract import CANONICAL_BODIES
from .core import certification


class ContinuitySource:
    def __init__(self,registration,actor,audit_path):
        if actor not in DEV_ACTORS:raise PermissionError('sixteen_development_only')
        reg=read(registration);cfg=validate_protocol(reg['protocol'])
        self.access=DevelopmentAccess(reg['source_access_registration'],actor,audit_path);self.actor=self.access.actor
        self.root=Path(cfg['v3_registration']['path']).parent/actor.replace('/','__')
        self.inventory={r['path']:r for r in read(reg['v3_artifact_index'])['artifacts']};self.opened={}
        freeze=self.doc(self.root/'selected_freeze_v3.json');self.mapping=read(read(freeze)['mapping'])['public_features']
        self.proxy=self.doc(self.root/'foot_proxy_definition.json');self.original_registration=cfg['v3_registration']
    def doc(self,path):
        ref=self.inventory[str(path)];self.opened[str(path)]=ref;return read(ref)
    def enable_evaluation(self,freeze):self.access.enable_evaluation(freeze)
    def load(self,motion,features=True):
        row=self.access.check(motion);index=list(self.access.rows).index(motion)
        meta=self.doc(self.root/f'source/record_{index:03d}.json')
        if (meta['actor_id']!=self.actor['actor_id'] or meta['motion_id']!=motion or meta['role']!=row['role'] or
            meta['registration']!=self.original_registration or not meta['original_source_before_target_fit']):raise PermissionError('Frozen source identity changed')
        ref=meta['arrays']
        if self.inventory[ref['path']]!=ref:raise PermissionError('Cache not in frozen v3 inventory')
        verify_asset(ref);self.opened[ref['path']]=ref
        with np.load(ref['path'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
        if len(data['time'])!=row['expected_frames']:raise ValueError('Frame denominator changed')
        view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
        data.update(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],original_frames=len(data['time']),
            feature_reexpression_max=meta['feature_reexpression_max'])
        if features:data['features']=certification.evaluate(view,data['frames'],self.mapping)
        with self.access.audit.open('a') as h:h.write(json.dumps(dict(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],phase=self.access.phase,cache=ref,source='unchanged_v3_native_A'))+'\n')
        return data
    def verify_inputs(self):
        self.access.verify_inputs()
        for ref in self.opened.values():verify_asset(ref)
