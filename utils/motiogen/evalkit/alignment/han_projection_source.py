"""Certified Han17 native-A to fifteen tracking frames; no anatomical promotion."""
from pathlib import Path
import copy
import numpy as np
from .core._io import read,asset,write_new,verify_asset
from .core.han_kxdev_access import HanAccess,require_actor
from .core.handoff_contract import CANONICAL_BODIES
from .core import osim_compiler as compiler,certification

class HanProjectionSource:
    def __init__(self,registration,actor,audit):
        require_actor(actor);self.access=HanAccess(registration,actor,audit);self.actor=self.access.actor
        self.receipt=read(self.actor['actor_receipt']);self.sk=compiler.FixedSkeleton.from_dict(self.receipt['geometry'])
        self.mapping=copy.deepcopy(read(self.actor['public_features']))
        if self.mapping['family']!='han_native_17' or len(self.sk.names)!=17:raise ValueError('Han17 native family required')
        self.mapping['canonical_segments']={b:b for b in CANONICAL_BODIES}
        self.indices=[self.sk.names.index(b) for b in CANONICAL_BODIES]
        if not np.array_equal(self.mapping['features']['hip_l']['basis'],np.eye(3)):raise ValueError('Han canonical chart changed')
        self.root=Path(registration['path']).parent/actor.replace('/','__')/'source';self.root.mkdir(parents=True,exist_ok=True)
        cal=read(self.actor['source_mapping']);sites=cal['local_sites_m'];points={}
        for side,label in [('l','L'),('r','R')]:
            local=(np.array(sites[side+'_foot_heel'])+np.array(sites[side+'_foot_toe']))/2
            points[label+'Foot']=dict(local_canonical_m=local.tolist(),rule='frozen heel/toe surface-marker-centre midpoint; no radius subtraction or fitted floor')
        self.proxy=dict(schema='frozen-foot-tracking-proxy-han-v1',actor_id=actor,points=points,
            geometry_sources=[self.actor['actor_receipt'],self.actor['source_mapping']],marker_radius_m=None,
            radius_status='not independently registered; no inferred radius correction',comparison='same fixed optical tracking offset on A and K canonical foot',
            actual_contact_observed=False,centre_of_mass_observed=False,target_mesh_sole_surface_compared=False,dynamic_qualification=False)
        self.opened={}

    def enable_evaluation(self,freeze):self.access.enable_evaluation(freeze)

    def load(self,motion):
        row=self.access.check(motion);index=list(self.access.rows).index(motion);meta=self.root/f'record_{index:03d}.json'
        if meta.exists():
            saved=read(asset(meta))
            if (saved['actor_id']!=self.actor['actor_id'] or saved['motion_id']!=motion or saved['registration']!=self.access.registration_ref
                    or saved['role']!=row['role'] or saved['source_record']!=row['record']):raise PermissionError('source_cache_identity')
            ref=saved['arrays'];verify_asset(ref)
            with np.load(ref['path'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
            error=saved['feature_reexpression_max'];self.opened[ref['path']]=ref
        else:
            r=self.access.metadata(motion,row['record'])
            if r['actor_id']!=self.actor['actor_id'] or r['motion']!=motion or r['role']!=row['role'] or r['model']!=self.actor['model']:raise PermissionError('source_record_identity')
            z=self.access.array(motion,r['states']);mask=self.access.array(motion,row['observability_mask'])
            if mask['body_names'].tolist()!=list(self.sk.names):raise ValueError('source mask ordering')
            native=compiler.evaluate_native(self.receipt,z['rotations_rad'],z['root_translation_m'])
            frames=native[:,self.indices].copy();count=mask['original_reliable_count'][:,self.indices];rank=mask['original_point_affine_rank'][:,self.indices]
            pos=count>=1;rot=(count>=3)&(rank>=2);direction=(count>=2)&(rank>=1)
            names=z['all_marker_names'].tolist() if 'all_marker_names' in z else z['marker_names'].tolist()
            residual=z['all_marker_residual_m'] if 'all_marker_residual_m' in z else z['marker_residual_m']
            foot=np.stack([np.isfinite(residual[:,[names.index(s+'_foot_heel'),names.index(s+'_foot_toe')]]).all(1) for s in ('l','r')],1)
            old=certification.evaluate(self.sk,native,read(self.actor['public_features']))
            view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
            new=certification.evaluate(view,frames,self.mapping);error=0.
            for k in old:
                delta=old[k]-new[k];delta=delta if k.endswith('_matrix') else (delta+180)%360-180
                error=max(error,float(np.nanmax(abs(delta),initial=0)))
            if error>1e-8:raise ValueError('Han public reexpression failed')
            data=dict(time=z['time'],frames=frames,position_valid=pos,rotation_valid=rot,direction_valid=direction,foot_line_valid=foot)
            path=self.root/f'record_{index:03d}.npz';np.savez_compressed(path,**data);ref=asset(path)
            write_new(meta,dict(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],arrays=ref,registration=self.access.registration_ref,
                feature_reexpression_max=error,original_source_before_target_fit=True,source_record=row['record']))
            self.opened[ref['path']]=ref
        if len(data['time'])!=row['expected_frames'] or np.any(np.diff(data['time'])<=0):raise ValueError('original clock or denominator changed')
        view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
        return dict(data,actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],original_frames=len(data['time']),
            features=certification.evaluate(view,data['frames'],self.mapping),feature_reexpression_max=error)

    def verify_inputs(self):
        self.access.verify_inputs()
        for ref in self.opened.values():verify_asset(ref)
