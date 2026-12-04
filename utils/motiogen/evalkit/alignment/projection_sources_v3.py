"""Registered native A only; validation is inaccessible until actor freeze."""
import json
from pathlib import Path
import numpy as np
from .core._io import read,asset,write_new,verify_asset
from .core import certification
from .core.handoff_contract import CANONICAL_BODIES
from .core.development_projection_v3 import DevelopmentAccess
from .projection_sources import ProjectionSource


def foot_proxy(native):
    """Full-sweep Andy receipts omit the radius copied into the 2274 pilot.

    The frozen PiG measurement configuration supplies the same declared
    6.25 mm radius. This is source semantics, never a fitted floor height.
    """
    if native.family!='pig17':return native.foot_proxy_definition()
    metadata=read(native.actor['source_mapping'])
    if 'marker_radius_m' in metadata:return native.foot_proxy_definition()
    ref=dict(path=str(Path(__file__).resolve().parents[4]/'config/evalkit_osim_alignment_v1/andy_optical_pig_v3.json'),
        sha256='74baa0264369fec2513949fe3ba7ce02c89eafd51fa30be3cb9b8c55cffcb65b')
    radius=read(ref)['marker_radius_m'];points={}
    for side in ('L','R'):
        sites=metadata['local_sites_m'];local=(np.asarray(sites[side+'HEE'])+np.asarray(sites[side+'TOE']))/2-np.array([0,radius,0])
        points[side+'Foot']=dict(local_canonical_m=(native.basis.T@local).tolist(),rule='frozen heel/toe midpoint minus declared PiG marker radius along local superior axis')
    return dict(actor_id=native.actor['actor_id'],schema='frozen-foot-tracking-proxy-v1',points=points,
        geometry_sources=[native.actor['actor_receipt'],native.actor['source_mapping'],ref],marker_radius_m=radius,radius_source=ref,
        comparison='same frozen A-derived canonical offset attached to both canonical foot frames',target_mesh_sole_surface_compared=False,
        actual_contact_observed=False,centre_of_mass_observed=False,postfreeze_model_parameter_update=False,dynamic_qualification=False,
        causal_subtalar_effect_isolated=False,strict_mathematical_lower_bound_proved=False)


class DevelopmentSource:
    def __init__(self,registration,actor,audit_path):
        self.access=DevelopmentAccess(registration,actor,audit_path);self.actor=self.access.actor
        self.native=ProjectionSource(self.access);self.mapping=self.native.mapping;self.proxy=foot_proxy(self.native)
        self.root=Path(registration['path']).parent/actor.replace('/','__')/'source';self.root.mkdir(parents=True,exist_ok=True)
        self.cache={} if not self.actor.get('reviewed_source_cache') else {r['motion_id']:r['cache'] for r in read(self.actor['reviewed_source_cache'])['records']}
        self.opened={}

    def enable_evaluation(self,freeze):self.access.enable_evaluation(freeze)

    def load(self,motion):
        row=self.access.check(motion);index=list(self.access.rows).index(motion);meta=self.root/f'record_{index:03d}.json'
        if meta.exists():
            receipt=read(asset(meta));verify_asset(receipt['arrays'])
            if receipt['motion_id']!=motion or receipt['registration']!=self.access.registration_ref:raise ValueError('Source cache identity changed')
            with np.load(receipt['arrays']['path'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
            self.opened[receipt['arrays']['path']]=receipt['arrays']
        else:
            if motion in self.cache:
                ref=self.cache[motion];verify_asset(ref)
                with np.load(ref['path'],allow_pickle=False) as z:data={k:z[k] for k in ('time','frames','position_valid','direction_valid','rotation_valid')}
                self.opened[ref['path']]=ref;error=0.
            else:
                r=self.native.load(motion);data={k:r[k] for k in ('time','frames','position_valid','direction_valid','rotation_valid')};error=r['feature_reexpression_max']
            foot=np.ones((len(data['time']),2),bool)
            if self.native.family=='pig17':
                r=self.access.metadata(motion,row['record']);z=self.access.array(motion,r['states'])
                for j,side in enumerate(('L','R')):
                    ids=[z['marker_names'].tolist().index(side+k) for k in ('HEE','TOE')];foot[:,j]=np.isfinite(z['marker_residual_m'][:,ids]).all(1)
            data['foot_line_valid']=foot;path=self.root/f'record_{index:03d}.npz';np.savez_compressed(path,**data)
            write_new(meta,dict(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],registration=self.access.registration_ref,
                arrays=asset(path),frames=len(data['time']),feature_reexpression_max=error,original_source_before_target_fit=True))
            self.opened[str(path)]=asset(path)
        view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
        data.update(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],original_frames=len(data['time']),
            features=certification.evaluate(view,data['frames'],self.mapping),feature_reexpression_max=read(asset(meta))['feature_reexpression_max'])
        with self.access.audit.open('a') as h:h.write(json.dumps(dict(actor_id=self.actor['actor_id'],motion_id=motion,role=row['role'],phase=self.access.phase,cache=asset(meta)))+'\n')
        return data

    def verify_inputs(self):
        self.access.verify_inputs()
        for ref in self.opened.values():verify_asset(ref)
