"""Only the two preregistered development source actors; no historical runner."""
import copy
import numpy as np
from .core import osim_compiler as compiler, certification
from .core._io import read
from .core.handoff_contract import CANONICAL_BODIES
from .core.pilot_access import PilotAccess
from . import bvh_source


def canonical_names(family):
    if family=='pig17':return {b:b for b in CANONICAL_BODIES}
    result={'Pelvis':'Hips','Thorax':'Spine3','Head':'Head'}
    for side,prefix in [('L','Left'),('R','Right')]:
        for key,value in [('UpperArm','Arm'),('Forearm','ForeArm'),('Hand','Hand'),
                          ('Thigh','UpLeg'),('Shank','Leg'),('Foot','Foot')]:result[side+key]=prefix+value
    return result


class ProjectionSource:
    def __init__(self, access: PilotAccess):
        self.access=access;self.actor=access.actor;self.receipt=read(self.actor['actor_receipt'])
        if self.receipt['model']!=self.actor['model']:raise ValueError('Source native model identity differs')
        self.sk=compiler.FixedSkeleton.from_dict(self.receipt['geometry'])
        old=read(self.actor['public_features']);self.family=old['family']
        self.nodes=canonical_names(self.family);self.basis=np.asarray(old['features']['hip_l']['basis'])
        self.indices=[self.sk.names.index(self.nodes[b]) for b in CANONICAL_BODIES]
        inverse={v:k for k,v in self.nodes.items()};self.mapping=copy.deepcopy(old)
        for spec in self.mapping['features'].values():
            for key in ('proximal','distal'):
                if key in spec:spec[key]=inverse[spec[key]]
            if 'centres' in spec:spec['centres']=[inverse[n] for n in spec['centres']]
            for key in ('basis','distal_basis'):
                if key in spec:spec[key]=(self.basis.T@np.asarray(spec[key])).tolist()
            if 'direction' in spec:spec['direction']=(self.basis.T@spec['direction']).tolist()
        self.mapping['canonical_segments']=dict(zip(CANONICAL_BODIES,CANONICAL_BODIES))
        self.mapping['chart_reexpression']='postmultiply every source segment frame by its frozen axial basis; no motion-derived zero'

    def foot_proxy_definition(self):
        """A fixed common tracking-point convention, NOT a measured contact."""
        points={}
        metadata=read(self.actor['source_mapping']) if self.family=='pig17' else None
        for side,prefix in [('L','Left'),('R','Right')]:
            if self.family=='bvh65':
                local=self.sk.offsets_m[self.sk.names.index(prefix+'ToeBase')]
                rule='frozen ToeBase offset in Foot; no animated toe articulation or ground fitting'
            else:
                sites=metadata['local_sites_m'];radius=metadata['marker_radius_m']
                local=(np.asarray(sites[side+'HEE'])+np.asarray(sites[side+'TOE']))/2-np.array([0,radius,0])
                rule='frozen heel/toe marker midpoint minus registered marker radius along declared local superior axis'
            points[side+'Foot']={'local_canonical_m':(self.basis.T@local).tolist(),'rule':rule}
        return {'actor_id':self.actor['actor_id'],'schema':'frozen-foot-tracking-proxy-v1','points':points,
            'geometry_sources':[self.actor['actor_receipt'],self.actor['source_mapping']],
            'comparison':'same frozen A-derived canonical offset attached to both canonical foot frames',
            'target_mesh_sole_surface_compared':False,'actual_contact_observed':False,'centre_of_mass_observed':False,
            'postfreeze_model_parameter_update':False,'dynamic_qualification':False,
            'causal_subtalar_effect_isolated':False,'strict_mathematical_lower_bound_proved':False}

    def load(self,motion):
        row=self.access.check(motion)
        if self.family=='bvh65':
            payload=self.access.bvh(motion,self.actor['archive'])
            source=bvh_source.read(payload,motion)
            mapped=bvh_source.reexpress_coordinates(source,self.sk.names,self.sk.parents,self.sk.orders)
            q,root,t=mapped['angles_rad'],mapped['root_translation_m'],mapped['times']
            pos=np.ones((len(q),len(CANONICAL_BODIES)),bool);direction=pos.copy();rotation=pos.copy()
        else:
            meta=self.access.metadata(motion,row['record'])
            if meta['motion']!=motion or meta['role']!=('calibration' if row['role']=='calibration' else 'development_validation'):
                raise ValueError('Frozen role identity differs')
            z=self.access.array(motion,meta['states']);q,root,t=z['rotations_rad'],z['root_translation_m'],z['time']
            mask=self.access.array(motion,row['observability_mask'])
            if mask['body_names'].tolist()!=list(self.sk.names):raise ValueError('Source observability body ordering changed')
            counts=mask['original_reliable_count'][:,self.indices]
            rank=mask['original_point_affine_rank'][:,self.indices]
            pos=counts>=1;direction=(counts>=2)&(rank>=1);rotation=(counts>=3)&(rank>=2)
        if (q.shape!=(len(t),len(self.sk.names),3) or root.shape!=(len(t),3)
                or not np.isfinite(q).all() or not np.isfinite(root).all()
                or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or pos.shape!=(len(t),15)):
            raise ValueError('Original source clock, states or masks are invalid')
        # The exported native OSIM is evaluated at every original timestamp.
        native=compiler.evaluate_native(self.receipt,q,root)
        old_values=certification.evaluate(self.sk,native,read(self.actor['public_features']))
        frames=native[:,self.indices].copy();frames[:,:,:3,:3]=frames[:,:,:3,:3]@self.basis
        view=type('CanonicalNames',(),{'names':CANONICAL_BODIES})()
        new_values=certification.evaluate(view,frames,self.mapping)
        finite=[]
        for key in old_values:
            delta=(old_values[key]-new_values[key]+180)%360-180 if not key.endswith('_matrix') else old_values[key]-new_values[key]
            v=abs(delta[np.isfinite(delta)]);finite.append(float(v.max()) if len(v) else 0.)
        if max(finite)>1e-8:raise ValueError('Canonical reexpression changed frozen public features')
        return {'actor_id':self.actor['actor_id'],'motion_id':motion,'role':row['role'],'time':t,
            'frames':frames,'position_valid':pos,'direction_valid':direction,'rotation_valid':rotation,
            'features':new_values,'feature_reexpression_max':max(finite),'original_frames':len(t)}
