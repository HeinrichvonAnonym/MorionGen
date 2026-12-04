"""Independent, read-only native readback and trajectory-constraint audit."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from ._io import asset, read, verify_asset, write_new
from .target_kinematics import NativeTarget
from .handoff_contract import CANONICAL_BODIES, parse_model
from .actor_projection import errors, distributions
from .certification import distribution


def foot_proxy_errors(source,target,definition):
    """Identical fixed local tracking point; no fitting or surface/contact claim."""
    result={}
    for body,spec in definition['points'].items():
        i=CANONICAL_BODIES.index(body);offset=np.asarray(spec['local_canonical_m']);a=source['frames'][:,i];k=target[:,i]
        delta=(k[:,:3,3]+k[:,:3,:3]@offset-a[:,:3,3]-a[:,:3,:3]@offset)*1000
        valid=source['position_valid'][:,i]&source['rotation_valid'][:,i]
        delta[~valid]=np.nan
        result[body+'_position_mm']=np.linalg.norm(delta,axis=1)
        result[body+'_height_signed_mm']=delta[:,1]
    return result


def proxy_summary(values):
    return {k:dict(distribution(abs(v)),signed_mean=float(np.nanmean(v)) if np.isfinite(v).any() else None)
            for k,v in values.items()}


class NativeAudit:
    def __init__(self,projector,output):
        self.p=projector;self.output=Path(output)
        # Serialize an audit copy only; the registered actor file is never opened
        # for writing. Compare both native models on ALL supplied original q.
        path=self.output/'native_roundtrip_audit_copy.osim'
        if path.exists():raise FileExistsError(path)
        projector.native.model.printToXML(str(path))
        self.copy=NativeTarget(asset(path),projector.fk.names)
        self.bodies=list(projector.native.bodies)
        if len(self.bodies)!=22:raise ValueError('Native base body count changed')

    def record(self,source,ledger):
        p=self.p;fk=p.fk;q=ledger['q'];names=ledger['coordinate_names'].tolist()
        if names!=fk.names or len(q)!=len(source['time']) or not np.array_equal(source['time'],ledger['time']):
            raise ValueError('Trajectory names, frame count or clock changed')
        if not np.isfinite(q).all():raise ValueError('Nonfinite target coordinates')
        violations=np.zeros(len(q),bool);lock_movement={}
        for i,n in enumerate(names):
            c=p.domain['coordinates'][n]
            violations|=(q[:,i]<c['range'][0]-1e-12)|(q[:,i]>c['range'][1]+1e-12)
            if c['locked']:
                movement=float(np.max(abs(q[:,i]-c['default_value'])));lock_movement[n]=movement
                if movement!=0:raise ValueError('Locked coordinate moved: '+n)
        coupled=0.
        for c in parse_model(p.freeze['model']['path'])['couplers'].values():
            expected=np.polyval(c['function']['coefficients'],q[:,names.index(c['independent'][0])])*c['scale_factor']
            coupled=max(coupled,float(np.max(abs(q[:,names.index(c['dependent'])]-expected))))
        if violations.any() or coupled>1e-12:raise ValueError('Coordinate/constraint violation')
        native=p.native.evaluate(q,self.bodies);copy=self.copy.evaluate(q,self.bodies)
        roundtrip_p=float(np.max(abs(native[...,:3,3]-copy[...,:3,3])))
        roundtrip_r=float(np.max(abs(native[...,:3,:3]-copy[...,:3,:3])))
        target=np.broadcast_to(np.eye(4),(len(q),15,4,4)).copy()
        for i,name in enumerate(CANONICAL_BODIES):
            if name=='Head':continue
            s=p.mapping['segments'][name];target[:,i]=native[:,self.bodies.index(s['body'])]@np.asarray(s['local_frame'])
        # Independent frame multiplication for the separate 3-DOF head pose.
        tr=target[:,1,:3,:3];ar=source['frames'][:,2,:3,:3]
        head_pose=tr.transpose(0,2,1)@ar
        rotation=tr@head_pose;neck=target[:,1,:3,3]+tr@p.neck
        target[:,2,:3,:3]=rotation;target[:,2,:3,3]=neck+rotation@p.head
        dp=float(np.max(abs(target[...,:3,3]-ledger['target_transforms'][...,:3,3])))
        dr=float(np.max(abs(target[...,:3,:3]-ledger['target_transforms'][...,:3,:3])))
        if max(dp,dr,roundtrip_p,roundtrip_r)>1e-10:raise ValueError('Native exported/public readout mismatch')
        pe,re,fe,geo=errors(source,target,p.mapping['public_features'])
        with np.errstate(invalid='ignore'):
            pr=np.sqrt(np.nanmean(pe**2,axis=1))/1000;rr=np.sqrt(np.nanmean(re**2,axis=1))
        met=(pr<=p.reg['solver']['position_RMS_target_m'])&(rr<=p.reg['solver']['observable_rotation_RMS_target_deg'])
        status=ledger['solver_status'];summary=distributions(pe,re,fe,geo,status,met)
        return {'summary':summary,'position_error_mm':pe,'relative_rotation_error_deg':re,'features':fe,'geometry':geo,
            'solver_status':status,'target_met':met,'head_relative_rotation_matrix':head_pose,
            'audit':{'frames':len(q),'bodies':22,'coordinates':39,'constraint_satisfied_frames':len(q),
                'constraint_satisfaction_fraction':1.,'locked_coordinate_movement_rad':lock_movement,
                'coupling_max_error_rad':coupled,'native_export_position_max_m':roundtrip_p,
                'native_export_matrix_max':roundtrip_r,'canonical_position_max_m':dp,'canonical_matrix_max':dr,
                'head_orientation_is_undegraded_observation_not_independent_accuracy_claim':True}}
