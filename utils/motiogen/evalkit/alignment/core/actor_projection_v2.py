"""Versioned readout/frame conventions and one-candidate budget ablation.

The physical OSIM geometry and original public signed-channel definitions stay
immutable. New geometric channels do not promote sparse axial rotations.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .actor_projection import Projector, IDS, errors, distributions
from .handoff_contract import CANONICAL_BODIES
from .certification import distribution


def unit(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.divide(v,n,out=np.full_like(v,np.nan),where=n>1e-10)


def bend(a,b,c):
    u,v=unit(b-a),unit(c-b)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v),axis=-1),np.sum(u*v,axis=-1)))


def proper_rotation(matrix):
    u,s,v=np.linalg.svd(matrix);d=np.eye(3);d[-1,-1]=np.linalg.det(u@v)
    return u@d@v,s


def calibrate_frames(records, expected_motions):
    """Two-motion equal-weight constants, with no validation data accepted.

    Observable segment SO3: chordal mean of K_native.T A. For the feet, a
    direction-only Wahba map aligns A foot-local knee-to-ankle direction with
    its frozen-v1 target counterpart, making the single ankle axis convention
    explicit. The physical ankle axis/subtalar lock is never altered.
    """
    if len(records)!=2 or {r['motion_id'] for r in records}!=set(expected_motions):
        raise PermissionError('exact_two_calibration_motions_required')
    if any(r['role']!='calibration' for r in records):
        raise PermissionError('validation_cannot_calibrate_frames')
    result={}
    for name,j in IDS.items():
        if name=='Head':
            result[name]={'rotation':np.eye(3).tolist(),'status':'inherited_independent_head_pose','counts':[0,0]};continue
        H=np.zeros((3,3));counts=[]
        for r in records:
            A=r['frames'];K=r['v1_target'];valid=r['rotation_valid'][:,j].copy()
            if name in ('LFoot','RFoot'):
                knee=IDS[name[0]+'Shank'];valid &= r['position_valid'][:,knee]&r['position_valid'][:,j]
                ua=unit(A[:,knee,:3,3]-A[:,j,:3,3]);uk=unit(K[:,knee,:3,3]-K[:,j,:3,3])
                a=np.einsum('nji,nj->ni',A[:,j,:3,:3],ua)
                k=np.einsum('nji,nj->ni',K[:,j,:3,:3],uk)
                valid &= np.isfinite(a).all(1)&np.isfinite(k).all(1)
                matrices=k[...,None]*a[:,None,:]
            else:
                matrices=K[:,j,:3,:3].transpose(0,2,1)@A[:,j,:3,:3]
            counts.append(int(valid.sum()))
            if valid.any():H+=matrices[valid].mean(0)/2
        if not all(counts):
            C=np.eye(3);s=np.zeros(3);status='inherited_unobservable_full_rotation'
        else:
            C,s=proper_rotation(H)
            if name in ('LFoot','RFoot') and s[1]<=1e-10:
                raise ValueError('Foot calibration directions do not identify a fixed convention')
            status='calibrated_foot_shank_direction_correspondence' if name.endswith('Foot') else 'calibrated_observable_tracking_SO3'
        result[name]={'rotation':C.tolist(),'angle_deg':float(np.degrees(Rotation.from_matrix(C).magnitude())),
                      'status':status,'counts':counts,'singular_values':s.tolist()}
    return {'schema':'fixed-local-frame-conventions-v2','calibration_motions':list(expected_motions),
            'validation_frames_used':0,'motion_weights':[.5,.5],'segments':result,
            'independent_anatomical_axes_qualified':False,'physical_joint_axes_changed':False}


class ProjectorV2(Projector):
    def solve_checkpoints(self,record):
        """ONE initialization and ONE LM trajectory, snapshots at 24 and 120."""
        fk=self.fk;cfg=self.reg['solver'];x=self.initialize(record);n=len(x);d=x.shape[1]
        if cfg['maximum_iterations']!=120 or cfg.get('candidates')!=1:
            raise ValueError('V2 requires one candidate and a 120-step budget')
        damping=np.full(n,cfg['initial_damping']);done=np.zeros(n,bool);iterations=np.zeros(n,int);checkpoints={}
        def snapshot():
            e,J=self.residual(x,record,True);g=np.einsum('nki,nk->ni',J,e)
            pg=np.max(abs(x-np.clip(x-g,fk.lo,fk.hi)),axis=1)
            observed=record['position_valid'].any(1)|record['rotation_valid'].any(1)
            status=np.where(~observed,-1,np.where(pg<=cfg['projected_gradient_tolerance'],1,0))
            r,p=self.canonical(x,record['frames'][:,2,:3,:3]);T=np.broadcast_to(np.eye(4),(n,15,4,4)).copy()
            T[...,:3,:3]=r;T[...,:3,3]=p
            return {'q':fk.full_coordinates(x),'target_transforms':T,'solver_status':status,
                    'solver_iterations':iterations.copy(),'projected_gradient':pg,'objective':np.sum(e*e,axis=1)}
        for iteration in range(120):
            e,J=self.residual(x,record,True);g=np.einsum('nki,nk->ni',J,e)
            pg=np.max(abs(x-np.clip(x-g,fk.lo,fk.hi)),axis=1)
            done|=pg<=cfg['projected_gradient_tolerance'];active=~done
            if not active.any():
                for budget in (24,120):
                    if budget not in checkpoints:checkpoints[budget]=snapshot()
                break
            h=np.einsum('nki,nkj->nij',J,J)+damping[:,None,None]*np.eye(d)
            bound=((x<=fk.lo+1e-12)&(g>0))|((x>=fk.hi-1e-12)&(g<0));free=~bound
            h=h*free[:,:,None]*free[:,None,:]+np.eye(d)*bound[:,None,:]
            step=np.linalg.solve(h,(-g*free)[...,None])[...,0]
            trial=np.clip(x+step,fk.lo,fk.hi)
            accept=(np.sum(self.residual(trial,record)**2,1)<np.sum(e**2,1))&active
            x[accept]=trial[accept];iterations[active]+=1
            damping[accept]=np.maximum(damping[accept]/3,1e-10)
            damping[active&~accept]=np.minimum(damping[active&~accept]*10,1e8)
            if iteration+1 in (24,120):checkpoints[iteration+1]=snapshot()
        if np.any(checkpoints[120]['objective']>checkpoints[24]['objective']+1e-12):
            raise ValueError('Single-candidate continuation increased objective')
        return checkpoints


def geometric_channels(record,target,mapping):
    A=record['frames'];P=A[...,:3,3];K=target[...,:3,3];values={};diff={}
    for side,label in [('l','L'),('r','R')]:
        for name,parts in [('knee',('Thigh','Shank','Foot')),('elbow',('UpperArm','Forearm','Hand'))]:
            ids=[IDS[label+k] for k in parts];valid=record['position_valid'][:,ids].all(1)
            a=bend(*(P[:,i] for i in ids));b=bend(*(K[:,i] for i in ids))
            valid &= np.isfinite(a)&np.isfinite(b)
            key=name+'_'+side+'_geometric_bend_deg'
            values[key]=np.where(valid,a,np.nan);diff[key]=np.where(valid,b-a,np.nan)
        j,f=IDS[label+'Shank'],IDS[label+'Foot'];direction=np.asarray(mapping['features']['ankle_'+side]['direction'])
        def pitch(T):
            up=unit(T[:,j,:3,3]-T[:,f,:3,3]);forward=T[:,f,:3,:3]@direction
            return np.degrees(np.arcsin(np.clip(np.sum(up*forward,axis=1),-1,1)))
        a,b=pitch(A),pitch(target)
        valid=record['position_valid'][:,j]&record['position_valid'][:,f]&record['foot_line_valid'][:,0 if side=='l' else 1]
        valid &= np.isfinite(a)&np.isfinite(b)
        key='ankle_'+side+'_geometric_pitch_deg'
        values[key]=np.where(valid,a,np.nan);diff[key]=np.where(valid,b-a,np.nan)
    return values,diff


def boundary_mask(q,fk,tolerance=1e-8):
    x=q[:,[fk.index[n] for n in fk.free]]
    hit=(abs(x-fk.lo)<=tolerance)|(abs(x-fk.hi)<=tolerance)
    return hit.any(1),hit


def measure(record,ledger,projector,proxy_definition):
    T=ledger['target_transforms'];pe,re,fe,geo=errors(record,T,projector.mapping['public_features'])
    av,gf=geometric_channels(record,T,projector.mapping['public_features'])
    for body,point in proxy_definition['points'].items():
        i=IDS[body];v=np.array(point['local_canonical_m']);a=record['frames'][:,i];b=T[:,i]
        delta=(b[:,:3,3]+b[:,:3,:3]@v-a[:,:3,3]-a[:,:3,:3]@v)*1000
        good=record['position_valid'][:,i]&record['rotation_valid'][:,i];delta[~good]=np.nan
        geo[body+'_sole_proxy_position_mm']=np.linalg.norm(delta,axis=1)
        geo[body+'_sole_proxy_horizontal_mm']=np.linalg.norm(delta[:,[0,2]],axis=1)
        geo[body+'_sole_proxy_height_mm']=abs(delta[:,1])
    limited,hit=boundary_mask(ledger['q'],projector.fk)
    with np.errstate(invalid='ignore'):
        met=(np.sqrt(np.nanmean(pe**2,axis=1))<=projector.reg['solver']['position_RMS_target_m']*1000)&(np.sqrt(np.nanmean(re**2,axis=1))<=projector.reg['solver']['observable_rotation_RMS_target_deg'])
    return dict(position_error_mm=pe,relative_rotation_error_deg=re,solver_status=ledger['solver_status'],target_met=met,
        domain_bound_limited=limited,boundary_coordinates=hit,
        **{'signed_'+k:v for k,v in fe.items()},**{'geometric_'+k:v for k,v in gf.items()},**geo)


def summary(arrays,mask):
    feats={k[7:]:v[mask] for k,v in arrays.items() if k.startswith('signed_')}
    geo={k:v[mask] for k,v in arrays.items() if k.endswith('_mm') and k!='position_error_mm'}
    result=distributions(arrays['position_error_mm'][mask],arrays['relative_rotation_error_deg'][mask],feats,geo,arrays['solver_status'][mask],arrays['target_met'][mask])
    if not mask.any():
        result['convergence_fraction']=None;result['target_met_fraction']=None
    result['geometric_channels']={k[10:]:dict(absolute=distribution(abs(v[mask])),signed_mean=float(np.nanmean(v[mask])) if np.isfinite(v[mask]).any() else None) for k,v in arrays.items() if k.startswith('geometric_')}
    result['boundary_frames']=int(arrays['domain_bound_limited'][mask].sum())
    result['coordinate_boundary_counts']=arrays['boundary_coordinates'][mask].sum(0).tolist()
    return result
