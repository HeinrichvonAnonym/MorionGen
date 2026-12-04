"""Offline R -> declared fixed-rig native encodings; not imported by fitting.

Geometry comes from the already frozen native A skeleton, once per actor. No
window estimates body lengths, rest axes, K geometry, or a best-fit reference.
Auxiliary template nodes remain explicitly unobserved. Sparse native rotations
have a numerical direction gauge but never gain full-SO(3) observation status.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .core._io import read,asset,write_new
from .core import osim_compiler as compiler
from .core.handoff_contract import CANONICAL_BODIES
from .s7_formats import HUMANML,PARENTS22,SEGMENTS,public_names,Y_TO_Z,POSITION_METHODS,resample_observations


def _source_rest_nodes(actor):
    binding=read(actor['source_certificate'])['binding'];receipt=read(binding['actor_receipt'])
    sk=compiler.FixedSkeleton.from_dict(receipt['geometry']);public=read(binding['public_features'])
    names=public['canonical_segments'] if 'canonical_segments' in public else None
    if names is None:
        from .projection_sources import canonical_names
        names=canonical_names(public['family'])
    B=np.asarray(public['features']['hip_l']['basis'])
    T=compiler.evaluate_native(receipt,np.zeros((1,len(sk.names),3)),np.zeros((1,3)))[0]
    ids=[sk.names.index(names[n]) for n in CANONICAL_BODIES]
    # Rest offsets and decoded frame gauges must be expressed in the SAME
    # frozen canonical chart. Anatomical anchor displacement (notably pig17
    # Pelvis -> Thorax) is not an estimate of the chart's superior axis.
    points=(T[:,:3,3]-T[ids[0],:3,3])@B
    return points[ids],dict(zip(sk.names,points)),public['family']


def source_rest(actor):
    return _source_rest_nodes(actor)[0],np.eye(3)


def build_rig(actor,method,root):
    template_method='primal' if method in ('chois','motionlcm','omnicontrol') else method
    ref=asset(Path(root)/'config/evalkit_k_calibration'/f'{template_method}.json');template=read(ref)
    count=22 if method in ('chois','dart','primal','motionlcm','omnicontrol') else len(template['names'])
    names=template['names'][:count];parents=template['parents'][:count];old=np.array(template['neutral_joints'][:count])
    neutral,nodes,family=_source_rest_nodes(actor);B=np.eye(3);aliases=public_names(names)
    known={aliases.index(SEGMENTS[body]):i for i,body in enumerate(CANONICAL_BODIES)}
    rest=np.zeros_like(old)
    auxiliary={'spine1':'Spine1','spine2':'Spine2','Spine':'Spine','neck':'Neck','Neck2':'Neck',
        'left_collar':'LeftShoulder','right_collar':'RightShoulder','LeftShoulder':'LeftShoulder','RightShoulder':'RightShoulder'}
    if family=='pig17':
        auxiliary={k:v for k,v in auxiliary.items() if k not in ('spine1','spine2','Spine','neck','Neck2')}
        auxiliary.update(left_collar='LClavicle',right_collar='RClavicle',LeftShoulder='LClavicle',RightShoulder='RClavicle')
    for j,p in enumerate(parents):
        if j in known:rest[j]=neutral[known[j]];continue
        if auxiliary.get(names[j]) in nodes:
            rest[j]=nodes[auxiliary[names[j]]];continue
        descendants=[]
        for k in known:
            chain=[];q=k
            while q>=0 and q!=j:chain.append(q);q=parents[q]
            if q==j:descendants.append((len(chain),k))
        if descendants and p>=0:
            _,k=min(descendants);chain=[];q=k
            while q!=p:chain.append(q);q=parents[q]
            total=sum(np.linalg.norm(old[n]-old[parents[n]]) for n in chain)
            weight=np.linalg.norm(old[j]-old[p])/total if total>1e-12 else 1/len(chain)
            rest[j]=rest[p]+weight*(neutral[known[k]]-rest[p])
        else:rest[j]=rest[p]+old[j]-old[p] if p>=0 else np.zeros(3)
    for j,i in known.items():
        if aliases[j]!=SEGMENTS[CANONICAL_BODIES[i]]:raise ValueError('Canonical segment semantic identity mismatch')
    return dict(version='source-rest-rig-3',units='m',axes='right-handed Y-up',names=names,parents=parents,
        neutral_joints=rest.tolist(),geometry_policy='fixed_for_actor_across_all_windows',stock_mesh_fk_compatible=False,
        observed_nodes=[j in known for j in range(count)],source_nodes=[CANONICAL_BODIES[known[j]] if j in known else None for j in range(count)],
        segment_frame_basis=np.tile(np.eye(3),(count,1,1)).tolist(),decoded_native_right_basis=np.eye(3).tolist(),
        source_canonical_basis=B.tolist(),canonical_basis=np.eye(3).tolist(),rotation_gauge='frozen canonical chart; no hub direction transport; missing twist numerical gauge never observed',
        source_static_geometry=actor['source_model'],template_topology=ref,window_geometry_updates=0)


def align_direction(rotation,rest_vector,target):
    """Deterministic minimal swing; original axial gauge retained, not observed."""
    a=rotation@rest_vector;an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(target,axis=1)
    good=(an>1e-12)&(bn>1e-12);a=a/np.maximum(an[:,None],1e-12);b=target/np.maximum(bn[:,None],1e-12)
    cross=np.cross(a,b);s=np.linalg.norm(cross,axis=1);c=np.clip(np.sum(a*b,axis=1),-1,1)
    axis=np.divide(cross,s[:,None],out=np.zeros_like(cross),where=s[:,None]>1e-12)
    opposite=good&(s<1e-12)&(c<0)
    for i in np.flatnonzero(opposite):
        seed=np.eye(3)[np.argmin(abs(a[i]))];v=np.cross(a[i],seed);axis[i]=v/np.linalg.norm(v)
    delta=Rotation.from_rotvec(axis*np.arctan2(s,c)[:,None]).as_matrix()
    out=rotation.copy();out[good]=delta[good]@rotation[good]
    return out


def retarget(record,rig):
    names=rig['names'];parents=rig['parents'];rest=np.array(rig['neutral_joints']);B=np.array(rig['source_canonical_basis'])
    n=len(record['time']);count=len(names);T=record['frames'];R=np.tile(np.eye(3),(n,count,1,1))
    P=np.zeros((n,count,3));pv=np.zeros((n,count),bool);rv=pv.copy();lookup={j:CANONICAL_BODIES.index(s) for j,s in enumerate(rig['source_nodes']) if s}
    for j,p in enumerate(parents):
        P[:,j]=T[:,0,:3,3] if p<0 else P[:,p]+R[:,p]@(rest[j]-rest[p])
        if j in lookup:
            k=lookup[j];ok=record['rotation_valid'][:,k];R[ok,j]=T[ok,k,:3,:3]@B.T;rv[:,j]=ok;pv[:,j]=record['position_valid'][:,k]
            if p>=0:R[~ok,j]=R[~ok,p]
            if k==0:
                # Numerical pose gauge from multiple rigid root anchors, only
                # when full rotation is absent; never promote rv to observed.
                anchors=[CANONICAL_BODIES.index(b) for b in ('Thorax','LThigh','RThigh')]
                js=[next(c for c,i in lookup.items() if i==a) for a in anchors]
                for f in np.flatnonzero(~ok & record['position_valid'][:,0]):
                    use=record['position_valid'][f,anchors]
                    a=rest[js][use]-rest[j];b=T[f,anchors,:3,3][use]-T[f,0,:3,3]
                    if len(a)>=2 and np.linalg.matrix_rank(a,tol=1e-10)>=2:
                        u,_,vt=np.linalg.svd(b.T@a);R[f,j]=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
            elif k==1:
                ids=[CANONICAL_BODIES.index(b) for b in ('Thorax','Head','LUpperArm','RUpperArm')]
                head=next(c for c,i in lookup.items() if i==2)
                def triad(up,right):
                    y=up/np.linalg.norm(up);z=right-y*np.dot(y,right);z/=np.linalg.norm(z);return np.column_stack([np.cross(y,z),y,z])
                for f in np.flatnonzero(~ok & record['position_valid'][:,ids].all(1)):
                    up=T[f,2,:3,3]-T[f,1,:3,3];right=T[f,4,:3,3]-T[f,3,:3,3]
                    if np.linalg.norm(np.cross(up,right))>1e-10:
                        R[f,j]=triad(up,right)@triad(rest[head]-rest[j],np.array([0.,0.,1.])).T
        elif p>=0:R[:,j]=R[:,p]
        children=[c for c,par in enumerate(parents) if par==j]
        c=children[0] if len(children)==1 else None
        while c is not None and c not in lookup:
            cs=[i for i,par in enumerate(parents) if par==c];c=cs[0] if len(cs)==1 else None
        if c is not None:
            l=lookup[c];good=record['position_valid'][:,l].copy()
            if j in lookup:good &= record['position_valid'][:,lookup[j]]
            origin=T[:,lookup[j],:3,3] if j in lookup else P[:,j]
            moved=align_direction(R[:,j],rest[c]-rest[j],T[:,l,:3,3]-origin)
            R[good,j]=moved[good]
    # Retargeting is an explicit loss. Missing original points never turn into
    # independently observed auxiliary/scaffold nodes in the exported masks.
    pv &= record['position_valid'][:,0,None]
    return P,R,pv,rv


def serialize(method,record,rig,dest,history=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=False)
    P,R,pv,rv=retarget(record,rig);n=len(P);names=rig['names'];parents=rig['parents'];t=record['time']
    fps=1/np.median(np.diff(t));refs=[]
    def save(name,**kw):
        path=dest/name;path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**kw);refs.append(asset(path))
    if method in POSITION_METHODS:
        # HumanML22 position channel only. No rotation-6D truth is emitted.
        if method=='omnicontrol':
            from .s7_humanml_codec import roundtrip
            f,decoded=roundtrip(P)
            save('raw/features.npz',features=f[None,None],position_valid=pv[:-1],times=t[:-1],world_origin_xz=P[0,0,[0,2]],
                rotation_6d_observed=False,derived_fields_only=True)
            save('motion.npz',joints=decoded@Y_TO_Z.T,joint_names=names,fps=fps,times=t[:-1],position_valid=pv[:-1])
        else:save('motion.npz',joints=P@Y_TO_Z.T,joint_names=names,fps=fps,times=t,position_valid=pv)
        return refs
    local=np.stack([R[:,j] if p<0 else R[:,p].transpose(0,2,1)@R[:,j] for j,p in enumerate(parents)],1)
    common=dict(fps=fps,times=t,position_valid=pv,rotation_valid=rv)
    if method=='kimodo':save('motion.npz',posed_joints=P,global_rot_mats=R,local_rot_mats=local,**common)
    elif method=='primal':
        if history is None or len(history['time'])!=2 or np.max(history['time'])>=t[0]:
            raise ValueError('PRIMAL requires two strictly past declared input context frames')
        pose=np.concatenate([P[:,0],Rotation.from_matrix(local.reshape(-1,3,3)).as_rotvec().reshape(n,66)],1)
        save('factorial/reference.npz',pose=pose[None],joints=P[None],**common)
        hp,hr,hpv,hrv=retarget(history,rig)
        hl=np.stack([hr[:,j] if p<0 else hr[:,p].transpose(0,2,1)@hr[:,j] for j,p in enumerate(parents)],1)
        hpose=np.concatenate([hp[:,0],Rotation.from_matrix(hl.reshape(-1,3,3)).as_rotvec().reshape(2,66)],1)
        save('factorial/initial_history.npz',pose=hpose[None],betas=np.zeros((1,2,16)),times=history['time'],position_valid=hpv,rotation_valid=hrv,
            shape_provenance='fixed declared input rig; betas are template placeholders, not actor measurements')
    else:
        point=dict(joints=P@Y_TO_Z.T,joint_names=names,**common)
        if method=='chois':
            renamed=[x+'_body' if x in ('left_wrist','right_wrist') else x for x in names]+['left_wrist','right_wrist']
            point.update(joints=np.concatenate([point['joints'],point['joints'][:,[20,21]]],1),joint_names=renamed,
                position_valid=np.concatenate([pv,np.zeros((n,2),bool)],1))
        if method=='ardy':point['global_rotations']=Y_TO_Z@R
        if method=='closd':
            aliases=public_names(names);ids=[aliases.index(name) for name in HUMANML]
            point.update(joints=P[:,ids]@Y_TO_Z.T,joint_names=HUMANML,position_valid=pv[:,ids])
        save('motion.npz',**point)
        if method=='chois':save('raw/native_prediction.npz',joints=point['joints'],global_rotations=Y_TO_Z@R)
        if method=='closd':save('native_physics.npz',joints=P@Y_TO_Z.T,rotations_xyzw=Rotation.from_matrix((Y_TO_Z@R).reshape(-1,3,3)).as_quat().reshape(n,len(names),4),body_names=names,position_valid=pv,rotation_valid=rv,
            dof_positions_available=False,contact_forces_available=False)
        if method=='dart':save('smplx_params.npz',transl=P[:,0]@Y_TO_Z.T,global_orient=Y_TO_Z@local[:,0],body_pose=local[:,1:],betas=np.zeros((n,10)),gender='male',pelvis_delta=np.zeros(3),fps=fps)
    refs.append(write_new(dest/'input_rig.json',rig))
    return refs
