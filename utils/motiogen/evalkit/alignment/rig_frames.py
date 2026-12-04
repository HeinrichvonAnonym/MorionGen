"""Fixed native-rig frame changes on one immutable actor geometry.

Only proper rotations of local frames are calibrated. Bone lengths and joint
centres cannot change. Unidentifiable axial orientation uses an explicit gauge,
not a claim of recovered anatomical axes.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def frame_rotations(target_offsets, source_offsets, parents):
    target=np.asarray(target_offsets,float);source=np.asarray(source_offsets,float)
    if target.shape!=source.shape or target.shape!=(len(parents),3) or not np.isfinite([target,source]).all():
        raise ValueError('Paired finite fixed native geometry required')
    bases=np.tile(np.eye(3),(len(parents),1,1)); parts=[]
    for i in range(len(parents)):
        children=[j for j,p in enumerate(parents) if p==i]
        usable=[j for j in children if min(np.linalg.norm(target[j]),np.linalg.norm(source[j]))>1e-12]
        rank=0
        if usable:
            a=target[usable];b=source[usable]
            singular=np.linalg.svd(a,compute_uv=False)
            rank=int(np.count_nonzero(singular>max(a.shape)*np.finfo(float).eps*singular[0]))
            if rank==1:
                # Minimal rotation fixes the unobserved twist gauge explicitly.
                u=a[0]/np.linalg.norm(a[0]);v=b[0]/np.linalg.norm(b[0]);cross=np.cross(u,v)
                angle=np.arctan2(np.linalg.norm(cross),u@v)
                if np.linalg.norm(cross)>1e-14:
                    bases[i]=Rotation.from_rotvec(cross/np.linalg.norm(cross)*angle).as_matrix()
                elif u@v<0:
                    axis=np.eye(3)[np.argmin(abs(u))];axis=np.cross(u,axis);axis/=np.linalg.norm(axis)
                    bases[i]=Rotation.from_rotvec(np.pi*axis).as_matrix()
            else:
                u,_,vh=np.linalg.svd(b.T@a);d=np.eye(3);d[-1,-1]=np.linalg.det(u@vh)
                bases[i]=u@d@vh
        residual=np.linalg.norm((bases[i]@target[children].T).T-source[children],axis=-1) if children else np.zeros(0)
        parts.append({'body_index':i,'children':children,'direction_rank':rank,
                      'unidentified_axial_frame':rank<2,'gauge':'minimal rotation' if rank==1 else 'identity' if rank==0 else 'source child-direction frame',
                      'maximum_offset_error_m':float(residual.max(initial=0)),
                      'lengths_preserved':True})
    return bases,parts


def map_local_rotations(local, bases, parents):
    local=np.asarray(local,float);bases=np.asarray(bases,float)
    if local.ndim!=4 or local.shape[1:]!=(len(parents),3,3) or bases.shape!=(len(parents),3,3):
        raise ValueError('Local frame mapping layout differs')
    result=np.empty_like(local)
    for i,parent in enumerate(parents):
        result[:,i]=local[:,i]@bases[i] if parent<0 else bases[parent].T@local[:,i]@bases[i]
    return result
