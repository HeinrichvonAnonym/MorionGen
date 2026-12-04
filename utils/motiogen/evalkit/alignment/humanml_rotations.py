"""Native HumanML263 rotation fields, kept separate from RIC point positions.

These are the codec's bone frames. The training encoder derives them from joint
positions using a shortest-arc gauge; channel presence is not evidence that
anatomical segment twist survived the original source conversion.
"""
from __future__ import annotations
import numpy as np


def cont6d_matrix(values):
    """Independent Gram-Schmidt implementation; native SDK uses cross products."""
    a=np.asarray(values,float)
    if a.shape[-1]!=6 or not np.isfinite(a).all():raise ValueError('Finite native six-dimensional rotations required')
    first=a[...,:3];second=a[...,3:];length=np.linalg.norm(first,axis=-1)
    if np.any(length==0):raise ValueError('Undefined first native rotation axis')
    x=first/length[...,None]
    orthogonal=second-np.sum(second*x,axis=-1)[...,None]*x
    height=np.linalg.norm(orthogonal,axis=-1)
    if np.any(height==0):raise ValueError('Collinear native rotation axes are unobservable')
    y=orthogonal/height[...,None];z=np.cross(x,y)
    return np.stack([x,y,z],axis=-1)


def decode_local(features):
    f=np.asarray(features,float)
    if f.ndim!=2 or f.shape[1]!=263 or not len(f) or not np.isfinite(f[:,:193]).all():
        raise ValueError('Full finite HumanML263 root/position/rotation channels required')
    angle=2*np.r_[0.,np.cumsum(f[:-1,0])];c=np.cos(angle);s=np.sin(angle)
    root=np.zeros((len(f),3,3));root[:,1,1]=1
    root[:,0,0]=root[:,2,2]=c;root[:,0,2]=s;root[:,2,0]=-s
    return np.concatenate([root[:,None],cont6d_matrix(f[:,67:193].reshape(-1,21,6))],axis=1)


def orientation_parents(chains,joints=22):
    parents=[None]*joints;parents[0]=-1
    for chain in chains:
        if len(chain)<2:raise ValueError('Empty native kinematic chain')
        # Native HumanML FK restarts orientation from root even for chains whose
        # positional origin is spine3. Do not silently use the position tree.
        previous=0
        for child in chain[1:]:
            if not 0<child<joints or parents[child] is not None:raise ValueError('Ambiguous native rotation topology')
            parents[child]=previous;previous=child
    if any(p is None for p in parents) or any(p>=i for i,p in enumerate(parents)):
        raise ValueError('Incomplete/non-topological native rotation definitions')
    return parents


def compose_bone_frames(local,parents):
    local=np.asarray(local,float)
    if local.ndim!=4 or local.shape[1:]!=(len(parents),3,3):raise ValueError('Native rotation roster mismatch')
    result=np.empty_like(local)
    for j,parent in enumerate(parents):result[:,j]=local[:,j] if parent==-1 else result[:,parent]@local[:,j]
    return result


def native_roundoff_bound(features,parents):
    """Input-derived float32 bounds; no observed discrepancy determines limits.

    64u covers vector arithmetic/normalization and matrix products. The inverse
    axis span propagates six-dimensional chart conditioning. Cumulative root
    half-yaw uses gamma_T and four-ulp sin/cos error. This is a decoder fidelity
    bound, not a biological/model or independent measurement allowance.
    """
    f=np.asarray(features,float);a=f[:,67:193].reshape(-1,21,6)
    x=a[...,:3];y=a[...,3:];lx=np.linalg.norm(x,axis=-1);ly=np.linalg.norm(y,axis=-1)
    if np.any(lx==0):raise ValueError('Undefined six-dimensional rotation chart')
    height=np.linalg.norm(np.cross(x/lx[...,None],y),axis=-1)
    if np.any(height==0):raise ValueError('Unobservable native second axis')
    u=np.finfo('float32').eps/2;gamma=64*u/(1-64*u)
    local=gamma*(1+ly/lx)*(1+ly/height)*8
    n=len(f)
    if (n+8)*u>=.01:raise ValueError('Clock outside registered float32 accumulation domain')
    angle_sum=np.r_[0.,np.cumsum(abs(f[:-1,0]))]
    root=4*(n+8)*u/(1-(n+8)*u)*angle_sum+32*u
    bound=np.concatenate([root[:,None],local],axis=1)
    result=np.empty_like(bound)
    for j,parent in enumerate(parents):result[:,j]=bound[:,j] if parent==-1 else result[:,parent]+bound[:,j]+16*u
    return bound,result
