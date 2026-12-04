"""NumPy HumanML extract_features equations, using positions only.

The declared SDK's 20-frame Gaussian is a heading *encoding gauge*, not a
filter on decoded joint positions. This is offline R-to-D conversion, never
called by the causal fitter. T-1 output, masks and codec loss remain explicit.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from .point_sources import decode_humanml_ric

CHAINS=((0,2,5,8,11),(0,1,4,7,10),(0,3,6,9,12,15),(9,14,17,19,21),(9,13,16,18,20))
AXES=np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,-1,0],[0,1,0],
    [0,-1,0],[0,-1,0],[0,1,0],[0,0,1],[0,0,1],[0,1,0],[1,0,0],[-1,0,0],
    [0,0,1],[0,-1,0],[0,-1,0],[0,-1,0],[0,-1,0],[0,-1,0],[0,-1,0]],float)


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norm<1e-12):raise ValueError('Undefined HumanML positional direction')
    return x/norm


def between(a,b):
    a,b=np.broadcast_arrays(a,b);v=np.cross(a,b)
    w=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+np.sum(a*b,axis=-1)
    return unit(np.concatenate([w[...,None],v],axis=-1))


def multiply(a,b):
    return np.concatenate([a[...,:1]*b[...,:1]-np.sum(a[...,1:]*b[...,1:],axis=-1,keepdims=True),
        a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+np.cross(a[...,1:],b[...,1:])],axis=-1)


def matrix(q):return Rotation.from_quat(q[..., [1,2,3,0]].reshape(-1,4)).as_matrix().reshape(q.shape[:-1]+(3,3))


def encode(points):
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(22,3) or len(p)<2 or not np.isfinite(p).all():raise ValueError('Finite HumanML22 numeric input required')
    # SDK skeleton.inverse_kinematics_np deliberately uses this exact index order.
    across=unit(p[:,1]-p[:,2]+p[:,17]-p[:,16])
    forward=unit(gaussian_filter1d(np.cross([0.,1.,0.],across),20,axis=0,mode='nearest'))
    root=between(forward,np.array([0.,0.,1.]));root[0]=[1,0,0,0]
    q=np.zeros((len(p),22,4));q[:,0]=root
    for chain in CHAINS:
        parent=root
        for a,b in zip(chain[:-1],chain[1:]):
            world=between(AXES[b],unit(p[:,b]-p[:,a]))
            q[:,b]=multiply(parent*np.array([1,-1,-1,-1]),world)
            parent=multiply(parent,q[:,b])
    R=matrix(root);local=p.copy();local[:,:,[0,2]]-=p[:,0:1,[0,2]]
    local=np.einsum('tij,tkj->tki',R,local)
    velocity=np.einsum('tij,tj->ti',R[1:],np.diff(p[:,0],axis=0))
    angular=multiply(root[1:],root[:-1]*np.array([1,-1,-1,-1]))
    rotations=matrix(q[:,1:]);six=np.concatenate([rotations[...,0],rotations[...,1]],axis=-1)
    local_velocity=np.einsum('tij,tkj->tki',R[:-1],np.diff(p,axis=0))
    contact=np.sum(np.diff(p[:,[7,10,8,11]],axis=0)**2,axis=-1)<.002
    return np.concatenate([np.arcsin(np.clip(angular[:,2:3],-1,1)),velocity[:,[0,2]],p[:-1,0,1:2],
        local[:-1,1:].reshape(len(p)-1,63),six[:-1].reshape(len(p)-1,126),
        local_velocity.reshape(len(p)-1,66),contact.astype(float)],axis=1)


def roundtrip(points):
    f=encode(points);decoded=decode_humanml_ric(f)
    # Only the retained first positional input supplies the world-origin gauge.
    decoded[:,:,[0,2]]+=np.asarray(points)[0,0,[0,2]]
    return f,decoded
