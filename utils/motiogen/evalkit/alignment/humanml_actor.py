"""A shared publisher-derived HumanML virtual actor, with explicit gauge frames."""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from .humanml_observations import position_parents
from .humanml_rotations import decode_local, orientation_parents, compose_bone_frames
from .point_sources import decode_humanml_ric


def ric_local_points(features):
    f=np.asarray(features,float)
    if f.ndim!=2 or f.shape[1]!=263 or not np.isfinite(f[:,:67]).all():
        raise ValueError('Finite original HumanML point fields required')
    root=np.zeros((len(f),1,3));root[:,0,1]=f[:,3]
    return np.concatenate([root,f[:,4:67].reshape(-1,21,3)],axis=1)


def source_lengths(features, parents):
    points=ric_local_points(features)
    return np.linalg.norm(points[:,1:]-points[:,parents[1:]],axis=-1)


def calibrate_publisher_geometry(records, parents, raw_offsets):
    if len(records)<2 or len({r['id'] for r in records})!=len(records):
        raise ValueError('Two distinct original publisher calibration records required')
    means=[source_lengths(r['features'],parents).mean(0) for r in records]
    lengths=np.r_[0.,np.mean(means,axis=0)]
    axes=np.asarray(raw_offsets,float)
    if axes.shape!=(22,3) or np.any(axes[0]!=0) or np.any(np.linalg.norm(axes[1:],axis=-1)!=1):
        raise ValueError('Registered native unit incoming-bone axes required')
    return axes*lengths[:,None]


def coordinates(features, chains):
    """Frozen change from native orientation tree to OSIM positional tree.

    Every body's world frame remains its original incoming-bone gauge. Root
    heading and terminal gauges are not certified anatomical orientations.
    """
    parents=position_parents(chains)
    world=compose_bone_frames(decode_local(features),orientation_parents(chains))
    local=world.copy()
    for j,parent in enumerate(parents[1:],1):local[:,j]=world[:,parent].swapaxes(-1,-2)@world[:,j]
    angles=Rotation.from_matrix(local.reshape(-1,3,3)).as_euler('XYZ').reshape(len(world),22,3)
    root=decode_humanml_ric(features)[:,0]
    return angles,root,world


def bone_fk(world, root, offsets, parents):
    points=np.empty(world.shape[:2]+(3,));points[:,0]=root
    for j,parent in enumerate(parents[1:],1):points[:,j]=points[:,parent]+world[:,j]@offsets[j]
    return points


def geometry_roundoff_bound(features, parents):
    """Conditional float32 local-coordinate bound, fixed without test residuals.

    The preprocessing chain has at most six edges. Per edge budget 64 scalar
    operations covers a 3x3 matrix product and offset-vector multiply/add.
    Add 64 for the quaternion RIC change and coordinate subtraction. Propagate
    absolute coordinate magnitudes through length subtraction and norm (8).
    This is implementation/serialization evidence, not measurement accuracy.
    """
    u=np.finfo('float32').eps/2;n=6*64+64+8;gamma=n*u/(1-n*u)
    p=ric_local_points(features);extent=np.linalg.norm(p[:,1:],axis=-1)+np.linalg.norm(p[:,parents[1:]],axis=-1)
    return 2*gamma*(1+extent)
