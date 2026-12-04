"""Observable HumanML quantities, without promoting bone gauges to body frames."""
from __future__ import annotations
import numpy as np
from .humanml_rotations import decode_local,compose_bone_frames,orientation_parents
from .point_sources import decode_humanml_ric


def position_parents(chains,joints=22):
    parents=[None]*joints;parents[0]=-1
    for chain in chains:
        for parent,child in zip(chain[:-1],chain[1:]):
            if not 0<=parent<child<joints or parents[child] is not None:
                raise ValueError('Ambiguous source point topology')
            parents[child]=parent
    if any(p is None for p in parents):raise ValueError('Incomplete source point topology')
    return parents


def bone_directions(frames,raw_offsets):
    frames=np.asarray(frames,float);axes=np.asarray(raw_offsets,float)
    if frames.ndim!=4 or frames.shape[1:]!=(22,3,3) or axes.shape!=(22,3):
        raise ValueError('Full HumanML22 rotation/axis roster required')
    if not np.isfinite(frames).all() or not np.isfinite(axes).all() or np.any(axes[0]!=0):
        raise ValueError('Finite declared source axes required; root has no incoming bone')
    length=np.linalg.norm(axes[1:],axis=-1)
    if np.any(length==0):raise ValueError('Missing source bone axis')
    directions=np.einsum('tjkl,jl->tjk',frames[:,1:],axes[1:]/length[:,None])
    return directions/np.linalg.norm(directions,axis=-1,keepdims=True)


def point_directions(points,parents):
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(22,3) or len(parents)!=22 or not np.isfinite(p).all():
        raise ValueError('Complete finite source point roster required')
    delta=p[:,1:]-p[:,parents[1:]];length=np.linalg.norm(delta,axis=-1)
    if np.any(length==0):raise ValueError('Coincident joint origins do not identify a direction')
    return delta/length[...,None]


def observe(features,chains,raw_offsets):
    """Keep RIC points and encoded bone directions as distinct source channels.

    Direction j belongs to the incoming parent(j)->j line, not to body j's
    anatomical axes. No target bone length, actor, axial twist or pose is fitted.
    """
    local=decode_local(features);frames=compose_bone_frames(local,orientation_parents(chains))
    return {'points_m':decode_humanml_ric(features),'encoded_bone_directions':bone_directions(frames,raw_offsets),
            'native_gauge_rotations':frames,'direction_children':np.arange(1,22),
            'direction_parents':np.array(position_parents(chains)[1:])}


def encoder_direction_bound(points,raw_offsets,parents):
    """Declared float32 operation/conditioning budget, independent of residuals.

    Each chain link uses shortest-arc construction (<=64 scalar operations),
    two quaternion products (<=64), and a matrix/6D conversion (<=128). The
    conservative 256-operation stage budget propagates along the longest chain.
    Near-antiparallel shortest arcs are explicit input-conditioned factors. The
    root gauge cancels in R * conjugate(R) * bone_quaternion; its normalization
    and product roundoff is included, not its accuracy as an anatomical heading.
    This remains implementation evidence, not a
    physical uncertainty or anatomical certificate.
    """
    p=np.asarray(points,float);directions=point_directions(p,parents);axes=np.asarray(raw_offsets,float)[1:]
    axes=axes/np.linalg.norm(axes,axis=-1,keepdims=True)
    span=np.sqrt(np.maximum(0.,2+2*np.einsum('tjk,jk->tj',directions,axes)))
    if not np.isfinite(span).all() or np.any(span==0):
        raise ValueError('Native shortest-arc singularity is unqualified')
    u=np.finfo('float32').eps/2;gamma=256*u/(1-256*u)
    per_link=8*gamma*(1+1/span)
    bound=8*gamma+6*np.max(per_link,axis=-1)[:,None]
    return np.broadcast_to(bound,span.shape)
