"""Separate source trajectory lengths from orientation/connector closure.

Only original body origins, original rotations and literal local connectors
are used. No body fit, joint-centre calibration, K or source repair is involved.
Distances between adjacent body origins are explicitly named: they are not
automatically independently measured anatomical bone lengths.
"""
from __future__ import annotations
import numpy as np


def runs(mask):
    indices=np.flatnonzero(mask)
    if not len(indices):return []
    groups=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    return [[int(x[0]),int(x[-1])+1] for x in groups]


def describe(values,threshold):
    x=np.asarray(values,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Every original frame must have a finite scalar')
    bad=abs(x)>threshold
    return {'quantile_probabilities':[0.,.5,.95,.99,1.],
            'signed_quantiles_m':np.quantile(x,[0.,.5,.95,.99,1.]).tolist(),
            'absolute_quantiles_m':np.quantile(abs(x),[0.,.5,.95,.99,1.]).tolist(),
            'maximum_absolute_frame':int(np.argmax(abs(x))),
            'above_reporting_threshold_frames':int(bad.sum()),
            'total_frames':len(x),'above_reporting_threshold_fraction':float(bad.mean()),
            'above_reporting_threshold_runs_half_open':runs(bad)}


def inspect_chain(definition,positions,rotations,threshold_m):
    p,r=np.asarray(positions,float),np.asarray(rotations,float);tree=definition['tree']
    names=tree['names'];n=len(names)
    if (p.ndim!=3 or p.shape[1:]!=(n,3) or r.shape!=(len(p),n,3,3)
            or not np.isfinite(p).all() or not np.isfinite(r).all() or not threshold_m>0):
        raise ValueError('Original finite body positions/rotations and explicit reporting threshold required')
    # When child connectors are zero, the child body origin is its declared
    # proximal joint centre. Never silently equate them otherwise.
    if np.any(np.asarray(tree['child_connector_m'])!=0):
        raise ValueError('Body-origin length interpretation needs original zero child connectors')
    rows=[]
    for child in tree['topological_order'][1:]:
        parent=tree['parents'][child];offset=np.asarray(tree['parent_connector_m'][child],float)
        observed=p[:,child]-p[:,parent]
        nominal=float(np.linalg.norm(offset));length=np.linalg.norm(observed,axis=-1)
        gap=observed-np.einsum('tij,j->ti',r[:,parent],offset)
        residual=np.linalg.norm(gap,axis=-1)
        rows.append({'joint':tree['joint_names'][child],'parent_body':names[parent],'child_body':names[child],
            'declared_origin_distance_m':nominal,
            'observed_origin_distance_range_m':[float(length.min()),float(length.max())],
            'within_record_origin_distance_span_m':float(np.ptp(length)),
            'origin_distance_minus_declared':describe(length-nominal,threshold_m),
            'declared_connector_separation':describe(residual,threshold_m),
            'interpretation':'Adjacent original body-origin distance, distinct from full connector closure and anatomical bone length'})
    return rows
