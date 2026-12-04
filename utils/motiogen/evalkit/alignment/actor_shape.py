"""Fixed joint attachment invariants for source-declared common actor geometry."""
from __future__ import annotations
from itertools import combinations
import numpy as np
from .native import offset_frames


def joint_attachment_distances(path):
    groups={}
    for name,frame in offset_frames(path).items():
        parent=frame['parent']
        if parent=='/ground':continue
        if not parent.startswith('/bodyset/'):raise ValueError('Expected explicitly body-attached source frames')
        groups.setdefault(parent,[]).append((name,np.asarray(frame['translation'])))
    return {body+'::'+a[0]+'::'+b[0]:float(np.linalg.norm(a[1]-b[1]))
            for body,points in sorted(groups.items()) for a,b in combinations(sorted(points),2)}


def compare_shapes(left,right,position_precision_m):
    """A d/4 lower bound permits both models and both endpoints to move.

    Distances are invariant under arbitrary per-body SE(3) frame changes.
    No pose optimizer, mean geometry or fitted registration supplies this test.
    """
    if not np.isfinite(position_precision_m) or position_precision_m<=0:raise ValueError('Positive declared numerical precision required')
    if left.keys()!=right.keys():return {'status':'unmatched_source_attachment_semantics'}
    if not left:raise ValueError('No multi-attachment bodies available for comparison')
    keys=list(left);difference=np.abs(np.array([left[k]-right[k] for k in keys]));i=int(np.argmax(difference))
    lower=float(difference[i]/4)
    return {'status':'fixed_rigid_mapping_refuted' if lower>position_precision_m else 'not_refuted',
            'worst_attachment_pair':keys[i],'left_distance_m':left[keys[i]],'right_distance_m':right[keys[i]],
            'maximum_distance_difference_m':float(difference[i]),
            'any_common_model_endpoint_error_lower_bound_m':lower,
            'anatomical_truth_claim':False,'k_fit_used':False}
