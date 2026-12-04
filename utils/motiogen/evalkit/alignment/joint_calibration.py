"""Identify fixed joint centres from independent segment frames, with gauge checks.

No K fit or template pose is used. For frames P and C of the two segments,
P [a,1] = C [b,1] gives a linear calibration problem in the two local centres.
A hinge's unresolved axial component remains unresolved; a pseudoinverse value
is never presented as a uniquely measured anatomical centre.
"""
from __future__ import annotations
import numpy as np

from .transforms import inverse, validate_transforms


def joint_centres(parent_frames, child_frames, precision, recording_ids):
    p = validate_transforms(parent_frames, precision); c = validate_transforms(child_frames, precision)
    ids = np.asarray(recording_ids, str)
    if p.ndim != 3 or p.shape != c.shape or ids.shape != (len(p),) or len(p) < 3:
        raise ValueError('Paired observed frames and recording-family identities required')
    if np.any(ids == ''): raise ValueError('Empty recording-family identity')
    relative = inverse(p) @ c
    a = np.concatenate([np.broadcast_to(np.eye(3), (len(p),3,3)), -relative[:,:3,:3]], axis=-1)
    b = relative[:,:3,3]
    families, counts = np.unique(ids, return_counts=True)
    weights = np.array([1./(len(families)*counts[np.where(families == name)[0][0]]) for name in ids])
    matrix = (a*np.sqrt(weights[:,None,None])).reshape(-1,6)
    target = (b*np.sqrt(weights[:,None])).reshape(-1)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    rank_bound = max(matrix.shape)*np.finfo(float).eps*s[0]
    rank = int(np.count_nonzero(s>rank_bound))
    solution = vh[:rank].T @ ((u[:,:rank].T @ target)/s[:rank])
    residual = np.linalg.norm(np.einsum('tij,j->ti', a, solution)-b,axis=-1)
    # Frame errors perturb both the RHS and the coefficient matrices. This is
    # a conservative first-order identification diagnostic, not a measurement
    # uncertainty certificate. Numerical rank alone does not prove usable accuracy.
    noise = 2*precision.translation_m+2*precision.rotation_rad*np.linalg.norm(solution)
    radius = float(noise/s[-1]) if rank==6 else None
    return {'rank':rank, 'status':'identified' if rank==6 else 'unidentifiable',
            'parent_centre_m':solution[:3].tolist() if rank==6 else None,
            'child_centre_m':solution[3:].tolist() if rank==6 else None,
            'least_norm_representative':solution.tolist(), 'nullspace':vh[rank:].tolist(),
            'singular_values':s.tolist(), 'identification_radius_diagnostic_m':radius,
            'maximum_constraint_error_m':float(residual.max()),
            'recordings':{name:{'frames':int(np.count_nonzero(ids==name)),
                                'maximum_constraint_error_m':float(residual[ids==name].max())} for name in families},
            'anatomical_truth':False, 'k_fit_used':False}


def rigid_geometry_witness(left, right, translation_bound_m):
    """Test whether a fixed local rigid frame change could reconcile declarations.

    Pairwise distances between named, fixed points are invariant under arbitrary
    SE(3) frame calibration. A mismatch d imposes at least d/2 maximum endpoint
    mapping error between the two declarations, or d/4 when both are mapped to
    an optimally chosen common model. This is necessary, never sufficient.
    """
    shared=sorted(set(left)&set(right)); rows=[]
    for i,a in enumerate(shared):
        for b in shared[i+1:]:
            la=float(np.linalg.norm(np.subtract(left[a],left[b])))
            lb=float(np.linalg.norm(np.subtract(right[a],right[b])))
            difference=abs(la-lb)
            rows.append({'points':[a,b], 'left_distance_m':la, 'right_distance_m':lb,
                         'distance_difference_m':difference,
                         'best_common_endpoint_error_lower_bound_m':difference/4,
                         'rigid_frame_change_refuted':difference>4*translation_bound_m})
    return {'status':'incompatible' if any(r['rigid_frame_change_refuted'] for r in rows) else 'not_refuted',
            'pairs':rows, 'matching_points':shared,
            'scope':'Declared same fixed joint-centre semantics only; not a claim about actual human anatomy'}
