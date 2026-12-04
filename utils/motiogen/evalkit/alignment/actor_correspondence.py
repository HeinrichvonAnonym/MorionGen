"""Necessary geometry witnesses for frozen, explicitly named actor pairs."""
from __future__ import annotations
import numpy as np


def limb_lengths(geometry, correspondence):
    names=geometry['names'];parents=geometry['parents'];offsets=np.asarray(geometry['offsets_m'],float)
    if offsets.shape!=(len(names),3) or not np.isfinite(offsets).all():
        raise ValueError('Frozen finite source geometry required')
    result={}
    for label,(parent_name,child_name) in correspondence.items():
        parent=names.index(parent_name);child=names.index(child_name)
        if parents[child]!=parent:raise ValueError('Declared joint centres are not directly connected: '+label)
        # The length is invariant for both parent-frame and incoming-child-frame
        # offsets. Never compare world zero poses with different rest rotations.
        length=float(np.linalg.norm(offsets[child]));u=np.finfo(float).eps/2
        # 3 squares, 2 adds, sqrt, and serialization of exact frozen floats.
        # 16 operations is conservative for this scalar invariant; no skin,
        # body approximation or 5 mm admission allowance enters this check.
        bound=float(16*u/(1-16*u)*float(np.abs(offsets[child]).sum()))
        result[label]={'length_m':length,'arithmetic_bound_m':bound,'parent':parent_name,'child':child_name}
    return result


def compare_actor_geometry(source, target):
    if not source or set(source)!=set(target):raise ValueError('The complete registered invariant set is required')
    rows={}
    for key,a in source.items():
        b=target[key];difference=abs(a['length_m']-b['length_m']);bound=a['arithmetic_bound_m']+b['arithmetic_bound_m']
        rows[key]={'source_length_m':a['length_m'],'target_length_m':b['length_m'],
            'difference_m':difference,'arithmetic_bound_m':bound,'incompatible_joint_centre_geometry':difference>bound}
    return {'invariants':rows,'fixed_joint_centre_congruence_refuted':any(v['incompatible_joint_centre_geometry'] for v in rows.values()),
        'maximum_length_difference_m':max(v['difference_m'] for v in rows.values()),
        'actor_identity_inferred_from_similar_geometry':False,'scaling_or_retargeting_applied':False,
        'scope':'Necessary correspondence at the explicitly declared joint centres of the frozen objects; not a claim that semantic joint centres are anatomical measurements'}
