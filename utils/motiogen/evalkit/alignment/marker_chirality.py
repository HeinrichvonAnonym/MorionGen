"""Independent oriented-distance diagnostics for frozen optical clusters.

The signed distance to three named points is invariant under proper rigid
motion. It does not identify which source label/point is wrong, establish a
measurement bound, or authorize reflection/relabeling of an observation.
"""
from __future__ import annotations
from itertools import combinations,permutations
import numpy as np
from .marker_clusters import track


def describe(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return {'count':int(a.size),'minimum':float(a.min()) if a.size else None,
            'median':float(np.median(a)) if a.size else None,
            'maximum':float(a.max()) if a.size else None}


def runs(mask):
    """Inclusive zero-based source frame ranges, without dropping gaps."""
    ids=np.flatnonzero(mask)
    if not len(ids):return []
    groups=np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1)
    return [[int(g[0]),int(g[-1])] for g in groups]


def oriented_distance(points,support,target):
    p=np.asarray(points,float);a,b,c=support
    cross=np.cross(p[:,b]-p[:,a],p[:,c]-p[:,a]);norm=np.linalg.norm(cross,axis=-1)
    with np.errstate(invalid='ignore',divide='ignore'):
        normal=cross/norm[:,None]
        height=np.einsum('ti,ti->t',p[:,target]-p[:,a],normal)
    valid=np.isfinite(p[:,[a,b,c,target]]).all((1,2))&(norm>0)
    height[~valid]=np.nan;normal[~valid]=np.nan
    return height,normal,norm


def label_correspondence(points,template):
    """Compare all label hypotheses using distances, without fitting a pose.

    This is a diagnostic over the original observations, not a selector used
    to repair data or output a motion. No residual becomes an accuracy bound.
    """
    p=np.asarray(points,float);t=np.asarray(template,float);n=len(t)
    if n not in (4,5) or p.shape[1:]!=t.shape:raise ValueError('Four or five named markers required')
    pairs=list(combinations(range(n),2));hypotheses=np.asarray(list(permutations(range(n))))
    expected=np.stack([np.linalg.norm(t[hypotheses[:,i]]-t[hypotheses[:,j]],axis=-1) for i,j in pairs],axis=-1)
    observed=np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=-1) for i,j in pairs],axis=-1)
    valid=np.isfinite(observed).all(-1);indices=np.flatnonzero(valid)
    winner=np.full(len(p),-1,dtype=int);best=np.full(len(p),np.nan);gap=best.copy();identity_cost=best.copy()
    for start in range(0,len(indices),512):
        ids=indices[start:start+512];cost=np.sqrt(np.mean((observed[ids,None]-expected[None])**2,axis=-1))
        rank=np.argsort(cost,axis=-1);winner[ids]=rank[:,0]
        sorted_cost=np.take_along_axis(cost,rank[:,:2],axis=1)
        best[ids]=sorted_cost[:,0];gap[ids]=sorted_cost[:,1]-sorted_cost[:,0];identity_cost[ids]=cost[:,0]
    rows=[]
    for index in np.unique(winner[valid]):
        selected=winner==index
        rows.append({'observed_slot_to_frozen_marker':hypotheses[index].tolist(),
            'frames':int(selected.sum()),'frame_ranges':runs(selected),
            'distance_rms_m':describe(best[selected]),'runner_up_rms_gap_m':describe(gap[selected])})
    return {'complete_frames':int(valid.sum()),'original_identity_distance_rms_m':describe(identity_cost),
            'best_hypothesis_distance_rms_m':describe(best),'hypotheses_observed':sorted(rows,key=lambda r:-r['frames']),
            'label_repair_applied':False,'decision':'diagnostic only; runner-up separation is not independent measurement uncertainty'}


def diagnose(points,calibration,recording_id,target):
    p=np.asarray(points,float);template=np.asarray(calibration['template_m'],float)
    support=calibration['support_indices']
    if target in support:raise ValueError('An independent withheld target is required')
    expected,local_normal,_=oriented_distance(template[None],support,target)
    if not np.isfinite(expected[0]) or expected[0]==0:raise ValueError('Frozen chirality is unidentifiable')
    height,normal,area=oriented_distance(p,support,target)
    frames,reconstruction=track(p,calibration,recording_id)
    valid=np.isfinite(height)&np.isfinite(frames).all((1,2))
    height[~valid]=np.nan
    rotated_normal=frames[:,:3,:3]@local_normal[0]
    prediction=frames[:,:3,:3]@template[target]+frames[:,:3,3]
    residual=p[:,target]-prediction
    normal_component=np.einsum('ti,ti->t',residual,normal)
    sign_opposite=valid&(height*expected[0]<0)
    pair_indices=[(i,j) for i in range(len(template)) for j in range(i+1,len(template))]
    native_distances=np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=-1) for i,j in pair_indices],axis=-1)
    template_distances=np.asarray([np.linalg.norm(template[i]-template[j]) for i,j in pair_indices])
    complete=np.isfinite(native_distances).all(-1)
    # Sorted distances are invariant to permutation, but cannot distinguish
    # a reflection. They remain descriptive, never an admission threshold.
    permutation_difference=abs(np.sort(native_distances[complete],axis=-1)-np.sort(template_distances)).max(-1)
    alternate_planes=[]
    for anchors in combinations([i for i in range(len(template)) if i!=target],3):
        reference,_,_=oriented_distance(template[None],anchors,target)
        observed,_,_=oriented_distance(p,anchors,target)
        finite=np.isfinite(observed)
        alternate_planes.append({'support_indices':list(anchors),'frozen_height_m':float(reference[0]),
            'source_height_m':describe(observed),'valid_frames':int(finite.sum()),
            'opposite_sign_frames':int(np.sum(finite&(observed*reference[0]<0)))})
    adjacent=np.flatnonzero(valid[1:]&valid[:-1]&(np.sign(height[1:])!=np.sign(height[:-1])))+1
    transitions=[]
    for index in adjacent:
        displacement=np.linalg.norm(p[index]-p[index-1],axis=-1)
        transitions.append({'previous_frame':int(index-1),'frame':int(index),
            'previous_height_m':float(height[index-1]),'height_m':float(height[index]),
            'marker_displacement_m':[float(v) if np.isfinite(v) else None for v in displacement]})
    return {
        'source_frames':len(p),'valid_frames':int(valid.sum()),'missing_or_degenerate_frames':int((~valid).sum()),
        'frozen_signed_height_m':float(expected[0]),'source_signed_height_m':describe(height),
        'opposite_sign_frames':int(sign_opposite.sum()),'opposite_sign_frame_ranges':runs(sign_opposite),
        'signed_height_difference_m':describe(height-expected[0]),
        'absolute_height_difference_m':describe(abs(height)-abs(expected[0])),
        'support_cross_product_norm_m2':describe(area[valid]),
        'native_signed_height_vs_fitted_normal_residual_difference_m':describe(abs(normal_component[valid]-(height[valid]-expected[0]))),
        'fitted_support_normal_error':describe(np.linalg.norm(rotated_normal[valid]-normal[valid],axis=-1)),
        'fitted_rotation_det_minus_one':describe(abs(np.linalg.det(frames[valid,:3,:3])-1)),
        'target_reconstruction':reconstruction['markers'][target],
        'permutation_invariant_max_pair_distance_difference_m':describe(permutation_difference),
        'named_pair_distance_differences':[{'indices':[i,j],'difference_m':describe(native_distances[:,n]-template_distances[n])}
                                           for n,(i,j) in enumerate(pair_indices)],
        'all_withheld_target_planes':alternate_planes,'adjacent_sign_transitions':transitions,
        'mapping_rotation_uses_only_frozen_support_markers':True,
        'reflection_or_relabeling_applied':False,'A_qualified':False,'k_fit_used':False}
