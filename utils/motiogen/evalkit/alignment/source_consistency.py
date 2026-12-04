"""Check supplied definitions against their own motion, without agent-made rigs.

Rest OFFSET and animated translation are distinct BVH fields. A difference
between them is not automatically a corrupt motion file. This inspection
separates valid source encoding, fixed effective geometry within a recording,
and agreement with the declared rest geometry. Cross-file actor reconciliation
is a separate question and must not overwrite these results.
"""
from __future__ import annotations
import numpy as np
from motion_retarget.bvh import parse_bvh
from .artifacts import identity


def inspect_scene_domain(payload, coordinate_scale_m):
    """Bound every world position before FK, retaining native Y-up coordinates.

    A rigid rotation preserves a vector norm. Root magnitude plus the longest
    path of local translation lengths bounds all world-coordinate magnitudes.
    The domain is the preregistered arithmetic scale, never a fitted error or
    a new physiological limit. Do not recenter a malformed source to rescue it.
    """
    if not np.isfinite(coordinate_scale_m) or coordinate_scale_m <= 0:
        raise ValueError('A frozen positive coordinate domain is required')
    bvh=parse_bvh(payload)
    if not len(bvh.frames) or not np.isfinite(bvh.frames).all():
        raise ValueError('Missing or nonfinite source frames')
    lengths=[];scene_extents=[]
    scene={0}
    if bvh.joints[0].name=='reference' and bvh.joints[1].name=='Hips':scene.add(1)
    for i,joint in enumerate(bvh.joints):
        local=np.broadcast_to(joint.offset,(bvh.frame_count,3)).copy()*.01
        for k,name in enumerate(joint.channels):
            if name.lower().endswith('position'):
                local[:,'XYZ'.index(name[0].upper())]=bvh.frames[:,joint.channel_start+k]*.01
        with np.errstate(over='ignore',invalid='ignore'):
            extent=np.linalg.norm(local,axis=-1)
        lengths.append(extent if joint.parent<0 else lengths[joint.parent]+extent)
        if i in scene:scene_extents.append(float(np.max(np.abs(local))))
    bound=float(np.max(np.stack(lengths)))
    return {'scene_domain_passed':bool(np.isfinite(bound) and bound<=coordinate_scale_m),
            'world_position_norm_upper_bound_m':bound if np.isfinite(bound) else None,
            'maximum_abs_scene_translation_m':max(scene_extents),
            'coordinate_domain_m':coordinate_scale_m,'world_up_axis':'Y',
            'scene_recentered':False}


def inspect_bvh(payload,arithmetic_bound_m):
    bvh=parse_bvh(payload)
    if not len(bvh.frames) or not np.isfinite(bvh.frames).all():raise ValueError('Missing or nonfinite source frames')
    if not np.isfinite(bvh.fps) or bvh.fps<=0:raise ValueError('Invalid source clock')
    names=[j.name for j in bvh.joints]
    if len(set(names))!=len(names):raise ValueError('Ambiguous source node names')
    scene={0}
    if names[0]=='reference' and len(names)>1 and names[1]=='Hips':scene.add(1)
    nodes=[];geometry=[]
    for i,joint in enumerate(bvh.joints):
        if (i==0 and joint.parent!=-1) or (i>0 and not 0<=joint.parent<i):raise ValueError('Invalid hierarchy')
        if not np.isfinite(joint.offset).all():raise ValueError('Nonfinite source definition')
        channels=[c.lower() for c in joint.channels]
        if len(set(channels))!=len(channels):raise ValueError('Duplicate channels')
        if any(c not in [a+suffix for a in 'xyz' for suffix in ('position','rotation')] for c in channels):
            raise ValueError('Unknown source channel')
        local=np.broadcast_to(joint.offset,(bvh.frame_count,3)).copy()*.01
        animated=[]
        for k,c in enumerate(channels):
            if c.endswith('position'):
                axis='xyz'.index(c[0]);local[:,axis]=bvh.frames[:,joint.channel_start+k]*.01;animated.append(c[0])
        drift=np.linalg.norm(local-local[0],axis=-1)
        mismatch=np.linalg.norm(local-np.asarray(joint.offset)*.01,axis=-1)
        if i not in scene:
            nodes.append({'name':joint.name,'parent':names[joint.parent],'animated_translation_axes':animated,
                'header_offset_m':(joint.offset*.01).tolist(),'first_effective_translation_m':local[0].tolist(),
                'maximum_local_translation_drift_m':float(drift.max()),
                'maximum_header_translation_difference_m':float(mismatch.max()),
                'fixed_effective_geometry_within_arithmetic_check':bool(np.all(drift<=arithmetic_bound_m)),
                'header_matches_effective_geometry_within_arithmetic_check':bool(np.all(mismatch<=arithmetic_bound_m))})
        geometry.append([0.,0.,0.] if i in scene else local[0].tolist())
    return {'frames':bvh.frame_count,'fps':bvh.fps,'nodes':len(names),'source_encoding_valid':True,
        'moving_scene_nodes':[names[i] for i in sorted(scene)],
        'fixed_effective_geometry_within_arithmetic_check':all(n['fixed_effective_geometry_within_arithmetic_check'] for n in nodes),
        'header_matches_effective_geometry_within_arithmetic_check':all(n['header_matches_effective_geometry_within_arithmetic_check'] for n in nodes),
        'maximum_non_scene_translation_drift_m':max(n['maximum_local_translation_drift_m'] for n in nodes),
        'maximum_non_scene_header_translation_difference_m':max(n['maximum_header_translation_difference_m'] for n in nodes),
        'effective_geometry_identity':identity({'names':names,'parents':[j.parent for j in bvh.joints],
            'first_effective_translations_m_rounded_for_index_only':np.round(geometry,9).tolist()}),
        'index_quantization_m':1e-9,'index_quantization_used_for_acceptance':False,
        'part_checks':nodes,'actor_A_qualified':False,'agent_generated_model_used':False,
        'interpretation':'Animated position channels are effective local translations in the registered CoLLaboratE reader. Header OFFSET is the rest declaration; animated channels can override it. No generic-BVH or anatomical truth claim.'}
