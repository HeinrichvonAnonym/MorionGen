"""BVH source coordinates and independent raw-reference FK for A calibration."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation


def reexpress_coordinates(source, names, parents, orders):
    """Express declared Euler channels in the frozen model's coordinate chart.

    BVH CHANNELS specifies a chart, not a different actor or local frame.
    This deterministic conversion changes no rotation, geometry, zero or axis.
    It is not a fitted per-recording calibration. Original references stay raw.
    """
    if source['names'] != list(names) or source['parents'] != list(parents):
        raise ValueError('Frozen native node/parent structure changed: '+source['family'])
    if len(orders) != len(names) or any(sorted(order)!=['X','Y','Z'] for order in orders):
        raise ValueError('Invalid frozen coordinate chart')
    angles=source['angles_rad'].copy()
    changed=[]
    for i,(original,target) in enumerate(zip(source['orders'],orders)):
        if original != target:
            angles[:,i]=Rotation.from_euler(original,angles[:,i]).as_euler(target)
            changed.append(source['names'][i])
    return dict(source,angles_rad=angles,orders=list(orders),original_channel_orders=source['orders'],
                coordinate_reexpressed_parts=changed)


def read(payload, family, *, scene_roots=('reference',)):
    from motion_retarget.bvh import parse_bvh
    from motiogen.degradation.reference import read_bvh_native
    parsed = parse_bvh(payload)
    native = read_bvh_native(payload)
    skip = 1 if parsed.joints[0].name in scene_roots else 0
    joints = parsed.joints[skip:]
    if skip and joints[0].name != 'Hips':
        raise ValueError('Only the declared external scene-reference root can be folded')
    names = [j.name for j in joints]
    parents = [-1] + [j.parent - skip for j in joints[1:]]
    local = np.empty((parsed.frame_count, len(joints), 3))
    angles = np.empty_like(local); orders = []
    for i, joint in enumerate(joints):
        local[:, i] = np.asarray(joint.offset) * .01
        columns, order = [], []
        for k, name in enumerate(joint.channels):
            values = parsed.frames[:, joint.channel_start + k]
            if name.lower().endswith('position'):
                local[:, i, 'XYZ'.index(name[0].upper())] = values * .01
            elif name.lower().endswith('rotation'):
                columns.append(joint.channel_start + k); order.append(name[0].upper())
        order = ''.join(order)
        if sorted(order) != ['X', 'Y', 'Z']:
            raise ValueError('Unsupported native BVH rotation layout')
        angles[:, i] = np.deg2rad(parsed.frames[:, columns]); orders.append(order)
    if skip:
        # The external scene transform belongs to scene placement. Compose it
        # into the physical root, preserving every anatomical source node.
        local[:, 0] = native.positions[:, skip]
        angles[:, 0] = Rotation.from_matrix(native.rotations[:, skip]).as_euler(orders[0])
    reference = np.tile(np.eye(4), (parsed.frame_count, len(joints), 1, 1))
    reference[:, :, :3, :3] = native.rotations[:, skip:]
    reference[:, :, :3, 3] = native.positions[:, skip:]
    return {'family': family, 'names': names, 'parents': parents, 'orders': orders,
            'header_offsets_m': np.array([j.offset for j in joints],float)*.01,
            'local_positions_m': local, 'angles_rad': angles, 'root_translation_m': local[:, 0].copy(),
            'reference': reference, 'times': native.times, 'payload_sha256': hashlib.sha256(payload).hexdigest(),
            'scene_reference_folded': bool(skip), 'k_fit_used': False}
