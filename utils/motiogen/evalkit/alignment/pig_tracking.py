"""Andy PiG semantic initialization, not a supplied or clinical PiG model.

Joint-centre regression/chord conventions follow the Vicon reference guide.
All surface tracking frames and source-to-anchor displacements are explicit.
Analytic per-frame centres only initialize joint calibration and global IK;
they never replace the frozen tree in reconstruction or verification.
"""
import numpy as np
from .articulated import FixedSkeleton
from .fixed_tree_ik import local_rotations


def unit(v):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, size, out=np.full_like(v, np.nan, dtype=float), where=size > 1e-10)


def frame(up, right):
    y = unit(up)
    z = unit(right-np.sum(right*y, axis=-1, keepdims=True)*y)
    return np.stack([np.cross(y, z), y, z], -1)


def frame_yx(up, front):
    y = unit(up)
    x = unit(front-np.sum(front*y, axis=-1, keepdims=True)*y)
    return np.stack([x, y, np.cross(x, y)], -1)


def chord(plane_point, proximal, marker, distance):
    """Signed planar chord construction; invalid/degenerate geometry stays NaN.

    The centre is distance d from the surface marker, and its displacement is
    perpendicular to the line from centre to proximal. Side comes from the
    registered plane ordering, never from a residual-based branch selection.
    """
    v = proximal-marker
    length = np.linalg.norm(v, axis=-1)
    axis = unit(np.cross(plane_point-marker, v))
    e = unit(v)
    ratio = np.divide(distance, length, out=np.full_like(length, np.nan), where=length > abs(distance))
    return marker + distance*ratio[..., None]*e + distance*np.sqrt(1-ratio**2)[..., None]*np.cross(axis, e)


def hip_offsets(leg_length, inter_asis, radius):
    C = .115*leg_length-.0153
    trochanter = .1288*leg_length-.04856
    x = C*np.cos(.5)*np.sin(.314)-(trochanter+radius)*np.cos(.314)
    y = -C*np.cos(.5)*np.cos(.314)-(trochanter+radius)*np.sin(.314)
    lateral = inter_asis/2-C*np.sin(.5)
    return {'L': np.array([x, y, -lateral]), 'R': np.array([x, y, lateral])}


def functional_frame_anchor(records, prior):
    """Equal-action fixed connection between two observed surface frames.

    This initializes the joint tree, not independent per-segment IK. Only raw
    calibration frames enter. Nullspace components retain the declared prior;
    a rank report prevents calling poorly excited geometry measured anatomy.
    """
    design, target, per_action = [], [], []
    for parent_R,parent_origin,child_R,child_origin in records:
        A=np.concatenate([parent_R,-child_R],axis=-1)
        b=child_origin-parent_origin
        good=np.isfinite(A).all((1,2))&np.isfinite(b).all(1)
        if not good.any():raise ValueError('No original paired surface frames in a calibration action')
        A,b=A[good],b[good];weight=np.sqrt(len(A)*len(records))
        design.append((A/weight).reshape(-1,6));target.append((b/weight).reshape(-1))
        per_action.append((A,b))
    A,b=np.concatenate(design),np.concatenate(target)
    delta,_,rank,singular=np.linalg.lstsq(A,b-A@prior,rcond=None)
    value=prior+delta
    return value,{'rank':int(rank),'singular_values':singular.tolist(),
        'parent_source_local_anchor_m':value[:3].tolist(),'child_source_local_anchor_m':value[3:].tolist(),
        'original_frame_counts':[len(a) for a,_ in per_action],
        'per_action_closure_p95_m':[float(np.quantile(np.linalg.norm(a@value-y,axis=-1),.95)) for a,y in per_action],
        'weighting':'Equal original calibration actions, then equal valid frames',
        'nullspace':'Prior retained in unidentifiable components; rank six is numerical identifiability only',
        'anatomical_accuracy_claim':False,'validation_actions_used':False}


def initialize_axial_anchors(analytic, config):
    """Separate source frame origins from the thorax/head joint anchors."""
    transformed=[(R,O.copy(),S) for R,O,S in analytic]
    evidence={}
    for parent_name,child_name in config['functional_anchor_initialization']:
        parent,child=(config['names'].index(n) for n in (parent_name,child_name))
        prior=[]
        for R,O,S in analytic:
            a=np.einsum('tji,tj->ti',R[:,parent],O[:,child]-S[:,parent])
            b=np.einsum('tji,tj->ti',R[:,child],O[:,child]-S[:,child])
            prior.append(np.r_[np.nanmean(a,axis=0),np.nanmean(b,axis=0)])
        value,receipt=functional_frame_anchor([(R[:,parent],S[:,parent],R[:,child],S[:,child]) for R,_,S in analytic],np.mean(prior,axis=0))
        receipt['parent']=parent_name;receipt['initial_anatomical_convention_m']=np.mean(prior,axis=0).tolist()
        evidence[child_name]=receipt
        for R,O,S in transformed:
            # Use the child's frozen local anchor to define its body frame.
            # Parent/child closure error remains visible to whole-tree IK.
            O[:,child]=S[:,child]+np.einsum('tij,j->ti',R[:,child],value[3:])
    return transformed,evidence


def tracking_frames(points, names, anthropometry, inter_asis, config):
    """Return raw analytic frames/anchors; NaNs retain their source dependencies."""
    p = {n: points[:, names.index(n)] for n in config['markers']}
    d = lambda key: float(anthropometry[key])*.01
    radius = config['marker_radius_m']
    pelvis = (p['LASI']+p['RASI'])/2
    back = (p['LPSI']+p['RPSI'])/2
    z = unit(p['RASI']-p['LASI'])
    x = unit(pelvis-back-np.sum((pelvis-back)*z, axis=-1, keepdims=True)*z)
    pelvis_R = np.stack([x, np.cross(z, x), z], -1)
    thorax_R = frame_yx((p['C7']+p['CLAV']-p['T10']-p['STRN'])/2,
                         (p['CLAV']+p['STRN']-p['C7']-p['T10'])/2)
    thorax_source = p['CLAV']-radius*thorax_R[:, :, 0]
    hips = {s: pelvis+np.einsum('tij,j->ti', pelvis_R, v)
            for s, v in hip_offsets(d('leg_length'), inter_asis, radius).items()}
    hipmid = (hips['L']+hips['R'])/2
    waist = hipmid + .828*np.linalg.norm(hips['L']-hips['R'], axis=-1)[:, None]*pelvis_R[:, :, 1]
    headright = (p['RFHD']+p['RBHD']-p['LFHD']-p['LBHD'])/2
    headfront = (p['LFHD']+p['RFHD']-p['LBHD']-p['RBHD'])/2
    head_R = frame(np.cross(headright, headfront), headright)
    frames = {'Pelvis': pelvis_R, 'Thorax': thorax_R, 'Head': head_R}
    anchors = {'Pelvis': pelvis, 'Thorax': waist, 'Head': p['C7']}
    sources = {'Pelvis': pelvis, 'Thorax': thorax_source,
               'Head': (p['LFHD']+p['RFHD']+p['LBHD']+p['RBHD'])/4}
    for s, sign in [('L', -1), ('R', 1)]:
        sho, elbow = p[s+'SHO'], p[s+'ELB']
        wristmid = (p[s+'WRA']+p[s+'WRB'])/2
        wand = thorax_source + unit(sign*np.cross(sho-thorax_source, thorax_R[:, :, 0]))
        sjc = chord(wand, thorax_source, sho, d('shoulder_offset')+radius)
        elbow_plane = elbow + unit(np.cross(sjc-elbow, wristmid-elbow))
        ejc = chord(elbow_plane, sjc, elbow, -sign*(d('elbow_width')/2+radius))
        wristnormal = unit(np.cross(ejc-wristmid, p[s+'WRA']-p[s+'WRB']))
        wjc = wristmid+sign*(d('wrist_width')/2+radius)*wristnormal
        handcentre = chord(wristmid, wjc, p[s+'FIN'], d('hand_thickness')/2+radius)
        knee = chord(p[s+'THI'], hips[s], p[s+'KNE'], d('knee_width')/2+radius)
        ankle = chord(p[s+'TIB'], knee, p[s+'ANK'], d('ankle_width')/2+radius)
        frames[s+'Clavicle'] = frame_yx(thorax_source-sjc, thorax_R[:, :, 0])
        frames[s+'UpperArm'] = frame(sjc-ejc, sign*(elbow-ejc))
        frames[s+'Forearm'] = frame(ejc-wjc, sign*(p[s+'WRA']-p[s+'WRB']))
        frames[s+'Hand'] = frame(wjc-handcentre, frames[s+'Forearm'][:, :, 2])
        frames[s+'Thigh'] = frame(hips[s]-knee, sign*(p[s+'KNE']-knee))
        frames[s+'Shank'] = frame(knee-ankle, sign*(p[s+'ANK']-ankle))
        footx = unit(p[s+'TOE']-p[s+'HEE'])
        footz = unit(np.cross(footx, frames[s+'Shank'][:, :, 1]))
        frames[s+'Foot'] = np.stack([footx, np.cross(footz, footx), footz], -1)
        for body, origin in [('Clavicle', thorax_source), ('UpperArm', sjc), ('Forearm', ejc),
                             ('Hand', wjc), ('Thigh', hips[s]), ('Shank', knee), ('Foot', ankle)]:
            anchors[s+body] = origin
            sources[s+body] = origin
    order = config['names']
    return (np.stack([frames[n] for n in order], 1), np.stack([anchors[n] for n in order], 1),
            np.stack([sources[n] for n in order], 1))


def initial_states(skeleton, frames, anchors):
    """Nearest finite analytic pose is an initial guess ONLY, never a repaired point."""
    rotation = np.array(frames, copy=True)
    missing = ~np.isfinite(rotation).all((2, 3))
    for j in range(len(skeleton.names)):
        good = np.flatnonzero(~missing[:, j])
        if len(good):
            k = np.searchsorted(good, np.arange(len(rotation)))
            before, after = good[np.maximum(k-1, 0)], good[np.minimum(k, len(good)-1)]
            nearest = np.where(np.arange(len(rotation))-before <= after-np.arange(len(rotation)), before, after)
            rotation[missing[:, j], j] = rotation[nearest[missing[:, j]], j]
        else:
            rotation[:, j] = np.eye(3) if j == 0 else rotation[:, skeleton.parents[j]]
    root = anchors[:, 0].copy()
    good = np.flatnonzero(np.isfinite(root).all(1))
    if not len(good):
        raise ValueError('No original pelvis origin exists for a whole recording')
    missing_root = ~np.isfinite(root).all(1)
    k = np.minimum(np.searchsorted(good, np.arange(len(root))), len(good)-1)
    root[missing_root] = root[good[k[missing_root]]]
    return local_rotations(skeleton, rotation), root, missing


def seed_geometry(records, config):
    """Equal action estimates from original reliable analytic geometry only."""
    names, parents = config['names'], config['parents']
    marker_names = list(config['markers'])
    owners = np.array([names.index(config['markers'][n]['body']) for n in marker_names])
    per_offsets, per_sites = [], []
    coverage = []
    for points, frames, anchors in records:
        offsets = np.zeros((len(names), 3))
        for j, parent in enumerate(parents[1:], 1):
            v = np.einsum('tji,tj->ti', frames[:, parent], anchors[:, j]-anchors[:, parent])
            valid = np.isfinite(v).all(1)
            if not valid.any():
                raise ValueError('Calibration cannot initialize fixed connection '+names[j])
            offsets[j] = v[valid].mean(0)
        sites = np.einsum('tmji,tmj->tmi', frames[:, owners], points-anchors[:, owners])
        count = np.isfinite(sites).all(2).sum(0)
        if np.any(count == 0):
            raise ValueError('Calibration has no reliable attachment seed for '+str(np.array(marker_names)[count == 0]))
        per_offsets.append(offsets)
        per_sites.append(np.nanmean(sites, axis=0))
        coverage.append(dict(zip(marker_names, count.tolist())))
    skeleton = FixedSkeleton(tuple(names), tuple(parents), np.mean(per_offsets, 0), tuple(config['intrinsic_orders']))
    return skeleton, owners, np.mean(per_sites, 0), coverage


def observability(config):
    result = {}
    for body in config['names']:
        markers = [n for n, v in config['markers'].items() if v['body'] == body]
        result[body] = {'markers': markers, 'stored_rotation_channels': 3,
            'direct_observation': 'point position' if len(markers) == 1 else
                'two positions and their line; no independent axial rotation' if len(markers) == 2 else
                'surface frame when noncollinear reliable observations exist; not bone rotation truth',
            'sparse_components': 'connected tree, fixed sites and declared tracking-frame initialization; not recovered independent truth',
            'independent_axial_rotation_claim': False}
    result['LClavicle']['frame_convention'] = result['RClavicle']['frame_convention'] = 'shoulder direction and thorax anterior reference'
    result['LHand']['frame_convention'] = result['RHand']['frame_convention'] = 'hand direction and forearm wrist-marker transverse reference'
    return result
