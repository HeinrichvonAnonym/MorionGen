"""Frozen public feature charts for PiG and retained BVH tracking trees.

These are kinematic conventions, not an assertion of internal bone axes. The
same evaluator handles both sources. No trajectory is used to choose a zero,
axis, limit, or model parameter. Native transforms remain untouched.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from .artifacts import verify_asset
from ..rom.geometry import ball_features, mirror
from ..rom.sets import BallSet

DENIALS = {'inertia_verified': False, 'force_eligible': False,
           'anatomical_bone_truth': False, 'k2_0_allowed': False}


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError('Unidentifiable frozen feature axis')
    return v/n


def long_basis(up, anterior):
    y = unit(up); x = unit(np.asarray(anterior)-np.dot(anterior,y)*y)
    return np.column_stack((x,y,np.cross(x,y)))


def build_mapping(sk, model, family, sites=None):
    """Local anatomical axes in columns; zero is geometric, never Euler q=0."""
    verify_asset(model)
    ids = {n:i for i,n in enumerate(sk.names)}
    off = lambda name: sk.offsets_m[ids[name]]
    if family == 'pig17':
        pelvis,thorax,head = 'Pelvis','Thorax','Head'
        axial = np.eye(3)
        source_basis = 'PiG tracking axes: anterior +x, superior +y, right +z'
    elif family == 'bvh65':
        pelvis,thorax,head = 'Hips','Spine3','Head'
        right = unit(off('RightUpLeg')-off('LeftUpLeg'))
        up = unit(off('Spine'))
        anterior = unit(np.cross(up,right))
        axial = long_basis(up,anterior)
        if np.dot(axial[:,0],off('LeftFootToe')+off('RightFootToe')) <= 0:
            raise ValueError('BVH forward/foot semantics contradict the frozen basis')
        source_basis = 'Declared BVH rest hip sidedness + spine + toe direction; world remains Y-up'
    else:
        raise ValueError('Unregistered tracking family')
    specs = {}
    for s,side in [('L','l'),('R','r')]:
        prefix = 'Left' if s == 'L' else 'Right'
        arm,fore,hand,thigh,shank,foot = ([s+n for n in ('UpperArm','Forearm','Hand','Thigh','Shank','Foot')]
            if family == 'pig17' else [prefix+n for n in ('Arm','ForeArm','Hand','UpLeg','Leg','Foot')])
        for kind,chain,prox in [('shoulder',[arm,fore,hand],thorax),('hip',[thigh,shank,foot],pelvis)]:
            specs[kind+'_'+side] = dict(kind='ball',feature=kind,centres=chain,proximal=prox,
                basis=axial.tolist(),side=side,approved_range=kind)
        for kind,chain,sign in [('knee',[thigh,shank,foot],-1),('elbow',[arm,fore,hand],1)]:
            basis = long_basis(-off(chain[1]),axial[:,0])
            specs[kind+'_'+side] = dict(kind='signed_hinge',centres=chain,proximal=chain[0],
                basis=basis.tolist(),sign=sign,zero='collinear proximal and distal long axes',
                positive='posterior flexion' if sign<0 else 'anterior flexion',
                approved_range='knee' if kind=='knee' else None)
        shank_basis = long_basis(-off(foot),axial[:,0])
        if family == 'pig17':
            if sites is None: raise ValueError('Frozen PiG marker attachments are required')
            forward = unit(np.asarray(sites[s+'TOE'])-sites[s+'HEE'])
            hand_down = unit(sites[s+'FIN'])
        else:
            forward = unit(off(prefix+'FootToe'))
            hand_down = unit(off(prefix+'HandMiddle1')+off(prefix+'HandMiddle2'))
        specs['ankle_'+side] = dict(kind='foot_pitch',proximal=shank,distal=foot,
            basis=shank_basis.tolist(),direction=forward.tolist(),approved_range='ankle',
            zero='foot anterior direction perpendicular to shank long axis',
            scope='compound single-foot dorsiflexion; not isolated talocrural/subtalar motion')
        specs['wrist_'+side] = dict(kind='wrist_direction',proximal=fore,distal=hand,
            basis=long_basis(-off(hand),axial[:,0]).tolist(),direction=hand_down.tolist(),
            radial_sign=-1 if side=='l' else 1,approved_range=None,
            zero='hand long direction collinear with forearm; sparse hand twist remains a convention')
    specs['head_thorax'] = dict(kind='relative_frame',proximal=thorax,distal=head,
        basis=axial.tolist(),distal_basis=axial.tolist(),approved_range=None,
        zero='coincident declared anatomical tracking axes',chart='intrinsic XYZ degrees',
        scope='whole head relative to thorax; no separate cervical levels')
    return {'schema':'fixed-skeleton-public-features-v1','model':model,'family':family,
        'source_basis':source_basis,'features':specs,
        'axis_source':'frozen source geometry and marker semantics, not observed extrema',
        'frame_origin_rule':'FixedSkeleton parent-offset compiler has zero child joint offset; named origins are its kinematic anchors, not measured bone centres',
        'unobservable':['independent subtalar','independent first MTP'],
        'reported_without_approved_range':['elbow','wrist','head_thorax'],
        'qualification_scope':'kinematic representation and declared available ROM feature binding',
        **DENIALS}


def evaluate(sk, transforms, mapping):
    ids = {n:i for i,n in enumerate(sk.names)}
    T = np.asarray(transforms); P=T[...,:3,3]; R=T[...,:3,:3]; out={}
    for name,s in mapping['features'].items():
        B=np.asarray(s['basis']); F=R[:,ids[s['proximal']]]@B
        def local(v): return np.einsum('tji,tj->ti',F,v)
        if s['kind'] in ('ball','signed_hinge'):
            a,b,c=(P[:,ids[n]] for n in s['centres'])
            u,v=local(b-a),local(c-b)
            if s['kind']=='ball':
                out[name]=np.stack(ball_features(mirror(u,s['side']),mirror(v,s['side']),s['feature']),-1)
            else:
                cross=u[:,0]*v[:,1]-u[:,1]*v[:,0];dot=np.sum(u[:,:2]*v[:,:2],axis=1)
                good=(np.linalg.norm(u[:,:2],axis=1)>1e-10)&(np.linalg.norm(v[:,:2],axis=1)>1e-10)
                out[name]=np.where(good,s['sign']*np.degrees(np.arctan2(cross,dot)),np.nan)[:,None]
        elif s['kind']=='relative_frame':
            rel=np.swapaxes(F,-1,-2)@R[:,ids[s['distal']]]@np.asarray(s['distal_basis'])
            # The matrix is authoritative; the named chart is a report only.
            out[name]=Rotation.from_matrix(rel).as_euler('XYZ',degrees=True)
            out[name+'_matrix']=rel.reshape(-1,9)
        else:
            d=local(np.einsum('tij,j->ti',R[:,ids[s['distal']]],s['direction']))
            if s['kind']=='foot_pitch':
                good=np.linalg.norm(d[:,:2],axis=1)>1e-10
                out[name]=np.where(good,np.degrees(np.arctan2(d[:,1],d[:,0])),np.nan)[:,None]
            else:
                out[name]=np.column_stack((np.degrees(np.arctan2(d[:,0],-d[:,1])),
                    s['radial_sign']*np.degrees(np.arctan2(d[:,2],-d[:,1]))))
    return out


def rom_report(values, mapping, contract):
    rom=contract['rom'];ref={'path':rom['npz'],'sha256':rom['npz_sha256']};verify_asset(ref)
    rows={}
    with np.load(ref['path']) as z:
        for name,s in mapping['features'].items():
            v=values[name];kind=s['approved_range']
            if kind is None:
                rows[name]={'status':'reported_no_approved_range','frames':len(v)};continue
            if kind in ('shoulder','hip'):
                ball=BallSet.from_arrays({k:z[kind+'/set/'+k] for k in ('reachable','twist_start','twist_width','counts')})
                swing,twist=ball.excess(*v.T)
                outside=(swing>0)|(twist>rom['twist_tolerance_deg']);unknown=~np.isfinite(v[:,2])
                bound={'set':kind,'twist_tolerance_deg':rom['twist_tolerance_deg']}
            else:
                lo,hi=rom['features'][name]['anatomical_interval_deg']
                outside=(v[:,0]<lo)|(v[:,0]>hi);unknown=~np.isfinite(v[:,0]);bound={'interval_deg':[lo,hi]}
            rows[name]={'status':'bound_to_approved_range','frames':len(v),'outside_frames':int(outside.sum()),
                'outside_frame_indices':np.flatnonzero(outside).tolist(),'undefined_component_frames':int(unknown.sum()),**bound}
    return {'features':rows,'approved_sets':ref,'limits_changed':False,'frame_exclusions':0,
        'mapping_formula_validity_is_motion_ROM_validity':False,
        'source_limit_violation_proved':False,
        'interpretation':'Declared tracking features only. Optical states are inferred by IK; BVH states are native. Neither establishes bone truth. Undefined twist is not full ROM acceptance.',
        'unobservable':mapping['unobservable'],**DENIALS}
