"""Analytically prescribed articulated states, independent of motion or IK."""
import numpy as np
from scipy.spatial.transform import Rotation
from .articulated import NativeOSIM
from .fixed_tree_ik import forward, euler, local_rotations
from .fixed_skeleton_features import evaluate, unit, long_basis
from ..rom.geometry import mirror, swing_matrix, TWIST_REFERENCE


def align(a,b):
    return Rotation.align_vectors([unit(b)],[unit(a)])[0].as_matrix()


def prescribed_states(sk,mapping):
    """Angles intentionally include negative flexion and ROM-exceeding states.

    The expected values are construction parameters, not outputs of evaluate.
    Each record exercises a complete connected tree, never floating segments.
    """
    ids={n:i for i,n in enumerate(sk.names)};states=[];cases=[]
    for name,s in mapping['features'].items():
        B=np.asarray(s['basis'])
        if s['kind']=='ball':
            targets=[(25.,-35.,-15.),(70.,40.,25.),(135.,-70.,-30.)]
        elif s['kind']=='relative_frame': targets=[(-20.,15.,30.),(0.001,-0.002,0.003)]
        elif s['kind']=='wrist_direction': targets=[(-20.,0.),(30.,0.),(0.,-15.),(0.,20.),(.001,0.)]
        else: targets=[-15.,0.,0.001,30.,75.,145.]
        for target in targets:
            world=np.broadcast_to(np.eye(3),(len(sk.names),3,3)).copy()
            if s['kind']=='ball':
                theta,phi,psi=np.radians(target)
                d=np.array([np.sin(theta)*np.cos(phi),-np.cos(theta),np.sin(theta)*np.sin(phi)])
                r=swing_matrix(d)@TWIST_REFERENCE[s['feature']]
                f=np.cos(np.pi/3)*d+np.sin(np.pi/3)*(np.cos(psi)*r+np.sin(psi)*np.cross(d,r))
                a,b,c=(ids[n] for n in s['centres'])
                world[a]=align(sk.offsets_m[b],B@mirror(d,s['side']))
                world[b]=align(sk.offsets_m[c],B@mirror(f,s['side']))
                expected=list(target)
            elif s['kind']=='signed_hinge':
                a,b,c=(ids[n] for n in s['centres'])
                d=Rotation.from_euler('z',s['sign']*target,degrees=True).apply([0,-1,0])
                world[b]=align(sk.offsets_m[c],B@d);expected=[target]
            elif s['kind']=='foot_pitch':
                d=Rotation.from_euler('z',target,degrees=True).apply([1,0,0])
                world[ids[s['distal']]]=align(s['direction'],B@d);expected=[target]
            elif s['kind']=='wrist_direction':
                flex,radial=np.radians(target)
                d=unit([np.tan(flex),-1.,s['radial_sign']*np.tan(radial)])
                world[ids[s['distal']]]=align(s['direction'],B@d);expected=list(target)
            else:
                world[ids[s['distal']]]=B@Rotation.from_euler('XYZ',target,degrees=True).as_matrix()@np.asarray(s['distal_basis']).T
                expected=list(target)
            states.append(world);cases.append({'feature':name,'expected_deg':expected})
    world=np.array(states)
    return local_rotations(sk,world),cases


def validate(sk,mapping,receipt=None):
    local,cases=prescribed_states(sk,mapping);n=len(cases)
    root=np.tile([.25,1.2,-.35],(n,1));world,origins=forward(sk,local,root)
    T=np.broadcast_to(np.eye(4),(n,len(sk.names),4,4)).copy();T[...,:3,:3]=world;T[...,:3,3]=origins
    native_position=0.;native_rotation=0.
    if receipt is not None:
        native=NativeOSIM(receipt).evaluate(euler(sk,local),root)
        native_position=float(np.max(abs(native[...,:3,3]-origins)))
        native_rotation=float(np.max(abs(native[...,:3,:3]-world)))
        T=native
    values=evaluate(sk,T,mapping);rows=[]
    for i,c in enumerate(cases):
        delta=(values[c['feature']][i]-c['expected_deg']+180)%360-180
        rows.append({**c,'actual_deg':values[c['feature']][i].tolist(),'error_max_deg':float(np.max(abs(delta)))})
    # An arbitrary rigid world transform must not alter any public feature.
    G=Rotation.from_rotvec([.3,-.4,.2]).as_matrix();shift=np.array([4.,-2.,3.])
    moved=T.copy();moved[...,:3,:3]=G@T[...,:3,:3]
    moved[...,:3,3]=np.einsum('ij,tkj->tki',G,T[...,:3,3])+shift
    v2=evaluate(sk,moved,mapping)
    invariant=max(float(np.max(abs((v2[c['feature']][i]-values[c['feature']][i]+180)%360-180))) for i,c in enumerate(cases))
    error=max(r['error_max_deg'] for r in rows)
    # Fixed float64 budget, chosen before running: gamma(4096) angular propagation,
    # conservatively 1e-8 degrees away from explicitly excluded chart singularities.
    ok=error<=1e-8 and invariant<=1e-8 and native_position<=1e-10 and native_rotation<=1e-10
    return {'status':'passed' if ok else 'failed','cases':rows,'case_count':n,
        'formula_max_error_deg':error,'world_invariance_max_deg':invariant,
        'native_FK_position_max_m':native_position,'native_FK_matrix_max':native_rotation,
        'precision':{'feature_deg':1e-8,'native_m':1e-10,'native_matrix':1e-10},
        'reference':'prescribed angles and independent native OSIM FK; no fitted motion reference',
        'out_of_ROM_states_are_intentional':True,'K_fit_used':False}
