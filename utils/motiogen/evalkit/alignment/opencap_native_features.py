"""Available public features on a real 14-body tree, without virtual head/hands.

The terminal arm anchor is the fixed midpoint of two calibrated FOREARM surface
sites. It is a kinematic endpoint, never an extra measured marker or a hand node.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .native_optical_tracking import unit, basis, DENIALS
from .core import certification as cert
from .core import osim_compiler as compiler
from .core import fixed_tree_solver as solver
from .core import feature_geometry as math

MISSING={'head_thorax':'unobservable: no head surface cluster',
         'wrist_l':'unobservable: no independent left hand surface cluster',
         'wrist_r':'unobservable: no independent right hand surface cluster'}
UNOBSERVABLE=['independent subtalar','independent first MTP',
              'head relative thorax: no head cluster','wrist/hand rotation: no hand cluster']


def build_mapping(sk,model,sites):
    ids={n:i for i,n in enumerate(sk.names)};off=lambda n:sk.offsets_m[ids[n]]
    assert len(sk.names)==14 and not any('Hand' in n or n=='Head' for n in sk.names)
    features={};axial=np.eye(3)
    for side,s,prefix in [('l','L','L'),('r','R','r')]:
        endpoint=(np.array(sites[s+'_wrist_radius'])+sites[s+'_wrist_ulna'])/2
        if np.linalg.norm(endpoint)<1e-10:raise ValueError('Degenerate forearm endpoint')
        anchor={'body':s+'Forearm','local_m':endpoint.tolist(),
            'source_sites':[s+'_wrist_radius',s+'_wrist_ulna'],'weights':[.5,.5],
            'meaning':'calibrated forearm surface midpoint; not hand origin or measured anatomical wrist centre'}
        features['shoulder_'+side]={'kind':'ball_endpoint','feature':'shoulder',
            'centres':[s+'UpperArm',s+'Forearm'],'endpoint':anchor,'proximal':'Thorax',
            'basis':axial.tolist(),'side':side,'approved_range':'shoulder',
            'zero':'same approved DOWN and minimal-swing public chart; left mirrored, no motion-chosen zero'}
        features['elbow_'+side]={'kind':'signed_hinge_endpoint','centres':[s+'UpperArm',s+'Forearm'],
            'endpoint':anchor,'proximal':s+'UpperArm','basis':basis(-off(s+'Forearm'),axial[:,0]).tolist(),
            'sign':1,'approved_range':None,'zero':'collinear upper-arm and forearm endpoint axes','positive':'anterior flexion'}
        features['hip_'+side]={'kind':'ball','feature':'hip','centres':[s+'Thigh',s+'Shank',s+'Foot'],
            'proximal':'Pelvis','basis':axial.tolist(),'side':side,'approved_range':'hip'}
        features['knee_'+side]={'kind':'signed_hinge','centres':[s+'Thigh',s+'Shank',s+'Foot'],
            'proximal':s+'Thigh','basis':basis(-off(s+'Shank'),axial[:,0]).tolist(),'sign':-1,
            'approved_range':'knee','zero':'collinear proximal and distal long axes','positive':'posterior flexion'}
        forward=unit(np.array(sites[prefix+'_toe'])-sites[prefix+'_calc'])
        features['ankle_'+side]={'kind':'foot_pitch','proximal':s+'Shank','distal':s+'Foot',
            'basis':basis(-off(s+'Foot'),axial[:,0]).tolist(),'direction':forward.tolist(),
            'approved_range':'ankle','zero':'foot forward perpendicular to shank long axis',
            'scope':'compound single-foot pitch; not isolated talocrural or subtalar truth'}
    return {'schema':'opencap-native-endpoint-public-features-v1','family':'opencap_native_14',
        'model':model,'features':features,'unobservable':UNOBSERVABLE,'missing_channels':MISSING,
        'no_virtual_bodies':True,'no_extra_observations':True,'endpoint_weight_in_marker_scoring':0,
        'single_point_shoulder_girdle':'surface tracking convention, not complete scapula/clavicle frame',
        'near_extension_twist':'undefined under the unchanged approved 20 degree distal-axis observability convention',**DENIALS}


def standard_mapping(mapping):
    return dict(mapping,features={k:v for k,v in mapping['features'].items() if not v['kind'].endswith('_endpoint')})


def evaluate(sk,transforms,mapping):
    T=np.asarray(transforms);P=T[...,:3,3];R=T[...,:3,:3];ids={n:i for i,n in enumerate(sk.names)}
    out=cert.evaluate(sk,T,standard_mapping(mapping))
    for name,s in mapping['features'].items():
        if not s['kind'].endswith('_endpoint'):continue
        a,b=(P[:,ids[n]] for n in s['centres']);anchor=s['endpoint'];j=ids[anchor['body']]
        c=P[:,j]+np.einsum('tij,j->ti',R[:,j],anchor['local_m'])
        F=R[:,ids[s['proximal']]]@np.asarray(s['basis'])
        u=np.einsum('tji,tj->ti',F,b-a);v=np.einsum('tji,tj->ti',F,c-b)
        if s['kind']=='ball_endpoint':
            out[name]=np.stack(math.ball_features(math.mirror(u,s['side']),math.mirror(v,s['side']),s['feature']),-1)
        else:
            cross=u[:,0]*v[:,1]-u[:,1]*v[:,0];dot=(u[:,:2]*v[:,:2]).sum(1)
            good=(np.linalg.norm(u[:,:2],axis=1)>1e-10)&(np.linalg.norm(v[:,:2],axis=1)>1e-10)
            out[name]=np.where(good,s['sign']*np.degrees(np.arctan2(cross,dot)),np.nan)[:,None]
    assert not set(out)&set(mapping['missing_channels'])
    return out


def align(a,b):
    return Rotation.align_vectors([unit(b)],[unit(a)])[0].as_matrix()


def prescribed_states(sk,mapping):
    local,cases=cert.prescribed_states(sk,standard_mapping(mapping));extra=[];ids={n:i for i,n in enumerate(sk.names)}
    for name,s in mapping['features'].items():
        is_endpoint=s['kind'].endswith('_endpoint')
        if not is_endpoint and s['kind']!='ball':continue
        if s['kind'] in ['ball','ball_endpoint']:
            targets=([(25.,-35.,-15.),(70.,40.,25.),(135.,-70.,-30.)] if is_endpoint else [])
            targets += [(70.001,40.,25.),(70.,40.001,25.),(70.,40.,25.001)]
        else:targets=[-15.,0.,.001,30.,75.,145.]
        for target in targets:
            world=np.broadcast_to(np.eye(3),(len(sk.names),3,3)).copy();B=np.asarray(s['basis'])
            a,b=(ids[n] for n in s['centres'][:2])
            distal=np.asarray(s['endpoint']['local_m']) if is_endpoint else sk.offsets_m[ids[s['centres'][2]]]
            if s['kind'] in ['ball','ball_endpoint']:
                theta,phi,psi=np.radians(target)
                d=np.array([np.sin(theta)*np.cos(phi),-np.cos(theta),np.sin(theta)*np.sin(phi)])
                reference=math.swing_matrix(d)@math.TWIST_REFERENCE[s['feature']]
                f=np.cos(np.pi/3)*d+np.sin(np.pi/3)*(np.cos(psi)*reference+np.sin(psi)*np.cross(d,reference))
                world[a]=align(sk.offsets_m[b],B@math.mirror(d,s['side']))
                world[b]=align(distal,B@math.mirror(f,s['side']));expected=list(target)
            else:
                d=Rotation.from_euler('z',s['sign']*target,degrees=True).apply([0,-1,0])
                world[b]=align(distal,B@d);expected=[target]
            extra.append(world);cases.append({'feature':name,'expected_deg':expected,
                'endpoint_is_existing_forearm_surface':is_endpoint})
    return np.concatenate([local,math.local_rotations(sk,np.array(extra))]),cases


def validate(sk,mapping,receipt=None):
    local,cases=prescribed_states(sk,mapping);root=np.tile([.25,1.2,-.35],(len(cases),1))
    world,origins=math.forward(sk,local,root)
    T=np.broadcast_to(np.eye(4),(len(cases),len(sk.names),4,4)).copy();T[...,:3,:3]=world;T[...,:3,3]=origins
    position=0.;rotation=0.
    if receipt is not None:
        T=compiler.NativeOSIM(receipt).evaluate(solver.euler(sk,local),root)
        position=float(np.max(abs(T[...,:3,3]-origins)));rotation=float(np.max(abs(T[...,:3,:3]-world)))
    values=evaluate(sk,T,mapping);rows=[]
    for i,c in enumerate(cases):
        delta=(values[c['feature']][i]-c['expected_deg']+180)%360-180
        rows.append(dict(c,actual_deg=values[c['feature']][i].tolist(),error_max_deg=float(np.max(abs(delta)))))
    G=Rotation.from_rotvec([.3,-.4,.2]).as_matrix();moved=T.copy()
    moved[...,:3,:3]=G@T[...,:3,:3];moved[...,:3,3]=np.einsum('ij,tkj->tki',G,T[...,:3,3])+[4.,-2.,3.]
    v2=evaluate(sk,moved,mapping)
    invariant=max(float(np.max(abs((v2[c['feature']][i]-values[c['feature']][i]+180)%360-180))) for i,c in enumerate(cases))
    error=max(r['error_max_deg'] for r in rows)
    good=np.isfinite([error,invariant,position,rotation]).all() and error<=1e-8 and invariant<=1e-8 and position<=1e-10 and rotation<=1e-10
    return {'status':'passed' if good else 'failed','cases':rows,'case_count':len(rows),
        'formula_max_error_deg':error,'world_invariance_max_deg':invariant,
        'native_FK_position_max_m':position,'native_FK_matrix_max':rotation,
        'precision':{'feature_deg':1e-8,'native_m':1e-10,'native_matrix':1e-10},
        'reference':'prescribed angles including per-component 0.001 degree ball perturbations and independent native OSIM FK',
        'missing_channels':mapping['missing_channels'],'virtual_head_or_hand_bodies':0,
        'out_of_ROM_states_are_intentional':True,'K_fit_used':False}


def validate_binding(binding):
    contract=cert.read(binding['acceptance_contract'])
    for key in contract['required_binding_assets']:cert.verify_asset(binding[key])
    receipt=cert.read(binding['actor_receipt']);mapping=cert.read(binding['public_features'])
    if receipt['model']!=binding['model'] or mapping['model']!=binding['model']:raise ValueError('Model identity differs')
    sk=compiler.FixedSkeleton.from_dict(receipt['geometry']);probes=validate(sk,mapping,receipt)
    policy=cert.read(binding['feature_policy']);rom=cert.read(binding['ROM_contract'])
    if binding['ROM_sets']!={'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']}:raise ValueError('ROM asset differs')
    covered=(set(k for k,v in mapping['features'].items() if v['approved_range'])==set(policy['approved_range_bindings'])
        and sorted(k for k,v in mapping['features'].items() if v['approved_range'] is None)==sorted(policy['reported_no_approved_range'])
        and mapping['unobservable']==policy['unobservable'] and mapping['missing_channels']==policy['missing_channels']
        and len(sk.names)==14 and not any(n=='Head' or 'Hand' in n for n in sk.names))
    calibration=cert.read(binding['source_mapping'])
    for side in ['L','R']:
        for kind in ['shoulder','elbow']:
            anchor=mapping['features'][kind+'_'+side.lower()]['endpoint']
            covered &= anchor['body']==side+'Forearm' and anchor['source_sites']==[side+'_wrist_radius',side+'_wrist_ulna']
            sites=calibration['local_sites_m']
            covered &= np.array_equal(anchor['local_m'],(np.array(sites[side+'_wrist_radius'])+sites[side+'_wrist_ulna'])/2)
    return probes,bool(covered)


def rom_report(values,mapping,contract):
    return dict(cert.rom_report(values,mapping,contract),missing_channels=mapping['missing_channels'],
                missing_channel_policy='Explicitly unobservable; no numerical head/hand/wrist surrogate')
