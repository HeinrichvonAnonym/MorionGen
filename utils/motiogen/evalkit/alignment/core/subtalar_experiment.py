"""Isolated two-actor subtalar experiment; production family stays locked."""
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.signal import welch
from ._io import read,asset,verify_asset,write_new
from .actor_projection_v2 import ProjectorV2,boundary_mask
from .handoff_contract import verify_model,FLAGS
from .partitions import PILOT_ACTORS

VARIANTS=('subtalar_locked','subtalar_unlocked_native_domain')
SUBTALAR=('subtalar_angle_l','subtalar_angle_r')
GROUPS=('deep_knee_upper','straight_knee_lower','other_lower_boundary','upper_only','root_boundary_only','In-Domain')


def experiment_contract(base,unlocked):
    doc=copy.deepcopy(base)
    if not unlocked:return doc
    doc['name']='rajagopal_subtalar_native_domain_experiment_v1'
    doc['provenance']['decision']='2026-11-28 user-authorized isolated two-Dev experiment: only bilateral subtalar unlock; no production-family promotion.'
    for name in SUBTALAR:
        c=doc['coordinates'][name]
        if not c['locked'] or not c['clamped'] or not np.allclose(c['range'],np.deg2rad([-35,35]),rtol=0,atol=1e-14):
            raise ValueError('Unexpected original subtalar domain')
        c['locked']=False;c['flag']={'class':'experimental_native_domain_unlock','note':'Only this registered experiment; native range/clamp unchanged.'}
    body={k:v for k,v in doc.items() if k!='contract_sha256'}
    doc['contract_sha256']=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    return doc


def validate_family(base,contract,variant):
    if variant not in VARIANTS:raise PermissionError('unregistered_experiment_variant')
    if contract!=experiment_contract(base,variant==VARIANTS[1]):
        raise ValueError('Only registered subtalar lock flags may change')


def validate_model_delta(original_ref,model_ref,variant):
    verify_asset(original_ref);verify_asset(model_ref)
    a=ET.parse(original_ref['path']);b=ET.parse(model_ref['path'])
    if variant==VARIANTS[1]:
        for name in SUBTALAR:a.find('.//Coordinate[@name="'+name+'"]/locked').text='false'
    elif variant!=VARIANTS[0]:raise PermissionError('unregistered_experiment_variant')
    if ET.tostring(a.getroot())!=ET.tostring(b.getroot()):
        raise ValueError('Unregistered model edit: geometry, path, mass, coupling, range or other lock changed')


def freeze_variant(output,actor,v1,v2,registration,contract,variant):
    if actor not in PILOT_ACTORS:raise PermissionError('two_development_pilots_only')
    output=Path(output);output.mkdir(exist_ok=False)
    old=read(v2);first=read(v1);tree=ET.parse(old['model']['path'])
    if variant==VARIANTS[1]:
        for n in SUBTALAR:tree.find('.//Coordinate[@name="'+n+'"]/locked').text='false'
    elif variant!=VARIANTS[0]:raise PermissionError('unregistered_experiment_variant')
    path=output/'M_K_actor_experiment.osim'
    if variant==VARIANTS[0]:path.write_bytes(Path(old['model']['path']).read_bytes())
    else:tree.write(path,encoding='utf-8',xml_declaration=True)
    model=asset(path);validate_model_delta(old['model'],model,variant)
    if verify_model(path,read(contract)):raise ValueError('Experimental model/contract mismatch')
    mapping=copy.deepcopy(read(old['mapping']));base_mapping=read(first['mapping'])
    for name in ('LFoot','RFoot'):mapping['segments'][name]=base_mapping['segments'][name]
    mapping.update(m_k_actor=model,version=variant,foot_frame_policy='v1 local frame; no v2 Wahba offset',
        other_frames='all v2 non-foot frames held identical between variants',experiment_only=True)
    mr=write_new(output/'mapping.json',mapping)
    head=copy.deepcopy(read(old['attachment']));head.update(m_k_actor=model,version=variant,experiment_only=True)
    hr=write_new(output/'head_neck.json',head)
    prov=write_new(output/'parameter_sources.json',dict(actor_id=actor,variant=variant,
        v1_freeze=v1,v2_freeze=v2,calibration_motions=old['calibration_motions'],new_calibration=False,
        validation_used_to_update_parameters=False,model_contract=contract,
        unique_physical_change='two subtalar lock flags only' if variant==VARIANTS[1] else 'none',**FLAGS))
    return write_new(output/'freeze.json',dict(actor_id=actor,variant=variant,version=variant,frozen=True,experiment_only=True,
        model=model,mapping=mr,attachment=hr,provenance=prov,model_contract=contract,original_model=old['model'],
        calibration_motions=old['calibration_motions'],registration=registration,
        immutable_assets=[model,mr,hr,prov],**FLAGS))


def load_experiment(freeze_ref,registration,base_contract):
    freeze=read(freeze_ref)
    if freeze['actor_id'] not in PILOT_ACTORS:raise PermissionError('two_development_pilots_only')
    if not freeze['frozen'] or not freeze['experiment_only']:raise ValueError('Experiment freeze required')
    if any(freeze[k] is not v for k,v in FLAGS.items()):raise ValueError('No dynamics or anatomical promotion')
    contract=read(freeze['model_contract']);validate_family(base_contract,contract,freeze['variant'])
    validate_model_delta(freeze['original_model'],freeze['model'],freeze['variant'])
    if registration['model_contract']!=freeze['model_contract']:raise ValueError('Wrong experiment contract')
    for ref in freeze['immutable_assets']:verify_asset(ref)
    return ProjectorV2(freeze_ref,registration)


def boundary_groups(q,fk,tol=1e-8):
    any_hit,hit=boundary_mask(q,fk,tol);hits={n:hit[:,i] for i,n in enumerate(fk.free)}
    zero=np.zeros(len(q),bool)
    def some(prefixes):return np.any([v for k,v in hits.items() if k.startswith(prefixes)],axis=0) if any(k.startswith(prefixes) for k in hits) else zero.copy()
    deep=np.any([abs(q[:,fk.index['knee_angle_'+s]]-fk.hi[fk.fi['knee_angle_'+s]])<=tol for s in ('l','r')],axis=0)
    straight=np.any([abs(q[:,fk.index['knee_angle_'+s]]-fk.lo[fk.fi['knee_angle_'+s]])<=tol for s in ('l','r')],axis=0)
    lower=some(('hip_','lumbar_','ankle_','subtalar_','mtp_'));root=some(('pelvis_',))
    upper=some(('arm_','elbow_','pro_sup_','wrist_'))
    inclusive=dict(deep_knee_upper=deep,straight_knee_lower=straight,other_lower_boundary=lower,
        upper_only=upper&~(deep|straight|lower|root),root_boundary_only=root&~(deep|straight|lower))
    assigned=zero.copy();exclusive={}
    for key in GROUPS[:-1]:exclusive[key]=inclusive[key]&~assigned;assigned|=exclusive[key]
    exclusive['In-Domain']=~any_hit
    if not np.array_equal(assigned,any_hit):raise ValueError('Boundary accounting left unclassified frames')
    return inclusive,exclusive


def signed_distribution(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,p5=None,p50=None,p95=None,min=None,max=None,abs_max=None)
    return dict(n=len(x),p5=float(np.percentile(x,5)),p50=float(np.percentile(x,50)),p95=float(np.percentile(x,95)),
        min=float(x.min()),max=float(x.max()),abs_max=float(abs(x).max()))


def jitter_trace(time,angles_deg,status):
    dt=np.diff(time)
    if not len(dt) or np.any(dt<=0):raise ValueError('Invalid native clock')
    q=np.asarray(angles_deg);dq=np.diff(q);velocity=dq/dt
    acceleration=np.diff(velocity)/((dt[1:]+dt[:-1])/2)
    regular=np.allclose(dt,np.median(dt),rtol=1e-5,atol=1e-9)
    fraction=None
    if regular:
        f,p=welch(q,fs=1/np.median(dt),nperseg=min(2048,len(q)),detrend='linear')
        total=float(p.sum());fraction=float(p[f>10].sum()/total) if total>1e-20 else 0.
    jumps=abs(dq)>5
    return dict(angle_deg=signed_distribution(q),velocity_deg_s=signed_distribution(velocity),
        acceleration_deg_s2=signed_distribution(acceleration),adjacent_over_5deg=int(jumps.sum()),
        jump_pairs_with_unresolved_endpoint=int((jumps&((status[:-1]==0)|(status[1:]==0))).sum()),
        high_frequency_above_10Hz_power_fraction=fraction,regular_clock=regular,
        engineering_jitter_flag=bool(jumps.any() or (fraction is not None and fraction>.1)),
        physiological_validity_proved=False)
