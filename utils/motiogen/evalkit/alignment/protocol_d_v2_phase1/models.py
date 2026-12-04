"""Twenty Dev actors, frozen r3 calibration, post-freeze independent audits."""
import json
import time
from pathlib import Path
import numpy as np
from . import ROOT,OUT,HISTORY,R3,read,asset,write_new,verify_asset,dev_actors,require_actor


def prepare(run):
    roster=dev_actors();r3=read(asset(R3/'registration.json'))
    for ref in r3['implementation']:verify_asset(ref)
    verify_asset(r3['protocol'])
    authorization=write_new(run/'authorization.json',dict(schema='protocol-d-v2-phase1-written-authorization',
        approved=True,source='User message in this conversation, 2026-12-02',
        text='正式书面豁免该自动卡点并批准当前 Protocol D v2 规则冻结。正式授权进入 Phase 1（Dev 全量 20 人）→ 在 Stop Gate 2 停止。',
        scope=list(roster),waived_gate1_condition=3,round3_delivery=asset(R3/'delivery.json'),
        frozen_protocol=r3['protocol'],heldout_authorized=False,stop='STOP_GATE_2',parameter_changes=0))
    manifest_ref=asset(ROOT/'config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json')
    manifest=read(manifest_ref)
    refs={r['id']:{k:r[k] for k in ('path','sha256')} for r in manifest['assets'] if r['kind']=='frozen_asset'}
    registrations={};lookups={}
    for label,folder in [('dev','20261128_s6_16dev_actor_projection'),('han','20261129_s8_prep_han_kxdev_and_k2_stress')]:
        original=asset(HISTORY/folder/'registration.json');reg=read(original)
        reg['actors']=[a for a in reg['actors'] if a['actor_id'] in roster]
        reg['protocol_d_v2_registration']=dict(protocol=r3['protocol'],source_registration=original,authorization=authorization)
        registrations[label]=write_new(run/(label+'_registration.json'),reg)
        lookups.update({a['actor_id']:a for a in reg['actors']})
    xref=asset(HISTORY/'20261129_s8_core1_han_force_audit_and_closure/registration.json');xreg=read(xref)
    mxreg=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_mx_registry_v1.json'))
    actors=[]
    for actor in roster:
        require_actor(actor,phase='dev')
        a=lookups[actor];kind='han' if actor.startswith('han/') else 'dev'
        mr=next(m for group in ('M_K_dev','M_K_Han_dev') for m in manifest['models'][group] if m['actor']==actor)
        old=refs[mr['assets']['m_k_actor']];oldfreeze=asset(Path(old['path']).parent/'freeze.json')
        mass=None;height=None;mass_ref=None;oldmx=None
        if kind=='han':
            meta=next(m for m in xreg['actors'] if m['actor_id']==actor)
            mass,height=meta['mass_kg'],meta['height_m'];mass_ref=xref
            oldmx=next(m['receipt'] for m in mxreg['actors'] if m['actor_id']==actor)
        rows=sorted([m for m in a['motions'] if m['role']=='validation'],key=lambda r:r['motion_id'])
        actors.append(dict(actor_id=actor,registration=registrations[kind],old_model=old,old_freeze=oldfreeze,old_mx_receipt=oldmx,
            mass_kg=mass,mass_source=mass_ref,mass_status='independent_registered' if mass is not None else 'no_independent_mass_in_Dev_registration_template_proxy',
            calibration_motions=sorted(m['motion_id'] for m in a['motions'] if m['role']=='calibration'),
            validation_motions=[m['motion_id'] for m in rows],validation_frames=sum(m['expected_frames'] for m in rows)))
        write_new(run/require_actor(actor,phase='dev')/'independent_acceptance_metadata.json',dict(actor_id=actor,
            height_m=height,mass_kg=mass,source=mass_ref,calibration_input=False))
    assert len(actors)==20
    write_new(run/'registration.json',dict(schema='protocol-d-v2-phase1-registration',authorization=authorization,
        roster_source=manifest_ref,protocol=r3['protocol'],implementation=r3['implementation'],actors=actors,
        phase1_authorized=True,heldout_authorized=False,validation_frames_used_for_calibration=0,
        workers_max=2,blas_threads=1,reference_policy='recompute all registered validation native trajectories; no historical R_K substitution',
        degradation_policy='original registered S7-v2 and Han stress windows, B/C, eight frozen representations',
        no_parameter_changes=True))
    print(json.dumps(dict(actors=20,validation_records=sum(len(r['validation_motions']) for r in actors),
        validation_frames=sum(r['validation_frames'] for r in actors),registered=True)),flush=True)


def context(run,actor):
    folder=require_actor(actor,phase='dev')
    reg=read(asset(run/'registration.json'));auth=read(reg['authorization'])
    if not auth['approved'] or actor not in auth['scope'] or auth['heldout_authorized']:
        raise PermissionError('written_Dev_authorization_required')
    for ref in reg['implementation']:verify_asset(ref)
    verify_asset(reg['protocol'])
    row=next(r for r in reg['actors'] if r['actor_id']==actor)
    if read(row['old_freeze'])['model']['sha256']!=row['old_model']['sha256']:
        raise ValueError('legacy_model_freeze_mismatch')
    return reg,row,run/folder


def source_for(row,dest):
    require_actor(row['actor_id'],phase='dev')
    if row['actor_id'].startswith('han/'):
        from ..han_projection_source import HanProjectionSource
        return HanProjectionSource(row['registration'],row['actor_id'],dest/'source_access.jsonl')
    from ..projection_sources_v3 import DevelopmentSource
    return DevelopmentSource(row['registration'],row['actor_id'],dest/'source_access.jsonl')


def calibrate_actor(run,actor):
    from ..protocol_d_v2.calibration import calibrate,derive_mx
    reg,row,dest=context(run,actor)
    source=source_for(row,dest)
    try:
        records=[source.load(m) for m in row['calibration_motions']]
        frozen=calibrate(source,records,dest/'target',reg['protocol'])
        mx=derive_mx(frozen,dest/'model_x',row['mass_kg'])
        source.verify_inputs()
        result=write_new(dest/'calibration_result.json',dict(actor_id=actor,freeze=frozen,mx=mx,
            calibration_frames=sum(len(r['time']) for r in records),validation_frames_used=0,status='MODEL_FROZEN',
            mass_source=row['mass_source'],mass_status=row['mass_status']))
        print(actor,'MODEL_FROZEN',flush=True)
        return result
    except Exception as exc:
        write_new(dest/('calibrate_failure_'+str(time.time_ns())+'.json'),dict(actor_id=actor,type=type(exc).__name__,error=str(exc)))
        raise


def anatomy_actor(run,actor):
    from ..protocol_d_v2.anatomy import inspect_model,scaling_audit,native_agreement
    from ..protocol_d_v2.render_full import neutral
    reg,row,dest=context(run,actor);cal=read(asset(dest/'calibration_result.json'))
    frozen=read(cal['freeze']);mx=read(cal['mx']);source_reg=read(row['registration']);domain=read(source_reg['model_contract'])
    directory=dest/'audit';directory.mkdir(exist_ok=False)
    base=asset(dest/'target/registered_base.osim')
    anatomy={name:inspect_model(ref,domain) for name,ref in [('template',base),('old',row['old_model']),('new',frozen['model']),('MX',mx['model'])]}
    meta=read(asset(dest/'independent_acceptance_metadata.json'));height=meta['height_m'];h=anatomy['new']['mesh_height_m']
    anatomy['height_acceptance']=dict(measured_m=h,true_m=height,signed_relative_error=None if height is None else h/height-1,
        status='NOT_AVAILABLE' if height is None else ('PASS' if abs(h/height-1)<=.05 else 'FAIL'),used_in_fit=False)
    provenance=read(frozen['provenance'])
    scaling=scaling_audit(base,frozen['model'],provenance['scales'])
    anatomy['scaling_audit']=write_new(directory/'scaling.json',scaling)
    anatomy['native_agreement']=native_agreement(frozen['model'],mx['model'],domain)
    anatomy['mass_error_kg']=abs(anatomy['MX']['total_mass_kg']-mx['target_mass_kg'])
    structural=bool(scaling['passed'] and anatomy['native_agreement']['passed'] and not anatomy['new']['contract_issues']
        and anatomy['new']['torso_COM_minus_shoulder_m']<0 and all(b['inertia_valid'] for b in anatomy['MX']['bodies']) and anatomy['mass_error_kg']<1e-6)
    anatomy['structural_gate_passed']=structural
    anatomy['anatomical_gate_passed']=structural and anatomy['height_acceptance']['status']!='FAIL'
    ref=write_new(directory/'anatomy.json',anatomy)
    views=neutral(directory,[('Template',base),('Old Protocol D',row['old_model']),('Protocol D v2 r3',frozen['model'])],domain)
    write_new(dest/'model_audit_result.json',dict(actor_id=actor,anatomy=ref,views=views,status='POSTFREEZE_AUDITED',qualification_promoted=False))
    print(actor,'ANATOMY',anatomy['anatomical_gate_passed'],'height',anatomy['height_acceptance'],flush=True)
