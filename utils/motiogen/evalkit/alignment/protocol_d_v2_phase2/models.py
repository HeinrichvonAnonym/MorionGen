"""Registered KX2 identities and frozen-calibration routing; no numerical edits."""
import time
from . import *
from .access import require_actor,clone,forbidden,path_actor


def prepare(run):
    inv=read(asset(run/'inventory.json'));auth=read(inv['authorization'])
    if not auth['approved'] or set(auth['scope'])!=set(ACTORS):raise PermissionError('written_twelve_actor_scope')
    r3=read(asset(R3/'registration.json'))
    for ref in r3['implementation']+[r3['protocol']]:verify_asset(ref)
    frozen=read(asset(DEV_RUN/'reproduction.json'))
    for r in frozen['orchestration']:verify_asset(r['source'])
    source_regs={};lookup={}
    for track,root in [('A',LEGACY_A),('B',LEGACY_B)]:
        original=asset(root/'registration.json');reg=read(original)
        if any(a['actor_id'] not in ACTORS for a in reg['actors']):raise PermissionError('mixed_registration')
        reg['phase2_reverification']=dict(authorization=inv['authorization'],original_registration=original,label=LABEL)
        source_regs[track]=write_new(run/('source_'+track+'_registration.json'),reg)
        lookup.update({a['actor_id']:(track,a) for a in reg['actors']})
    force_ref=asset(LEGACY_B/'force/registration.json');force=read(force_ref)
    force_models=read(asset(LEGACY_B/'force/model_registry.json'))
    oldmx={}
    for ref in force_models['actors']:
        m=read(ref);require_actor(m['actor_id']);oldmx[m['actor_id']]=ref
    actors=[]
    for actor in ACTORS:
        folder=require_actor(actor);track,a=lookup[actor];root=LEGACY_B if track=='B' else LEGACY_A
        oldfreeze=read(asset(root/folder/'selected_freeze.json'));old=read(oldfreeze)
        if old['actor_id']!=actor or not old['frozen']:raise ValueError('legacy_identity')
        mass=height=None;mass_ref=None
        if track=='B':
            meta=next(x for x in force['actors'] if x['actor_id']==actor)
            mass,height=meta['mass_kg'],meta['height_m'];mass_ref=force_ref
        rows=sorted((m for m in a['motions'] if m['role']=='validation'),key=lambda m:m['motion_id'])
        actors.append(dict(actor_id=actor,track=track,registration=source_regs[track],old_model=old['model'],old_freeze=oldfreeze,
            old_mx_receipt=oldmx.get(actor),mass_kg=mass,mass_source=mass_ref,
            mass_status='independent_registered' if mass is not None else 'no_independent_mass_in_registered_metadata_template_proxy',
            calibration_motions=sorted(m['motion_id'] for m in a['motions'] if m['role']=='calibration'),
            validation_motions=[m['motion_id'] for m in rows],validation_frames=sum(m['expected_frames'] for m in rows)))
        write_new(run/folder/'independent_acceptance_metadata.json',dict(actor_id=actor,height_m=height,mass_kg=mass,source=mass_ref,
            calibration_input=False,raw_stature_gate_retained=True,Dev_stature_waiver_not_a_fitted_correction=True))
    write_new(run/'registration.json',dict(schema='protocol-d-v2-phase2-registration',authorization=inv['authorization'],label=LABEL,
        second_blind_test_claim=False,protocol=r3['protocol'],implementation=r3['implementation'],
        frozen_phase1_code=[x['source'] for x in frozen['orchestration']],actors=actors,force_registration=force_ref,
        validation_frames_used_for_calibration=0,workers_max=2,blas_threads=1,no_parameter_changes=True))
    print('REGISTERED_PHASE2',len(actors),'motions',sum(len(r['validation_motions']) for r in actors),'frames',sum(r['validation_frames'] for r in actors),flush=True)


def context(run,actor):
    folder=require_actor(actor);reg=read(asset(run/'registration.json'));auth=read(reg['authorization'])
    if not auth['approved'] or set(auth['scope'])!=set(ACTORS) or auth['label']!=LABEL:raise PermissionError('written_reverification_authorization_required')
    for ref in reg['implementation']+[reg['protocol']]+reg['frozen_phase1_code']:verify_asset(ref)
    row=next(r for r in reg['actors'] if r['actor_id']==actor)
    if read(row['old_freeze'])['model']['sha256']!=row['old_model']['sha256']:raise ValueError('legacy_model_freeze_changed')
    return reg,row,run/folder


def grant_refs(actor,value):
    require_actor(actor)
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:
            if forbidden(value['path']):raise PermissionError('source_reference_permanent_seal')
            identity=path_actor(value['path'])
            if identity is not None and identity!=actor:raise PermissionError('cross_actor_reference')
        else:
            for v in value.values():grant_refs(actor,v)
    elif isinstance(value,list):
        for v in value:grant_refs(actor,v)


def source_for(row,dest):
    actor=row['actor_id'];require_actor(actor)
    from ..core.pilot_access import PilotAccess
    if actor.startswith('han/'):
        from ..kx2b_sources import BlindAccess
        from ..han_projection_source import HanProjectionSource
        class Access(PilotAccess):
            __init__=clone(BlindAccess.__init__,require_actor=require_actor,grant_refs=grant_refs)
        class Source(HanProjectionSource):
            __init__=clone(HanProjectionSource.__init__,HanAccess=Access,require_actor=require_actor)
    else:
        from ..kx2a_sources import BlindAccess
        from ..projection_sources_v3 import DevelopmentSource
        def archive(actor,ref):
            require_actor(actor)
            expected=OUT.parent.parent/'datasets/collaborate_mingei_mocap_v1/files/Television_AssemblyPackaging.zip'
            if ref['path']!=str(expected):raise PermissionError('exact_BVH_container_required')
        class Access(PilotAccess):
            __init__=clone(BlindAccess.__init__,require_actor=require_actor,grant_refs=grant_refs,grant_bvh_archive=archive)
        class Source(DevelopmentSource):
            __init__=clone(DevelopmentSource.__init__,DevelopmentAccess=Access)
    return Source(row['registration'],actor,dest/'source_access.jsonl')


def calibrate_actor(run,actor):
    from ..protocol_d_v2 import calibration
    from ..protocol_d_v2.access import validate_calibration
    validate=clone(validate_calibration,require_actor=require_actor)
    calibrate=clone(calibration.calibrate,validate_calibration=validate)
    reg,row,dest=context(run,actor);source=source_for(row,dest)
    try:
        records=[source.load(m) for m in row['calibration_motions']]
        frozen=calibrate(source,records,dest/'target',reg['protocol'])
        mx=calibration.derive_mx(frozen,dest/'model_x',row['mass_kg']);source.verify_inputs()
        write_new(dest/'calibration_result.json',dict(actor_id=actor,freeze=frozen,mx=mx,
            calibration_frames=sum(len(r['time']) for r in records),validation_frames_used=0,status='MODEL_FROZEN',
            label=LABEL,original_calibration_code_object=True,mass_source=row['mass_source'],mass_status=row['mass_status']))
        from ..protocol_d_v2_phase1.models import anatomy_actor
        clone(anatomy_actor,context=context)(run,actor)
    except Exception as exc:
        write_new(dest/('model_failure_'+str(time.time_ns())+'.json'),dict(actor_id=actor,type=type(exc).__name__,error=str(exc),retuned=False))
        raise


def numerical_stage(run,actor,stage):
    from ..protocol_d_v2_phase1 import kinematics,stress,proxy
    def capability_writer(path,doc):
        doc=dict(doc,schema=doc['schema'].replace('phase1','phase2'),evaluation_label=LABEL)
        return write_new(path,doc)
    capability=clone(kinematics.capability,context=context,write_new=capability_writer)
    if stage=='native':
        _,_,dest=context(run,actor)
        if (dest/'native').exists() and not (dest/'native_result.json').exists():
            attempt=dest/'attempts'/('native_'+str(time.time_ns()));attempt.mkdir(parents=True,exist_ok=False)
            write_new(attempt/'calibration_result.json',read(asset(dest/'calibration_result.json')))
            def retry_context(run,actor):
                reg,row,_=context(run,actor)
                return reg,row,attempt
            clone(kinematics.native_actor,context=retry_context,source_for=source_for,capability=capability)(run,actor)
            return write_new(dest/'native_result.json',read(asset(attempt/'native_result.json')))
        return clone(kinematics.native_actor,context=context,source_for=source_for,capability=capability)(run,actor)
    if stage=='stress':return clone(stress.stress_actor,context=context,source_for=source_for,capability=capability)(run,actor)
    if stage=='proxy':return clone(proxy.proxy_actor,context=context)(run,actor)
    raise ValueError(stage)
