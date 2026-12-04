"""Full registered Han source ledger, unchanged X3/X4 kernels, honest failures."""
import time,warnings
from . import *
from .models import context
from ..protocol_d_v2_phase1.forces import optical_template,demand_record
from ..protocol_d_v2_phase1.closure import close_record
from ..protocol_d_v2_phase1.stress import arrays
from ..core.target_kinematics import TargetFK
from ..core.s8_core1_native import NativeClosure
from ..core.s8_core2a_native import NativeDemand
from ..s8_core1_models import mesh_vertices
from s8_core1_audit import audit_record as original_audit_record
from kx2b_force_receipts import finite_receipt
from .access import clone

audit_record=clone(original_audit_record,verify=verify_asset,asset=asset)


def forces_actor(run,actor):
    if not actor.startswith('han/'):raise PermissionError('Han_force_only')
    reg,row,dest=context(run,actor);cal=read(asset(dest/'calibration_result.json'))
    native={r['motion_id']:r for r in map(read,read(asset(dest/'native_result.json'))['records'])}
    source_rows=[r for r in read(reg['force_registration'])['records'] if r['actor_id']==actor]
    models={'new':read(cal['mx']),'old':read(row['old_mx_receipt'])}
    domain=read(read(row['registration'])['model_contract']);meta=read(asset(dest/'independent_acceptance_metadata.json'))
    fks={v:TargetFK(m['model'],domain) for v,m in models.items()}
    models={v:dict(m,coordinate_names=fks[v].names) for v,m in models.items()}
    engines={v:NativeClosure(m['model']['path'],fks[v].names) for v,m in models.items()}
    demands={v:NativeDemand(m['model']['path'],fks[v].names) for v,m in models.items()}
    meshes={v:mesh_vertices(m['model']['path']) for v,m in models.items()}
    from .checkpoint import resume_records
    resumed=resume_records(run,actor,'forces')
    root=dest/'forces'
    if root.exists():root=dest/('forces_retry_'+str(time.time_ns()))
    root.mkdir(exist_ok=False);tpl=optical_template(actor,source_rows,root);results=[];start=time.monotonic()
    for i,original in enumerate(source_rows):
        if original['motion_id'] in resumed:
            ref=resumed[original['motion_id']];record=read(ref)
            if record['original_source']!=original['source']:raise ValueError('checkpoint_source_identity_changed')
            results.append(ref);continue
        motion=original['motion_id'];md=root/f'record_{i:04d}';md.mkdir();branches={};counts=[]
        for variant,model in models.items():
            vd=md/variant;vd.mkdir();ad=vd/'source_audit';ad.mkdir();xd=vd/'X4_1';xd.mkdir()
            kr=native.get(motion)
            if bool(kr)!=(original['states'] is not None):raise ValueError('registered_force_K_availability_changed')
            source=dict(original,states=kr[variant+'_K']['arrays'] if kr else None)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                try:
                    result=audit_record(source,model,engines[variant],meshes[variant],tpl,ad)
                    result=finite_receipt(result)
                except ValueError as exc:
                    if str(exc)!='Contradictory float-point source metadata' or source['states'] is not None or source['k_disposition']!='quarantined':
                        write_new(ad/'engineering_failure.json',dict(actor_id=actor,motion_id=motion,error=str(exc),type=type(exc).__name__))
                        raise
                    # Exact original KX2-B quarantine policy; unknown failures
                    # abort the stage and are never recast as dirty source data.
                    result=dict(source,status='SOURCE_AUDIT_FAILURE_RETAINED',arrays=None,frames=None,
                        eligible_optical_frames=0,primary_bucket=1,source_frame_denominator_unknown=True,
                        error_type=type(exc).__name__,error=str(exc),issues=['contradictory_original_point_metadata','no_frozen_R_K'],original_quarantine_policy_unchanged=True,
                        qualification_promoted=False)
            aref=write_new(ad/'result.json',result)
            if result['arrays'] is None:
                xref=write_new(xd/'result.json',dict(actor_id=actor,motion_id=motion,action=original['action'],status='SOURCE_UNVERIFIABLE',
                    source_frames=None,scored_frames=0,arrays=None,predictions=None,reason=result.get('error',result.get('status','source_unverifiable')),qualification_promoted=False))
            else:
                trajectory=arrays(source['states']) if source['states'] else None
                xref=demand_record(source,result,trajectory,model,demands[variant],tpl,meta['height_m'],xd)
            branches[variant]=dict(source_audit=aref,X4_1=xref,kinematics_available=kr is not None,
                source_audit_status=result.get('status','audited'))
            counts.append(result['frames'])
        if counts[0]!=counts[1]:raise ValueError('old_new_original_source_denominator_mismatch')
        results.append(write_new(md/'result.json',dict(actor_id=actor,motion_id=motion,original_source=original['source'],
            source_frames=counts[0],source_frame_denominator_unknown=counts[0] is None,k_disposition=original['k_disposition'],branches=branches)))
        print(actor,'SOURCE_X',i+1,'/',len(source_rows),'s',round(time.monotonic()-start),flush=True)
    write_new(dest/'forces_result.json',dict(actor_id=actor,records=results,source_count=len(source_rows),complete=len(results)==len(source_rows),
        mass_kg=meta['mass_kg'],height_m=meta['height_m'],label=LABEL,qualification_promoted=False))


def ensure_qualified_closure(run,actor):
    reg,row,dest=context(run,actor);path=dest/'qualified_closure_result.json'
    if path.exists():
        if not read(asset(path))['complete']:raise ValueError('incomplete_closure')
        return
    cal=read(asset(dest/'calibration_result.json'));models={'new':read(cal['mx']),'old':read(row['old_mx_receipt'])}
    domain=read(read(row['registration'])['model_contract']);meta=read(asset(dest/'independent_acceptance_metadata.json'))
    fks={v:TargetFK(m['model'],domain) for v,m in models.items()}
    engines={v:NativeClosure(m['model']['path'],fks[v].names) for v,m in models.items()}
    from .checkpoint import resume_records
    resumed=resume_records(run,actor,'closure')
    force=read(asset(dest/'forces_result.json'));root=dest/'qualified_X3_closure'
    if root.exists():root=dest/('qualified_X3_closure_retry_'+str(time.time_ns()))
    root.mkdir(exist_ok=False);results=[]
    for i,record in enumerate(map(read,force['records'])):
        if record['motion_id'] in resumed:
            ref=resumed[record['motion_id']];prior=read(ref)
            for variant in ('old','new'):
                if read(prior['branches'][variant])['source_audit']!=record['branches'][variant]['source_audit']:
                    raise ValueError('checkpoint_closure_source_changed')
            results.append(ref);continue
        md=root/f'record_{i:04d}';md.mkdir();branches={}
        for variant,model in models.items():
            vd=md/variant;vd.mkdir();ref=record['branches'][variant]['source_audit'];audit=read(ref)
            if audit['arrays'] is None:
                branches[variant]=write_new(vd/'result.json',dict(actor_id=actor,motion_id=record['motion_id'],status='SOURCE_UNVERIFIABLE',
                    source_audit=ref,source_frames=None,branches={},qualification_promoted=False))
            else:branches[variant]=close_record(ref,model,fks[variant],engines[variant],meta['height_m'],vd)
        results.append(write_new(md/'result.json',dict(actor_id=actor,motion_id=record['motion_id'],branches=branches)))
        if i%10==0:print(actor,'QUALIFIED_X3',i+1,'/',len(force['records']),flush=True)
    write_new(path,dict(actor_id=actor,records=results,source_count=len(force['records']),complete=len(results)==len(force['records']),qualification_promoted=False))
