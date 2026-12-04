"""v3.3: zero calibration; exact v3 geometry, source-only causal reset."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS,request_v3_actor
from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import validate_protocol,ContinuityProjector,source_events,paired_source_audit,validate_reuse
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import audit_history
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.projection_sources_v3_3 import ContinuitySource
from motiogen.evalkit.alignment.projection_sources_temporal import ArrivalCursor,current_batch

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_3_blackout_break_refresh')
CFG=ROOT/'config/evalkit_osim_alignment_v1';CONFIG=CFG/'s6_projection_v3_3.json'


def folder(actor):
    if actor not in DEV_ACTORS:raise PermissionError('sixteen_development_only')
    p=OUT/actor.replace('/','__');p.mkdir(exist_ok=True);return p


def previous_ref(actor,relative):
    if actor not in DEV_ACTORS:raise PermissionError('sixteen_development_only')
    reg=read(asset(OUT/'registration.json'));cfg=validate_protocol(reg['protocol'])
    inventory={r['path']:r for r in read(reg['v3_1_artifact_index'])['artifacts']}
    return inventory[str(Path(cfg['v3_1_registration']['path']).parent/actor.replace('/','__')/relative)]


def require_rerun(actor):
    if actor not in read(asset(OUT/'execution_plan.json'))['rerun_actors']:
        raise PermissionError('v3_3_reused_actor_projection_forbidden')


def check_events():
    regref=asset(OUT/'registration.json');reg=read(regref);checks={};reuse=[];rerun=[];bvh_events=bvh_motions=0
    for actor in DEV_ACTORS:
        p=folder(actor);freeze=read(asset(p/'selected_freeze_v3_3.json'));source=ContinuitySource(regref,actor,p/'event_access.jsonl');source.enable_evaluation(freeze)
        old=read(previous_ref(actor,'audit/result.json'));dest=p/'events';dest.mkdir(exist_ok=False);rows=[];same=True;frames=0;events=old_events=0
        for i,ref in enumerate(old['records']):
            prior=read(ref);r=source.load(prior['motion_id'],features=False);current=source_events(r);verify_asset(prior['states'])
            with np.load(prior['states']['path'],allow_pickle=False) as z:
                np.testing.assert_array_equal(r['time'],z['time']);np.testing.assert_array_equal(current['observed'],z['observed'])
                bits=z['source_break_reasons'].copy();equal=np.array_equal(bits,current['source_break_reasons'])
            current['v3_1_source_break_reasons']=bits
            path=dest/f'record_{i:03d}.npz';np.savez_compressed(path,**current)
            meta=source.doc(source.root/f'source/record_{i:03d}.json')
            rows.append(write_new(dest/f'record_{i:03d}.json',dict(actor_id=actor,motion_id=r['motion_id'],role=r['role'],frames=len(r['time']),
                events=asset(path),source_cache=meta['arrays'],previous_states=prior['states'],previous_record=ref,all_events_identical=bool(equal),
                source_breaks=int(current['source_break'].sum()),previous_source_breaks=int(np.count_nonzero(bits)),
                changed_edge_frames=np.flatnonzero(bits!=current['source_break_reasons']).tolist())))
            same &= equal;frames+=len(r['time']);events+=int(current['source_break'].sum());old_events+=int(np.count_nonzero(bits))
        source.verify_inputs();check=write_new(dest/'result.json',dict(actor_id=actor,protocol=reg['protocol'],all_events_identical=bool(same),
            motions=len(rows),frames=frames,source_breaks=events,previous_source_breaks=old_events,records=rows));checks[actor]=check
        if actor in DEV_ACTORS[:11]:bvh_events+=events;bvh_motions+=len(rows)
        if actor in DEV_ACTORS[:11] and same:
            f=read(freeze);proof=write_new(p/'reuse_receipt.json',dict(actor_id=actor,version='v3.3',reused_version='v3.1',event_check=check,
                previous_audit=previous_ref(actor,'audit/result.json'),previous_solve=previous_ref(actor,'solve/result.json'),freeze=freeze,
                inputs_and_geometry=list(source.opened.values())+f['immutable_assets'],all_events_identical=True,motions=len(rows),frames=frames,
                projection_calls=0,native_readback_calls=0,new_ID_calls=0))
            validate_reuse(proof);write_new(p/'selected_audit.json',previous_ref(actor,'audit/result.json'));reuse.append(actor)
        else:rerun.append(actor)
        print(json.dumps(dict(actor=actor,frames=frames,old_events=old_events,new_events=events,reuse=actor in reuse)),flush=True)
    assert bvh_motions==855
    if len(reuse)==11:assert bvh_events==791
    write_new(OUT/'execution_plan.json',dict(protocol=reg['protocol'],reused_actors=reuse,rerun_actors=rerun,event_checks=checks,
        bvh_motions=bvh_motions,bvh_source_breaks=bvh_events,reuse_requires_exact_event_match=True))


def prepare():
    cfg=validate_protocol(asset(CONFIG));old=read(cfg['v3_registration']);oldsum=read(cfg['v3_summary'])
    assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==cfg['baseline']
    import opensim,scipy
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if env!=read(old['environment']):raise ValueError('Registered environment changed')
    inventory=read(oldsum['artifact_index']);refs={r['path']:r for r in inventory['artifacts']}
    prior_summary=read(cfg['v3_1_summary']);prior_index=read(prior_summary['artifact_index'])
    previous_refs={r['path']:r for r in prior_index['artifacts']}
    v32_summary=read(cfg['v3_2_summary']);v32_refs=read(v32_summary['artifact_index'])['artifacts']
    for ref in v32_refs:verify_asset(ref)
    for ref in [*refs.values(),*previous_refs.values(),cfg['v3_1_protocol'],cfg['v3_1_contract'],cfg['v3_1_summary']]:verify_asset(ref)
    write_new(OUT/'preservation_before.json',dict(index=oldsum['artifact_index'],checked=len(refs),previous_v3_1_index=prior_summary['artifact_index'],previous_v3_1_checked=len(previous_refs),previous_v3_2_index=v32_summary['artifact_index'],previous_v3_2_checked=len(v32_refs),all_hashes_match=True,heldout_payload_reads=0))
    copied=write_new(OUT/'source_access_registration.json',old)
    reg=dict(old);reg.update(schema='s6-continuity-refresh-registration-v3.3',protocol=asset(CONFIG),v3_registration=cfg['v3_registration'],source_access_registration=copied,v3_artifact_index=oldsum['artifact_index'],v3_1_artifact_index=prior_summary['artifact_index'],v3_2_artifact_index=v32_summary['artifact_index'],v3_1_registration=cfg['v3_1_registration'],environment=write_new(OUT/'environment.json',env))
    rr=write_new(OUT/'registration.json',reg);contract=read(cfg['v3_contract'])
    for a in old['actors']:
        actor=a['actor_id'];p=folder(actor);oldroot=Path(cfg['v3_registration']['path']).parent/actor.replace('/','__')
        freeze=read(refs[str(oldroot/'selected_freeze_v3.json')]);f=read(freeze)
        target=request_v3_actor(cfg['v3_contract'],a['source_id'],actor,a['motions'][0]['motion_id'],old['protocol'])
        assert target.model.as_dict()==f['model'] and target.attachment.as_dict()==f['attachment'] and target.mapping.as_dict()==f['mapping']
        assert set(f['calibration_motions'])=={m['motion_id'] for m in a['motions'] if m['role']=='calibration'}
        write_new(p/'selected_freeze_v3_3.json',freeze)
        write_new(p/'geometry_reuse_receipt.json',dict(actor_id=actor,projection_version='v3.3',geometry_version='v3',freeze=freeze,model=f['model'],attachment=f['attachment'],mapping=f['mapping'],calibration_calls=0,calibration_selection_changed=False))
        write_new(p/'foot_proxy_definition.json',read(refs[str(oldroot/'foot_proxy_definition.json')]))
    write_new(OUT/'preregistration_receipt.json',dict(registration=rr,protocol=asset(CONFIG),new_trajectory_arrays_decoded=0,geometry_recalibrations=0,motions=sum(len(a['motions']) for a in old['actors']),frames=sum(m['expected_frames'] for a in old['actors'] for m in a['motions'])))
    print('Prepared immutable v3.3 registration',flush=True)


def solve(actor):
    require_rerun(actor)
    regref=asset(OUT/'registration.json');reg=read(regref);cfg=validate_protocol(reg['protocol']);parent=folder(actor)
    freeze=read(asset(parent/'selected_freeze_v3_3.json'));source=ContinuitySource(regref,actor,parent/'solve_access.jsonl');source.enable_evaluation(freeze)
    p=Projector(freeze,reg);solver=ContinuityProjector(p,reg['protocol']);dest=parent/'solve';dest.mkdir(exist_ok=False)
    impl=dest/'implementation';impl.mkdir()
    for path in (Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/causal_projection.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_1.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_2.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_3.py',ROOT/'utils/motiogen/evalkit/alignment/projection_sources_v3_3.py'):
        shutil.copyfile(path,impl/path.name)
    write_new(dest/'run_registration.json',dict(registration=regref,freeze=freeze,protocol=reg['protocol'],implementation=[asset(p) for p in impl.iterdir()]))
    cursors=[]
    for row in source.actor['motions']:
        data=source.load(row['motion_id']);cursors.append(ArrivalCursor(data,{}))
    buffers={};start=time.time();count=0
    for tick in range(max(c.count for c in cursors)):
        active,current=current_batch(cursors,tick);batch=solver.step([c.motion_id for c in active],current)
        for i,c in enumerate(active):
            if c.motion_id not in buffers:buffers[c.motion_id]={k:np.empty((c.count,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():buffers[c.motion_id][k][tick]=v[i]
        count+=len(active)
        if tick%256==0:print(json.dumps(dict(event='causal_solve',actor=actor,tick=tick,completed_frames=count,total_frames=sum(c.count for c in cursors),seconds=time.time()-start)),flush=True)
    records=[]
    for index,c in enumerate(cursors):
        r,_=c.completed();ledger=buffers[c.motion_id];ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names));history=audit_history(ledger)
        path=dest/f'record_{index:03d}.npz';np.savez_compressed(path,**ledger)
        records.append(write_new(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=c.motion_id,role=c.role,frames=c.count,states=asset(path),history=history)))
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'result.json',dict(actor_id=actor,freeze=freeze,records=records,frames=count,models_updated=0,candidates=1,maximum_iterations=120,elapsed_seconds=time.time()-start))


def audit(actor):
    require_rerun(actor)
    from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
    from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary
    from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import native_audit_source
    from motiogen.evalkit.alignment.core.continuity_audit_v3_1 import jumps,dynamics_audit
    from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
    from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
    regref=asset(OUT/'registration.json');reg=read(regref);cfg=validate_protocol(reg['protocol']);parent=folder(actor)
    freeze=read(asset(parent/'selected_freeze_v3_3.json'));source=ContinuitySource(regref,actor,parent/'audit_access.jsonl');source.enable_evaluation(freeze)
    p=Projector(freeze,reg);dest=parent/'audit';dest.mkdir(exist_ok=False);native=NativeAudit(p,dest);dyn=NativeDynamicsProbe(p.freeze['model'],p.fk.names)
    impl=dest/'implementation';impl.mkdir()
    for path in (Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_1.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_2.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_projection_v3_3.py',ROOT/'utils/motiogen/evalkit/alignment/core/continuity_audit_v3_1.py',ROOT/'utils/motiogen/evalkit/alignment/core/actor_projection_audit.py'):
        shutil.copyfile(path,impl/path.name)
    write_new(dest/'run_registration.json',dict(registration=regref,protocol=reg['protocol'],implementation=[asset(p) for p in impl.iterdir()],offline_only=True,model_updates=0))
    oldroot=Path(cfg['v3_registration']['path']).parent/actor.replace('/','__');old=source.doc(oldroot/'audit/result.json')
    event_check=read(asset(parent/'events/result.json'))
    run=read(asset(parent/'solve/result.json'));records=[];parts=[];roles=[];native_rows=[];dynamics=[];unresolved=[];special=[]
    old_edges=write_new(dest/'registered_source_events.json',dict(edges=[read(r)['events'] for r in event_check['records']]))
    edge_refs=read(old_edges)['edges']
    for index,ref in enumerate(run['records']):
        row=read(ref);r=source.load(row['motion_id']);verify_asset(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
        prior=read(old['records'][index]);assert prior['motion_id']==row['motion_id'] and prior['role']==row['role']
        verify_asset(prior['states']);verify_asset(prior['errors'])
        with np.load(prior['states']['path'],allow_pickle=False) as z:oldq=z['q'].copy();np.testing.assert_array_equal(z['time'],r['time'])
        with np.load(prior['errors']['path'],allow_pickle=False) as z:fixed={k:z[k].copy() for k in ('knee_below_140','knee_at_140','standing_l','standing_r')}
        source_audit=paired_source_audit(ledger,r,edge_refs[index]);history=audit_history(ledger)
        na=native.record(native_audit_source(r,ledger),ledger);native_rows.append(dict(motion_id=row['motion_id'],**na['audit']))
        values=measure(r,ledger,p,source.proxy);q,t=ledger['q'],ledger['time']
        from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
        for body,spec in source.proxy['points'].items():
            j=CANONICAL_BODIES.index(body);offset=np.array(spec['local_canonical_m']);valid=r['position_valid'][:,j]&r['rotation_valid'][:,j]
            for label,T in (('source',r['frames']),('target',ledger['target_transforms'])):
                height=(T[:,j,1,3]+T[:,j,1,:3]@offset)*1000
                values[label+'_'+body+'_world_height_mm']=np.where(valid,height,np.nan)
        deep=np.any([abs(q[:,p.fk.index['knee_angle_'+s]]-np.deg2rad(140))<=1e-8 for s in ('l','r')],axis=0)
        values.update(knee_below_140=~deep,knee_at_140=deep,all_free_interior=~values['domain_bound_limited'],**{'fixed_v3_'+k:v for k,v in fixed.items()})
        for side in ('l','r'):values['standing_'+side]=(q[:,p.fk.index['knee_angle_'+side]]<=np.deg2rad(15))&(abs(q[:,p.fk.index['hip_flexion_'+side]])<=np.deg2rad(15))
        path=dest/f'errors_{index:03d}.npz';np.savez_compressed(path,time=t,**values);parts.append(values);roles.extend([row['role']]*len(t))
        dr=dynamics_audit(dyn,ledger,prior['dynamics']['arrays'],dest/f'dynamics_{index:03d}');dr.update(motion_id=row['motion_id'],role=row['role']);dynamics.append(dr)
        for alarm in dr['alarm_samples']:
            i=alarm['frame'];alarm['source_position_valid']=r['position_valid'][i].tolist();alarm['source_rotation_valid']=r['rotation_valid'][i].tolist()
            alarm['window']=[dict(frame=k,status=int(ledger['solver_status'][k]),source_break=bool(ledger['source_break'][k]),warm_start=bool(ledger['warm_start'][k]),
                source_root_step_mm=float(np.linalg.norm(r['frames'][k,0,:3,3]-r['frames'][k-1,0,:3,3])*1000) if k and r['position_valid'][k-1:k+1,0].all() else None,
                source_mask_changed=bool(k and (np.any(r['position_valid'][k]!=r['position_valid'][k-1]) or np.any(r['rotation_valid'][k]!=r['rotation_valid'][k-1]))),
                whole_person_blackout_changed=bool(ledger['source_break_reasons'][k]&1)) for k in range(max(0,i-2),min(len(t),i+3))]
        failed=np.flatnonzero(ledger['solver_status']==0)
        for i in failed:
            unresolved.append(dict(motion_id=row['motion_id'],role=row['role'],frame=int(i),time=float(t[i]),projected_gradient=float(ledger['projected_gradient'][i]),
                source_break=bool(ledger['source_break'][i]),warm_start=bool(ledger['warm_start'][i]),segment=int(ledger['source_segment_id'][i]),
                next_source_break=None if i+1==len(t) else bool(ledger['source_break'][i+1]),position_valid=r['position_valid'][i].tolist(),rotation_valid=r['rotation_valid'][i].tolist()))
        if row['motion_id'].endswith('MCSWS01G01R06.bvh'):
            for i in range(303,309):
                special.append(dict(motion_id=row['motion_id'],frame=i,time=float(t[i]),status=int(ledger['solver_status'][i]),source_break=bool(ledger['source_break'][i]),
                    warm=bool(ledger['warm_start'][i]),projected_gradient=float(ledger['projected_gradient'][i]),max_position_error_mm=float(np.nanmax(values['position_error_mm'][i])),
                    max_q_step_deg=float(abs(np.degrees(q[i]-q[i-1])).max()),source_root_step_mm=float(np.linalg.norm(r['frames'][i,0,:3,3]-r['frames'][i-1,0,:3,3])*1000)))
        records.append(write_new(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=row['motion_id'],role=row['role'],frames=len(t),states=row['states'],errors=asset(path),
            native_audit=na['audit'],history=history,source_audit=source_audit,jumps=jumps(ledger),dynamics=dr,old_v3_record=old['records'][index])))
        print(json.dumps(dict(event='audited',actor=actor,motion=row['motion_id'],frames=len(t),unresolved=len(failed),ID_peak_N=dr['linear_peak_N'],undefined_frames=dr['undefined_frames'])),flush=True)
    data={k:np.concatenate([r[k] for r in parts]) for k in parts[0]};roles=np.array(roles);scopes={}
    for role in ('calibration','validation'):
        mask=roles==role;scopes[role]=dict(all=summary(data,mask),domain={k:summary(data,mask&data[k]) for k in ('knee_below_140','knee_at_140','all_free_interior','fixed_v3_knee_below_140','fixed_v3_knee_at_140')},
            standing={side:summary(data,mask&data['standing_'+side]) for side in ('l','r')},fixed_v3_standing={side:summary(data,mask&data['fixed_v3_standing_'+side]) for side in ('l','r')})
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'unresolved_frames.json',dict(actor_id=actor,frames=unresolved,MCSWS01G01R06_recheck=special))
    write_new(dest/'result.json',dict(actor_id=actor,version='v3.3',geometry_version='v3',freeze=freeze,frames=len(roles),records=records,scopes=scopes,native_audits=native_rows,dynamics=dynamics,
        unresolved_ledger=asset(dest/'unresolved_frames.json'),old_v3_audit=source.inventory[str(oldroot/'audit/result.json')],old_v3_1_audit=previous_ref(actor,'audit/result.json'),model_hashes_unchanged=True,input_hashes_unchanged=True,
        all_original_frames_retained=True,noncalibration_parameter_updates=0,causality_future_reads=0,**FLAGS))

    write_new(parent/'selected_audit.json',asset(dest/'result.json'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','check-events','solve','audit']);ap.add_argument('--actor',choices=DEV_ACTORS);args=ap.parse_args();os.chdir(OUT)
    assert OUT.stat().st_dev!=ROOT.stat().st_dev
    denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v3.json')),OUT/'denied.jsonl')
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('v3_3_external_output_only')
    sys.addaudithook(guard)
    if args.phase=='prepare':prepare()
    elif args.phase=='check-events':check_events()
    elif args.phase=='solve':solve(args.actor)
    else:audit(args.actor)
    write_new(OUT/('completed_'+args.phase+('_'+args.actor.replace('/','__') if args.actor else '')+'.json'),dict(heldout_denied=denied))


if __name__=='__main__':main()
