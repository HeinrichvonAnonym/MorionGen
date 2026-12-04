"""Sixteen admitted Dev actors, immutable v3 targets and unchanged G1 solver."""
import argparse
import copy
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
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS,validate_protocol,calibrate_nonfoot_frames,freeze_readout
from motiogen.evalkit.alignment.core.handoff_contract import authorize_source,FLAGS,CANONICAL_BODIES
from motiogen.evalkit.alignment.core.actor_projection import calibrate,Projector
from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary,boundary_mask
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from motiogen.evalkit.alignment.core.temporal_audit import audit_history,rotation_steps
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.projection_sources_v3 import DevelopmentSource
from motiogen.evalkit.alignment.projection_sources_temporal import ArrivalCursor,current_batch

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')
PRIOR=OUT.parent/'20261128_pilot_temporal_and_subtalar_final';CFG=ROOT/'config/evalkit_osim_alignment_v1'
CONFIG=CFG/'s6_projection_v3.json';ROLES=('calibration','validation')


def folder(actor):
    if actor not in DEV_ACTORS:raise PermissionError('sixteen_development_only')
    p=OUT/actor.replace('/','__');p.mkdir(exist_ok=True);return p


def prepare():
    cfg=validate_protocol(asset(CONFIG));assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==cfg['baseline']
    old=read(asset(PRIOR/'registration.json'));contract_ref=asset(CFG/'a_to_k_skeleton_contract_v2.json');contract=read(contract_ref)
    initial_ref=read(asset(OUT.parent/'20261128_dev_actor_projection_pilot_v2/registration_v2.json'))['v1_registration']
    initial=read(initial_ref)
    import opensim,scipy
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if env!=read(old['environment']):raise ValueError('Registered environment changed')
    actors=[]
    for actor in DEV_ACTORS:
        row=next(r for r in contract['allowlist'] if r['actor_id']==actor);authorize_source(contract_ref,row['source_id'],actor,row['motions'][0])
        binding=read(row['certificate'])['binding'];source=read(binding['source_validation'])
        a={k:binding[k] for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets')}
        a.update(actor_id=actor,source_id=row['source_id'],partition='development',certificate=row['certificate'],gate=row['gate'],source_validation=binding['source_validation'])
        if row['source_id']=='collaborate_bvh':
            records={r['member']:r for r in source['recordings']};motions=sorted(row['motions']);cal=motions[:2]
            a['archive']=str(Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/datasets/collaborate_mingei_mocap_v1/files')/(actor.split('/')[1]+'.zip'))
            a['motions']=[dict(motion_id=m,role='calibration' if m in cal else 'validation',payload_sha256=records[m]['sha256'],expected_frames=records[m]['all_source_frames']) for m in motions]
            a['selection_rule']='lexicographic first two admitted K records; source A calibration outside whitelist excluded'
        else:
            original={r['motion']:(r['role'],ref) for r,ref in zip(source['original_roles'],source['records']) if r['motion'] in row['motions']}
            obs={r['motion']:r for r in read(binding['observability'])['records'] if r['motion'] in row['motions']}
            if set(original)!=set(row['motions']) or set(obs)!=set(row['motions']):raise ValueError('Retained scope differs')
            a['motions']=[]
            for m in row['motions']:
                role,ref=original[m];rec=read(ref)
                if rec['motion']!=m or rec['model']!=a['model']:raise ValueError('Frozen native source model or motion differs')
                if ref not in source['retained_records']:raise ValueError('Quarantined record in registration')
                a['motions'].append(dict(motion_id=m,role='calibration' if role=='calibration' else 'validation',record=ref,observability_mask=obs[m]['mask'],expected_frames=rec['frames']))
            a['selection_rule']='exact original registered two calibration roles, restricted to retained certificate motions'
        if sum(r['role']=='calibration' for r in a['motions'])!=2:raise ValueError('Two calibration records required')
        if actor in ('bvh/AirplaneRiveting/S01','andy/2274'):
            prior=next(r for r in old['actors'] if r['actor_id']==actor)
            for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets'):assert a[k]==prior[k]
            assert [{k:v for k,v in r.items() if k!='expected_frames'} for r in a['motions']]==prior['motions']
            a.update(reuse_freeze=prior['c9_groups']['subtalar_locked']['freeze'],reviewed_source_cache=prior['source_cache'],
                prior_g1_result=asset(PRIOR/actor.replace('/','__')/'g1_locked_causal/audit/result.json'))
        actors.append(a)
    protected={r['path']:r for r in old['protected_previous']}
    for r in read(asset(PRIOR/'artifact_index.json'))['artifacts']:protected[r['path']]=r
    for p in (PRIOR/'artifact_index.json',PRIOR/'final_git_audit.json',PRIOR/'commit_receipt.json',ROOT/'develop_logs/notes/20261128_pilot_temporal_and_subtalar_final.summary.json',ROOT/'develop_logs/notes/20261128_pilot_temporal_and_subtalar_final.md'):
        r=asset(p);protected[r['path']]=r
    # No traversal or checksum reopening of sealed actor payloads or unrelated
    # Han/OpenCap certificates. Historical path registrations remain intact.
    protected={p:r for p,r in protected.items() if '/plans/' not in p and not any(s in p.lower() for s in ('/han','_han_','opencap'))}
    for ref in protected.values():verify_asset(ref)
    envref=write_new(OUT/'environment.json',env)
    reg=dict(schema='s6-development-projection-v3',baseline=cfg['baseline'],protocol=asset(CONFIG),source_contract=contract_ref,official_split=old['official_split'],
        actors=actors,target_family=old['target_family'],base_model=old['base_model'],model_contract=old['model_contract'],calibration=initial['calibration'],calibration_protocol_source=initial_ref,
        solver={**old['solver'],**{k:read(cfg['causal_protocol'])['single_candidate'][k] for k in ('candidates','maximum_iterations','initial_damping','projected_gradient_tolerance')}},
        readback=old['readback'],error_account=old['error_account'],environment=envref,protected_previous=list(protected.values()),
        no_heldout_reads=True,no_baseline_degradation_fits=True,native_dynamics_audit_only=True,**FLAGS)
    regref=write_new(OUT/'registration.json',reg)
    write_new(OUT/'preregistration_receipt.json',dict(registration=regref,protocol=asset(CONFIG),causal_protocol=cfg['causal_protocol'],new_trajectory_arrays_decoded=0,
        actors=[dict(actor_id=a['actor_id'],motions=len(a['motions']),frames=sum(r['expected_frames'] for r in a['motions']),calibration_motions=[r['motion_id'] for r in a['motions'] if r['role']=='calibration']) for a in actors]))
    print(json.dumps(dict(actors=16,motions=sum(len(a['motions']) for a in actors),frames=sum(r['expected_frames'] for a in actors for r in a['motions']),protected=len(protected))),flush=True)


def calibrate_actor(actor):
    regref=asset(OUT/'registration.json');reg=read(regref);dest=folder(actor);source=DevelopmentSource(regref,actor,dest/'calibration_access.jsonl')
    row=source.actor;expected=[r['motion_id'] for r in row['motions'] if r['role']=='calibration']
    if row.get('reuse_freeze'):
        old=read(row['reuse_freeze']);assert set(old['calibration_motions'])==set(expected)
        freeze=freeze_readout(dest/'target_v3',actor,row['reuse_freeze'],None,regref,reuse=True)
    else:
        records=[source.load(m) for m in expected]
        geometry=calibrate(source.access,source.native,records,dest/'calibration_geometry')
        template=copy.deepcopy(reg);template['solver']['maximum_iterations']=24;p=Projector(geometry,template)
        for index,r in enumerate(records):
            values=[]
            for lo in range(0,len(r['time']),256):
                part={k:v[lo:lo+256] if isinstance(v,np.ndarray) and len(v)==len(r['time']) else v for k,v in r.items()}
                _,T,_,_,_=p.solve(part);values.append(T)
            r['v1_target']=np.concatenate(values)
            np.savez_compressed(dest/f'calibration_template_{index}.npz',time=r['time'],target_transforms=r['v1_target'])
        conventions=calibrate_nonfoot_frames(records,expected)
        freeze=freeze_readout(dest/'target_v3',actor,geometry,conventions,regref)
    source.verify_inputs();write_new(dest/'selected_freeze_v3.json',freeze)
    write_new(dest/'foot_proxy_definition.json',source.proxy)
    print(json.dumps(dict(event='v3_frozen',actor=actor,reused=bool(row.get('reuse_freeze')),calibration=expected)),flush=True)


def solve(actor):
    regref=asset(OUT/'registration.json');reg=read(regref);cfg=validate_protocol(reg['protocol']);parent=folder(actor)
    freeze=read(asset(parent/'selected_freeze_v3.json'));source=DevelopmentSource(regref,actor,parent/'solve_access.jsonl');source.enable_evaluation(freeze)
    p=Projector(freeze,reg);solver=CausalProjector(p,cfg['causal_protocol'],'g1_locked_causal');dest=parent/'solve';dest.mkdir(exist_ok=False)
    impl=dest/'implementation';impl.mkdir()
    for path in (Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/causal_projection.py',ROOT/'utils/motiogen/evalkit/alignment/core/development_projection_v3.py',ROOT/'utils/motiogen/evalkit/alignment/projection_sources_v3.py'):
        shutil.copyfile(path,impl/path.name)
    write_new(dest/'run_registration.json',dict(registration=regref,freeze=freeze,protocol=reg['protocol'],causal_protocol=cfg['causal_protocol'],implementation=[asset(p) for p in impl.iterdir()]))
    cursors=[]
    for row in source.actor['motions']:
        data=source.load(row['motion_id']);assert len(data['time'])==row['expected_frames'];cursors.append(ArrivalCursor(data,{}))
        print(json.dumps(dict(event='source_loaded',actor=actor,motion=row['motion_id'],frames=len(data['time']))),flush=True)
    buffers={};start=time.time();count=0
    for tick in range(max(c.count for c in cursors)):
        active,current=current_batch(cursors,tick);batch=solver.step([c.motion_id for c in active],current)
        for i,c in enumerate(active):
            if c.motion_id not in buffers:buffers[c.motion_id]={k:np.empty((c.count,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():buffers[c.motion_id][k][tick]=v[i]
        count+=len(active)
        if tick%256==0:print(json.dumps(dict(event='causal_solve',actor=actor,tick=tick,completed_frames=count,total_frames=sum(c.count for c in cursors),seconds=time.time()-start)),flush=True)
    records=[];reuse=[]
    prior={read(r)['motion_id']:read(r) for r in read(source.actor['prior_g1_result'])['records']} if source.actor.get('prior_g1_result') else {}
    for index,c in enumerate(cursors):
        r,_=c.completed();ledger=buffers[c.motion_id];ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names))
        history=audit_history(ledger,read(cfg['causal_protocol']))
        if prior:
            ref=prior[c.motion_id]['states'];verify_asset(ref)
            with np.load(ref['path'],allow_pickle=False) as z:
                for key in ('q','target_transforms','solver_status','solver_iterations','warm_start'):np.testing.assert_array_equal(ledger[key],z[key])
            reuse.append(dict(motion_id=c.motion_id,prior=ref,bit_identical_G1_trajectory=True))
        path=dest/f'record_{index:03d}.npz';np.savez_compressed(path,**ledger)
        records.append(write_new(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=c.motion_id,role=c.role,frames=c.count,states=asset(path),history=history)))
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'result.json',dict(actor_id=actor,freeze=freeze,records=records,frames=count,models_updated=0,candidates=1,maximum_iterations=120,reused_pilot_comparison=reuse,elapsed_seconds=time.time()-start))


def audit(actor):
    regref=asset(OUT/'registration.json');reg=read(regref);cfg=validate_protocol(reg['protocol']);parent=folder(actor);freeze=read(asset(parent/'selected_freeze_v3.json'))
    source=DevelopmentSource(regref,actor,parent/'audit_access.jsonl');source.enable_evaluation(freeze);p=Projector(freeze,reg)
    dest=parent/'audit';dest.mkdir(exist_ok=False);native=NativeAudit(p,dest);dyn=NativeDynamicsProbe(p.freeze['model'],p.fk.names)
    run=read(asset(parent/'solve/result.json'));records=[];parts=[];roles=[];native_rows=[];dynamics=[]
    for index,ref in enumerate(run['records']):
        row=read(ref);r=source.load(row['motion_id']);verify_asset(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
        na=native.record(r,ledger);native_rows.append(dict(motion_id=row['motion_id'],**na['audit']));history=audit_history(ledger,read(cfg['causal_protocol']))
        values=measure(r,ledger,p,source.proxy);q=ledger['q'];t=ledger['time'];names=p.fk.names
        deep=np.any([abs(q[:,p.fk.index['knee_angle_'+s]]-np.deg2rad(140))<=1e-8 for s in ('l','r')],axis=0)
        values.update(knee_below_140=~deep,knee_at_140=deep,all_free_interior=~values['domain_bound_limited'])
        for side in ('l','r'):values['standing_'+side]=(q[:,p.fk.index['knee_angle_'+side]]<=np.deg2rad(15))&(abs(q[:,p.fk.index['hip_flexion_'+side]])<=np.deg2rad(15))
        path=dest/f'errors_{index:03d}.npz';np.savez_compressed(path,time=t,**values);parts.append(values);roles.extend([row['role']]*len(t))
        cols=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')];steps=abs(np.degrees(np.diff(q[:,cols],axis=0)))
        jumps=dict(adjacent_pairs=len(t)-1,any_coordinate_over_5deg_pairs=int(np.any(steps>5,axis=1).sum()),maximum_coordinate_jump_deg=float(steps.max()),
            per_coordinate={names[col]:dict(over_5deg_pairs=int((steps[:,j]>5).sum()),max_deg=float(steps[:,j].max())) for j,col in enumerate(cols)},
            body_world={body:dict(over_5deg_pairs=int((rotation_steps(ledger['target_transforms'][:,j,:3,:3])>5).sum()),max_deg=float(rotation_steps(ledger['target_transforms'][:,j,:3,:3]).max())) for j,body in enumerate(CANONICAL_BODIES)})
        qd=np.gradient(q,t,axis=0);qdd=np.gradient(qd,t,axis=0);scale=np.array([1 if n in ('pelvis_tx','pelvis_ty','pelvis_tz') else .1 for n in names])
        accel=np.linalg.norm(qdd*scale,axis=1);largest=np.argsort(-accel,kind='stable')[:10];js=np.argsort(-steps.max(1),kind='stable')[:10]
        indices=np.unique(np.r_[np.linspace(0,len(t)-1,min(21,len(t)),dtype=int),0,1,len(t)-2,len(t)-1,largest,js,js+1])
        forces=np.array([dyn.inverse_dynamics(q[i],qd[i],qdd[i]) for i in indices]);assert np.isfinite(forces).all()
        linear=np.array([n in ('pelvis_tx','pelvis_ty','pelvis_tz') for n in names]);fp=dest/f'dynamics_{index:03d}.npz';np.savez_compressed(fp,indices=indices,time=t[indices],q=q[indices],qd=qd[indices],qdd=qdd[indices],raw_ID=forces,coordinate_names=np.array(names))
        dr=dict(motion_id=row['motion_id'],role=row['role'],samples=len(indices),arrays=asset(fp),linear_peak_N=float(abs(forces[:,linear]).max()),rotation_peak_Nm=float(abs(forces[:,~linear]).max()),finite=True,
            linear_spike_alarm=bool(abs(forces[:,linear]).max()>=cfg['dynamics']['linear_spike_alarm_N']),force_eligible=False);dynamics.append(dr)
        records.append(write_new(dest/f'record_{index:03d}.json',dict(actor_id=actor,motion_id=row['motion_id'],role=row['role'],frames=len(t),states=row['states'],errors=asset(path),native_audit=na['audit'],history=history,jumps=jumps,dynamics=dr)))
        print(json.dumps(dict(event='audited',actor=actor,motion=row['motion_id'],frames=len(t),unresolved=int((ledger['solver_status']==0).sum()),ID_peak_N=dr['linear_peak_N'])),flush=True)
    data={k:np.concatenate([r[k] for r in parts]) for k in parts[0]};roles=np.array(roles);scopes={}
    for role in ROLES:
        mask=roles==role;scopes[role]=dict(all=summary(data,mask),domain={k:summary(data,mask&data[k]) for k in ('knee_below_140','knee_at_140','all_free_interior')},standing={side:summary(data,mask&data['standing_'+side]) for side in ('l','r')})
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'result.json',dict(actor_id=actor,version='v3',freeze=freeze,frames=len(roles),records=records,scopes=scopes,native_audits=native_rows,dynamics=dynamics,
        model_hashes_unchanged=True,input_hashes_unchanged=True,all_original_frames_retained=True,noncalibration_parameter_updates=0,causality_future_reads=0,**FLAGS))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','calibrate','solve','audit']);ap.add_argument('--actor',choices=DEV_ACTORS);args=ap.parse_args();os.chdir(OUT)
    assert OUT.stat().st_dev!=ROOT.stat().st_dev
    denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v2.json')),OUT/'denied.jsonl')
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('S6_external_output_only')
    sys.addaudithook(guard)
    if args.phase=='prepare':prepare()
    else:{'calibrate':calibrate_actor,'solve':solve,'audit':audit}[args.phase](args.actor)
    write_new(OUT/('completed_'+args.phase+('_'+args.actor.replace('/','__') if args.actor else '')+'.json'),dict(heldout_denied=denied))


if __name__=='__main__':main()
