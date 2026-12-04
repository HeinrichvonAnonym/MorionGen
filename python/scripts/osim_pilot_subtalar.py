"""Registered locked/unlocked experiment; all numerical products external."""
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
from motiogen.evalkit.alignment.core._io import read,write_new,asset,verify_asset
from motiogen.evalkit.alignment.core.actor_projection import IDS,Projector
from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.subtalar_experiment import VARIANTS,GROUPS,SUBTALAR,experiment_contract,freeze_variant,load_experiment,boundary_groups,jitter_trace,signed_distribution
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2,arrays

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')
V2=OUT.parent/'20261128_dev_actor_projection_pilot_v2'
CFG=ROOT/'config/evalkit_osim_alignment_v1'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')
BASELINE='32f5e7cd2cdc43631e3c188b0c3297f81cbde4c0'


def prepare():
    if subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=BASELINE:raise ValueError('Unexpected baseline')
    reg=copy.deepcopy(read(asset(V2/'registration_v2.json')))
    import opensim,scipy
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if env!=read(reg['environment']):raise ValueError('Registered environment changed')
    envref=write_new(OUT/'environment.json',env);base=read(reg['model_contract'])
    cref=write_new(CFG/'rajagopal_subtalar_experiment_v1.json',experiment_contract(base,True))
    protected={v['path']:v for v in reg['protected_v1_assets']}
    previous=read(asset(ROOT/'develop_logs/notes/20261128_dev_actor_projection_pilot_v2.summary.json'))
    for ref in read(previous['artifact_index'])['artifacts']:verify_asset(ref);protected[ref['path']]=ref
    for filename in ('a_to_k_skeleton_contract_v1.json','a_to_k_skeleton_contract_v2.json','k_actor_registry_v1.json','k_actor_registry_v2.json','dashboard_closure_v1.json'):
        r=asset(CFG/filename);protected[r['path']]=r
    for filename in ('utils/motiogen/evalkit/alignment/dashboard.html','utils/motiogen/evalkit/alignment/dashboard_closure.py','python/tests/test_alignment_dashboard_refresh.cjs'):
        r=asset(ROOT/filename);protected[r['path']]=r
    for actor in reg['actors']:
        aid=actor['actor_id'];old=V2/aid.replace('/','__')
        actor['v2_freeze']=read(asset(old/'selected_freeze_v2.json'))
        actor['v2_audit']=asset(old/'audit_v2/result.json')
        actor['v2_solve']=asset(old/'solve_v2/result.json')
    reg.update(schema='subtalar-two-development-experiment-v1',baseline=BASELINE,environment=envref,
        variants={VARIANTS[0]:reg['model_contract'],VARIANTS[1]:cref},protected_previous=list(protected.values()),
        prior_v2_summary=asset(ROOT/'develop_logs/notes/20261128_dev_actor_projection_pilot_v2.summary.json'),
        public_frame_policy='Copy v2 all non-foot frames; restore both v1 foot frames; identical in both variants.',
        calibration='Inherit only the same registered two-motion calibration constants; no new parameter fit or validation-driven tuning.',
        boundary_categories=dict(exclusive_priority=list(GROUPS),inclusive_lower_groups_also_reported=True,tolerance_native=1e-8),
        subtalar_jitter=dict(adjacent_step_deg=5.,spectral_cutoff_Hz=10.,high_frequency_power_fraction=.1,
            basis='Preregistered engineering warning thresholds; not validated physiological cutoffs. No trajectory smoothing or frame deletion.'),
        dynamics_protocol=dict(grid_degrees=[-35,35,.25],ankle_background_degrees=[-25,0,25],knee_background_degrees=[0,60,120],
            actual_samples_per_motion=17,include_subtalar_extrema_and_largest_steps=True,
            finite_difference_rad=1e-4,length_derivative_tolerance_m=1e-4,
            adjacent_length_jump_m=.001,adjacent_moment_arm_jump_m=.005,
            warning_basis='Engineering continuity probes, not anatomical limits; suspicious cells require nested half-step diagnostics.',
            inverse_dynamics='No external loads or muscle/actuator forces; gravity retained. Native residual generalized forces, not validated human joint torques.',
            qualifications=dict(inertia_verified=False,force_eligible=False)),
        new_target_readiness_published=False,active_dashboard_changed=False,heldout_actor_payloads=0)
    regref=write_new(OUT/'registration.json',reg)
    for actor in reg['actors']:
        for variant,contract in reg['variants'].items():
            parent=OUT/actor['actor_id'].replace('/','__');parent.mkdir(exist_ok=True)
            freeze=freeze_variant(parent/variant,actor['actor_id'],actor['v1_freeze'],actor['v2_freeze'],regref,contract,variant)
            write_new(parent/('selected_'+variant+'.json'),freeze)
    write_new(OUT/'prepared.json',dict(registration=regref,actor_count=2,variants=list(VARIANTS)))


def run(actor,variant):
    regref=asset(OUT/'registration.json');reg=read(regref);row=next(r for r in reg['actors'] if r['actor_id']==actor)
    parent=OUT/actor.replace('/','__');freeze=read(asset(parent/('selected_'+variant+'.json')))
    local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant]
    p=load_experiment(freeze,local,read(reg['model_contract']));dest=parent/variant/'run';dest.mkdir(exist_ok=False)
    source=FrozenPilotSourceV2(regref,actor,dest/'access.jsonl');source.enable_evaluation(row['v2_freeze'])
    na=NativeAudit(p,dest);impl=dest/'implementation';impl.mkdir()
    files=[Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/subtalar_experiment.py',ROOT/'utils/motiogen/evalkit/alignment/core/actor_projection_v2.py']
    for f in files:shutil.copyfile(f,impl/f.name)
    write_new(dest/'run_registration.json',dict(registration=regref,freeze=freeze,implementation=[asset(f) for f in impl.iterdir()]))
    oldp=Projector(row['v1_freeze'],read(reg['v1_registration']));pooled=[];roles=[];standing=[];records=[];audits=[];qs=[]
    for index,m in enumerate(source.actor['motions']):
        r,v1=source.load(m['motion_id']);n=len(r['time']);chunks=[];started=time.time()
        for lo in range(0,n,reg['solver']['batch_frames']):
            hi=min(n,lo+reg['solver']['batch_frames']);part={k:v[lo:hi] if isinstance(v,np.ndarray) and len(v)==n else v for k,v in r.items()}
            chunks.append(p.solve_checkpoints(part)[120])
            if lo%4096==0:print(json.dumps(dict(event='solve',actor=actor,variant=variant,motion=m['motion_id'],frames=hi,total=n,seconds=time.time()-started)),flush=True)
        ledger={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]};ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names))
        directory=dest/f'record_{index:02d}';directory.mkdir();path=directory/'states.npz';np.savez_compressed(path,**ledger);state_ref=asset(path)
        native=na.record(r,ledger);audits.append(dict(motion=m['motion_id'],**native['audit']))
        measured=measure(r,ledger,p,source.proxy)
        incl,excl=boundary_groups(ledger['q'],p.fk)
        measured.update({'group_'+k:v for k,v in excl.items()});measured.update({'inclusive_'+k:v for k,v in incl.items()})
        x=ledger['q'][:,[p.fk.index[k] for k in p.fk.free]];rot,pos=p.fk.forward(x)
        for side,label in [('l','L'),('r','R')]:
            j=IDS[label+'Foot'];delta=(pos['talus_'+side]-r['frames'][:,j,:3,3])*1000;ok=r['position_valid'][:,j]
            measured[side+'_native_talus_error_mm']=np.where(ok,np.linalg.norm(delta,axis=1),np.nan)
            measured[side+'_public_ankle_vs_native_talus_mm']=np.linalg.norm(ledger['target_transforms'][:,j,:3,3]-pos['talus_'+side],axis=1)*1000
        path=directory/'errors.npz';np.savez_compressed(path,time=r['time'],**measured)
        jitter={side:jitter_trace(r['time'],np.degrees(ledger['q'][:,p.fk.index['subtalar_angle_'+side]]),ledger['solver_status']) for side in ('l','r')}
        records.append(write_new(directory/'result.json',dict(actor_id=actor,variant=variant,motion_id=m['motion_id'],role=m['role'],frames=n,
            states=state_ref,errors=asset(path),native_audit=native['audit'],jitter=jitter,elapsed_seconds=time.time()-started)))
        pooled.append(measured);roles.extend([m['role']]*n);qs.append(ledger['q'])
        standing.append(np.column_stack([(v1['q'][:,oldp.fk.index['knee_angle_'+s]]<=np.deg2rad(15))&(abs(v1['q'][:,oldp.fk.index['hip_flexion_'+s]])<=np.deg2rad(15)) for s in ('l','r')]))
        print(json.dumps(dict(event='record_done',actor=actor,variant=variant,motion=m['motion_id'],frames=n,seconds=time.time()-started)),flush=True)
    data={k:np.concatenate([v[k] for v in pooled]) for k in pooled[0]};roles=np.array(roles);standing=np.concatenate(standing);q=np.concatenate(qs);scopes={}
    for role in ('calibration','validation'):
        mask=roles==role
        scopes[role]=dict(all=summary(data,mask),exclusive={k:summary(data,mask&data['group_'+k]) for k in GROUPS},
            inclusive={k:summary(data,mask&data['inclusive_'+k]) for k in incl},
            v1_near_standing={s:summary(data,mask&standing[:,j]) for j,s in enumerate(('l','r'))},
            subtalar={s:dict(distribution_deg=signed_distribution(np.degrees(q[mask,p.fk.index['subtalar_angle_'+s]])),
                lower_boundary_fraction=float(np.mean(abs(q[mask,p.fk.index['subtalar_angle_'+s]]+np.deg2rad(35))<=1e-8)),
                upper_boundary_fraction=float(np.mean(abs(q[mask,p.fk.index['subtalar_angle_'+s]]-np.deg2rad(35))<=1e-8))) for s in ('l','r')})
    source.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'result.json',dict(actor_id=actor,variant=variant,freeze=freeze,records=records,scopes=scopes,
        frames=len(roles),native_audits=audits,boundary_coordinate_names=p.fk.free,parameters_updated=0,all_frames_retained=True,
        inertia_verified=False,force_eligible=False,A_qualified=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','run']);ap.add_argument('--actor',choices=ACTORS);ap.add_argument('--variant',choices=VARIANTS);a=ap.parse_args()
    os.chdir(OUT)
    assert OUT.stat().st_dev!=ROOT.stat().st_dev
    denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v2.json')),OUT/'denied.jsonl')
    allowed_config=CFG/'rajagopal_subtalar_experiment_v1.json'
    def write_seal(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not path.is_relative_to(OUT) and not (a.phase=='prepare' and path==allowed_config):raise PermissionError('external_outputs_only: '+str(path))
    sys.addaudithook(write_seal)
    if a.phase=='prepare':prepare()
    else:run(a.actor,a.variant)
    for ref in read(asset(OUT/'registration.json'))['protected_previous']:verify_asset(ref)
    write_new(OUT/('completed_'+a.phase+('_'+a.actor.replace('/','__')+'_'+a.variant if a.actor else '')+'.json'),dict(denied=denied,previous_unchanged=True))


if __name__=='__main__':main()
