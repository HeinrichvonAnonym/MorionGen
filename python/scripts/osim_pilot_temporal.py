"""Three preregistered causal groups; frozen models, external outputs only."""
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
from motiogen.evalkit.alignment.core.subtalar_experiment import load_experiment,boundary_groups,jitter_trace,signed_distribution
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from motiogen.evalkit.alignment.core.actor_projection import IDS,Projector
from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.projection_sources_temporal import FrozenCausalSource,current_batch

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_temporal_and_subtalar_final')
PRIOR=OUT.parent/'20261128_pilot_subtalar_and_task_domain'
CFG=ROOT/'config/evalkit_osim_alignment_v1'
CONFIG=CFG/'causal_temporal_pilot_v1.json'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')
GROUPS=('g1_locked_causal','g2_unlocked_causal','g3_unlocked_causal_neutral')


def prepare():
    config=read(asset(CONFIG));baseline=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    if baseline!=config['baseline']:raise ValueError('Unexpected baseline')
    prior=read(asset(PRIOR/'registration.json'));reg=copy.deepcopy(prior)
    import opensim,scipy
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if env!=read(prior['environment']):raise ValueError('Registered environment changed')
    previous=read(asset(ROOT/'develop_logs/notes/20261128_pilot_subtalar_and_task_domain.summary.json'))
    protected={r['path']:r for r in prior['protected_previous']}
    for r in read(previous['artifact_index'])['artifacts']:protected[r['path']]=r
    for r in (previous['artifact_index'],previous['final_git_audit'],asset(ROOT/'develop_logs/notes/20261128_pilot_subtalar_and_task_domain.summary.json'),
              asset(ROOT/'develop_logs/notes/20261128_pilot_subtalar_and_task_domain.md')):protected[r['path']]=r
    for r in protected.values():verify_asset(r)
    for row in reg['actors']:
        actor=row['actor_id'];parent=PRIOR/actor.replace('/','__')
        row['c9_groups']={variant:dict(freeze=read(asset(parent/('selected_'+variant+'.json'))),result=asset(parent/variant/'run/result.json')) for variant in prior['variants']}
        row['c9_dynamics_samples']=asset(parent/'dynamics_trajectory/result.json')
        row['c9_dynamics_grid']=asset(parent/'dynamics_grid/result.json')
        row['c9_temporal_control']=asset(parent/'dynamics_temporal_control/result.json')
    reg.update(schema='two-development-causal-temporal-final-v1',baseline=baseline,prior_registration=asset(PRIOR/'registration.json'),
        prior_summary=asset(ROOT/'develop_logs/notes/20261128_pilot_subtalar_and_task_domain.summary.json'),
        environment=write_new(OUT/'environment.json',env),temporal_protocol=asset(CONFIG),protected_previous=list(protected.values()),
        qualification=dict(A_qualified=False,inertia_verified=False,force_eligible=False),models_recalibrated=0,
        source_clock_policy='Current-frame copies only in solver; independent offline full-motion audits after all arrivals.',
        old_output_write_authorized=False,active_dashboard_changed=False)
    write_new(OUT/'registration.json',reg)
    write_new(OUT/'preregistration_receipt.json',dict(protocol=asset(CONFIG),registration=asset(OUT/'registration.json'),
        prior_assets_verified=len(protected),actor_motion_arrays_decoded_before_preregistration=0,
        note='Pre-registration preservation rehashes frozen prior outputs; no new fits or validation metrics inspected.'))


def context(actor,group):
    reg=read(asset(OUT/'registration.json'));protocol=read(reg['temporal_protocol']);row=next(r for r in reg['actors'] if r['actor_id']==actor)
    variant=protocol['groups'][group]['variant'];local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant]
    freeze=row['c9_groups'][variant]['freeze'];p=load_experiment(freeze,local,read(reg['model_contract']))
    return reg,row,p,freeze


def run(actor,group):
    reg,row,p,freeze=context(actor,group);dest=OUT/actor.replace('/','__')/group;dest.mkdir(parents=True,exist_ok=False)
    impl=dest/'implementation';impl.mkdir()
    for path in (Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/causal_projection.py',ROOT/'utils/motiogen/evalkit/alignment/projection_sources_temporal.py'):
        shutil.copyfile(path,impl/path.name)
    write_new(dest/'run_registration.json',dict(registration=asset(OUT/'registration.json'),protocol=reg['temporal_protocol'],freeze=freeze,
        implementation=[asset(f) for f in impl.iterdir()],candidates=1,maximum_iterations=120))
    source=FrozenCausalSource(asset(OUT/'registration.json'),actor,dest/'source_access.jsonl');source.enable_evaluation(row['v2_freeze'])
    cursors=[source.cursor(r['motion_id']) for r in source.actor['motions']]
    solver=CausalProjector(p,reg['temporal_protocol'],group);buffers={};start=time.time();frames=0
    for tick in range(max(c.count for c in cursors)):
        active,current=current_batch(cursors,tick);batch=solver.step([c.motion_id for c in active],current)
        for i,c in enumerate(active):
            if c.motion_id not in buffers:buffers[c.motion_id]={k:np.empty((c.count,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():buffers[c.motion_id][k][tick]=v[i]
        frames+=len(active)
        if tick%256==0:print(json.dumps(dict(event='causal_solve',actor=actor,group=group,tick=tick,completed_frames=frames,
            total_frames=sum(c.count for c in cursors),seconds=time.time()-start,warm_frames_current=int(batch['warm_start'].sum()))),flush=True)
    records=[]
    for index,cursor in enumerate(cursors):
        r,_=cursor.completed();directory=dest/f'record_{index:02d}';directory.mkdir();ledger=buffers[cursor.motion_id]
        ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names));path=directory/'states.npz';np.savez_compressed(path,**ledger)
        records.append(write_new(directory/'solve.json',dict(actor_id=actor,group=group,motion_id=cursor.motion_id,role=cursor.role,frames=cursor.count,
            states=asset(path),arrivals_in_order=cursor.arrivals==list(range(cursor.count)),warm_frames=int(ledger['warm_start'].sum()),
            fallback_frames=int((~ledger['warm_start']).sum()),iterations_max=int(ledger['solver_iterations'].max()),initializations=int(ledger['initializations'].sum()))))
    source.verify_inputs();verify_asset(reg['temporal_protocol'])
    for ref in p.freeze['immutable_assets']:verify_asset(ref)
    write_new(dest/'solve_result.json',dict(actor_id=actor,group=group,records=records,frames=frames,elapsed_seconds=time.time()-start,freeze=freeze,
        model_updates=0,all_frames_retained=True,candidates=1,causal_only=True))


def audit(actor,group):
    reg,row,p,freeze=context(actor,group);dest=OUT/actor.replace('/','__')/group;run=read(asset(dest/'solve_result.json'))
    directory=dest/'audit';directory.mkdir(exist_ok=False);source=FrozenCausalSource(asset(OUT/'registration.json'),actor,directory/'source_access.jsonl')
    source.enable_evaluation(row['v2_freeze']);native=NativeAudit(p,directory);oldp=Projector(row['v1_freeze'],read(reg['v1_registration']))
    locked=read(row['c9_groups']['subtalar_locked']['result']);baseline={read(r)['motion_id']:read(r) for r in locked['records']}
    pooled=[];roles=[];standing=[];qs=[];records=[];audits=[]
    for index,ref in enumerate(run['records']):
        solved=read(ref);r,v1=source.load(solved['motion_id']);verify_asset(solved['states'])
        with np.load(solved['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
        na=native.record(r,ledger);audits.append(dict(motion_id=solved['motion_id'],**na['audit']))
        data=measure(r,ledger,p,source.proxy);inc,exc=boundary_groups(ledger['q'],p.fk)
        below=np.all([ledger['q'][:,p.fk.index['knee_angle_'+s]]<np.deg2rad(140)-1e-8 for s in ('l','r')],axis=0)
        b=baseline[solved['motion_id']];verify_asset(b['states']);verify_asset(b['errors'])
        with np.load(b['states']['path'],allow_pickle=False) as z:
            assert np.array_equal(z['time'],ledger['time']);bq=z['q'];bn=z['coordinate_names'].tolist()
        with np.load(b['errors']['path'],allow_pickle=False) as z:binternal=~z['domain_bound_limited']
        fixed_below=np.all([bq[:,bn.index('knee_angle_'+s)]<np.deg2rad(140)-1e-8 for s in ('l','r')],axis=0)
        data.update(In_Domain=exc['In-Domain'],below_knee_upper=below,fixed_c9_locked_In_Domain=binternal,fixed_c9_locked_below_knee_upper=fixed_below)
        x=ledger['q'][:,[p.fk.index[n] for n in p.fk.free]];rot,pos=p.fk.forward(x)
        for side,label in [('l','L'),('r','R')]:
            j=IDS[label+'Foot'];delta=(pos['talus_'+side]-r['frames'][:,j,:3,3])*1000
            data[side+'_native_talus_error_mm']=np.where(r['position_valid'][:,j],np.linalg.norm(delta,axis=1),np.nan)
        path=directory/f'errors_{index:02d}.npz';np.savez_compressed(path,time=r['time'],**data)
        records.append(write_new(directory/f'record_{index:02d}.json',dict(motion_id=solved['motion_id'],role=solved['role'],frames=len(r['time']),states=solved['states'],errors=asset(path),
            jitter={s:jitter_trace(r['time'],np.degrees(ledger['q'][:,p.fk.index['subtalar_angle_'+s]]),ledger['solver_status']) for s in ('l','r')},native_audit=na['audit'])))
        pooled.append(data);roles.extend([solved['role']]*len(r['time']));qs.append(ledger['q'])
        standing.append(np.column_stack([(v1['q'][:,oldp.fk.index['knee_angle_'+s]]<=np.deg2rad(15))&(abs(v1['q'][:,oldp.fk.index['hip_flexion_'+s]])<=np.deg2rad(15)) for s in ('l','r')]))
        print(json.dumps(dict(event='audited',actor=actor,group=group,motion=solved['motion_id'],frames=len(r['time']))),flush=True)
    data={k:np.concatenate([r[k] for r in pooled]) for k in pooled[0]};q=np.concatenate(qs);roles=np.array(roles);standing=np.concatenate(standing);scopes={}
    for role in ('calibration','validation'):
        mask=roles==role;scopes[role]=dict(all=summary(data,mask),
            cohorts={k:summary(data,mask&data[k]) for k in ('In_Domain','below_knee_upper','fixed_c9_locked_In_Domain','fixed_c9_locked_below_knee_upper')},
            v1_near_standing={s:summary(data,mask&standing[:,i]) for i,s in enumerate(('l','r'))},
            subtalar={s:dict(distribution_deg=signed_distribution(np.degrees(q[mask,p.fk.index['subtalar_angle_'+s]])),
                lower_fraction=float(np.mean(abs(q[mask,p.fk.index['subtalar_angle_'+s]]+np.deg2rad(35))<=1e-8)),
                upper_fraction=float(np.mean(abs(q[mask,p.fk.index['subtalar_angle_'+s]]-np.deg2rad(35))<=1e-8))) for s in ('l','r')})
    source.verify_inputs();verify_asset(reg['temporal_protocol'])
    write_new(directory/'result.json',dict(actor_id=actor,group=group,frames=len(roles),records=records,scopes=scopes,native_audits=audits,
        all_frames_retained=True,model_updates=0,force_eligible=False,inertia_verified=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','run','audit']);ap.add_argument('--actor',choices=ACTORS);ap.add_argument('--group',choices=GROUPS);a=ap.parse_args()
    os.chdir(OUT);assert OUT.stat().st_dev!=ROOT.stat().st_dev
    denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v2.json')),OUT/'denied.jsonl')
    def write_guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0
        writing=(isinstance(mode,str) and any(s in mode for s in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('temporal_external_output_only')
    sys.addaudithook(write_guard)
    if a.phase=='prepare':prepare()
    elif a.phase=='run':run(a.actor,a.group)
    else:audit(a.actor,a.group)
    write_new(OUT/('completed_'+a.phase+('_'+a.actor.replace('/','__')+'_'+a.group if a.actor else '')+'.json'),dict(heldout_denied=denied))


if __name__=='__main__':main()
