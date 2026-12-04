"""Offline five-row paired diagnostics; no values flow back into solving."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.subtalar_experiment import load_experiment
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.core.actor_projection_v2 import summary
from motiogen.evalkit.alignment.core.temporal_audit import audit_history,movement_audit,lag_audit,grid_warning_occupancy
from motiogen.evalkit.alignment.projection_sources_temporal import FrozenCausalSource

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_temporal_and_subtalar_final')
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')
METHODS=('c9_locked','c9_unlocked','g1_locked_causal','g2_unlocked_causal','g3_unlocked_causal_neutral')


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def context(actor,method,reg):
    row=next(r for r in reg['actors'] if r['actor_id']==actor);cfg=read(reg['temporal_protocol'])
    variant=('subtalar_locked' if method=='c9_locked' else 'subtalar_unlocked_native_domain') if method.startswith('c9_') else cfg['groups'][method]['variant']
    local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant];freeze=row['c9_groups'][variant]['freeze']
    p=load_experiment(freeze,local,read(reg['model_contract']))
    if method.startswith('c9_'):result=read(row['c9_groups'][variant]['result'])
    else:result=read(asset(OUT/actor.replace('/','__')/method/'audit/result.json'))
    records={read(ref)['motion_id']:read(ref) for ref in result['records']}
    return row,p,result,records


def run(actor):
    reg=read(asset(OUT/'registration.json'));cfg=read(reg['temporal_protocol']);dest=OUT/actor.replace('/','__')/'diagnostics';dest.mkdir(exist_ok=False)
    row=next(r for r in reg['actors'] if r['actor_id']==actor);grid=read(row['c9_dynamics_grid']);curves=[]
    for curve in grid['curves']:
        a=arrays(curve['arrays']);gas=np.array([str(n).startswith(('gaslat','gasmed')) for n in a['muscles']]);assert gas.sum()==2
        curves.append(dict(side=curve['side'],knee_deg=curve['knee_deg'],ankle_deg=curve['ankle_deg'],warnings=np.any(abs(a['derivative_error_m'][:,gas])>1e-4,axis=(1,2))))
    samples={r['motion_id']:r for r in read(row['c9_dynamics_samples'])['records']}
    source=FrozenCausalSource(asset(OUT/'registration.json'),actor,dest/'source_access.jsonl');source.enable_evaluation(row['v2_freeze'])
    model_context={m:context(actor,m,reg) for m in METHODS};probes={m:NativeDynamicsProbe(c[1].freeze['model'],c[1].fk.names) for m,c in model_context.items()}
    # Uniform path operator: exact approved unlocked geometry at each method's
    # q. This avoids treating a structurally locked moment arm as measured zero.
    path_probe={m:NativeDynamicsProbe(model_context['c9_unlocked'][1].freeze['model'],model_context['c9_unlocked'][1].fk.names) for m in METHODS}
    records={m:[] for m in METHODS};baseline_arrays={m:[] for m in METHODS[:2]};roles=[]
    for index,motion in enumerate(source.actor['motions']):
        r,_=source.load(motion['motion_id']);old_unlocked=arrays(model_context['c9_unlocked'][3][motion['motion_id']]['states'])
        old_locked=arrays(model_context['c9_locked'][3][motion['motion_id']]['states']);bn=old_locked['coordinate_names'].tolist()
        old_errors=arrays(model_context['c9_locked'][3][motion['motion_id']]['errors']);fixed_in=~old_errors['domain_bound_limited']
        fixed_below=np.all([old_locked['q'][:,bn.index('knee_angle_'+s)]<np.deg2rad(140)-1e-8 for s in ('l','r')],axis=0)
        sample=samples[motion['motion_id']];sample_data=arrays(sample['arrays']);indices=sample_data['indices'];roles.extend([motion['role']]*len(r['time']))
        for method in METHODS:
            _,p,_,entries=model_context[method];record=entries[motion['motion_id']];ledger=arrays(record['states']);time=ledger['time'];q=ledger['q'];names=ledger['coordinate_names'].tolist()
            if not np.array_equal(time,r['time']):raise ValueError('Unpaired clock')
            if method.startswith('c9_'):
                a=arrays(record['errors']);a.update(In_Domain=~a['domain_bound_limited'],below_knee_upper=np.all([q[:,names.index('knee_angle_'+s)]<np.deg2rad(140)-1e-8 for s in ('l','r')],axis=0),
                    fixed_c9_locked_In_Domain=fixed_in,fixed_c9_locked_below_knee_upper=fixed_below);baseline_arrays[method].append(a)
            history=None if method.startswith('c9_') else audit_history(ledger,cfg)
            movement=movement_audit(ledger,r,old_unlocked);lag=lag_audit(ledger,r,cfg['audit']['lag'])
            occupancy=grid_warning_occupancy(q,names,curves,cfg['audit']['local_warning_support'])
            qd=np.gradient(q,time,axis=0);qdd=np.gradient(qd,time,axis=0);forces=[];static=[];derivatives=[]
            for idx in indices:
                forces.append(probes[method].inverse_dynamics(q[idx],qd[idx],qdd[idx]));static.append(probes[method].inverse_dynamics(q[idx]))
                derivatives.append(np.concatenate([path_probe[method].derivative_error(q[idx],side,1e-4) for side in ('l','r')]))
            forces=np.array(forces);static=np.array(static);derivatives=np.array(derivatives)
            if not all(np.isfinite(v).all() for v in (forces,static,derivatives)):raise ValueError('Nonfinite native numerical audit')
            linear=np.array([n in ('pelvis_tx','pelvis_ty','pelvis_tz') for n in names]);peak=np.unravel_index(np.argmax(abs(forces)),forces.shape)
            target=dest/method;target.mkdir(exist_ok=True);path=target/f'record_{index:02d}.npz'
            np.savez_compressed(path,indices=indices,time=time[indices],q=q[indices],qd=qd[indices],qdd=qdd[indices],raw_ID=forces,static_ID=static,derivative_errors_m=derivatives,coordinate_names=np.array(names))
            # The original output is a numerical control, not a second fit.
            reproduction=None
            if method=='c9_unlocked':
                reproduction=float(abs(forces-sample_data['raw_derivative_ID']).max())
                if reproduction>1e-7:raise ValueError('Original native ID not reproduced')
            if method=='c9_locked':
                original=next(x for x in read(row['c9_temporal_control'])['records'] if x['motion_id']==motion['motion_id']);paired=arrays(original['arrays'])
                if not np.array_equal(indices,paired['indices']):raise ValueError('Original locked sampling mismatch')
                reproduction=float(abs(forces-paired['locked_raw_ID']).max())
                if reproduction>1e-7:raise ValueError('Original locked native ID not reproduced')
            record_ref=write_new(target/f'record_{index:02d}.json',dict(actor_id=actor,method=method,motion_id=motion['motion_id'],role=motion['role'],frames=len(time),
                states=record['states'],sample_arrays=asset(path),sample_count=len(indices),sampled_unresolved=int((ledger['solver_status'][indices]==0).sum()),
                history=history,movement=movement,lag=lag,warning_grid_occupancy=occupancy,
                native_path_warning_samples=int((np.max(abs(derivatives),axis=(1,2))>1e-4).sum()),native_path_max_derivative_error_m=float(abs(derivatives).max()),
                ID_linear_peak_N=float(abs(forces[:,linear]).max()),ID_rotation_peak_Nm=float(abs(forces[:,~linear]).max()),
                ID_static_peak=float(abs(static).max()),peak_ID=dict(frame=int(indices[peak[0]]),coordinate=names[peak[1]],value=float(forces[peak])),
                c9_native_ID_reproduction_max_abs=reproduction,all_native_outputs_finite=True,force_eligible=False,inertia_verified=False))
            records[method].append(record_ref)
        print(json.dumps(dict(event='paired_diagnostics',actor=actor,motion=motion['motion_id'],original_frames=len(r['time']),methods=5)),flush=True)
    roles=np.array(roles);baselines={}
    for method,parts in baseline_arrays.items():
        a={k:np.concatenate([r[k] for r in parts]) for k in parts[0]};original=model_context[method][2]
        baselines[method]={role:dict(all=original['scopes'][role]['all'],v1_near_standing=original['scopes'][role]['v1_near_standing'],subtalar=original['scopes'][role]['subtalar'],
            cohorts={k:summary(a,(roles==role)&a[k]) for k in ('In_Domain','below_knee_upper','fixed_c9_locked_In_Domain','fixed_c9_locked_below_knee_upper')}) for role in ('calibration','validation')}
    source.verify_inputs();verify_asset(reg['temporal_protocol'])
    write_new(dest/'result.json',dict(actor_id=actor,records=records,baseline_scopes=baselines,all_samples_paired_to_c9=True,
        temporal_solver_received_diagnostics=False,source_heldout_reads=0,force_eligible=False,inertia_verified=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--actor',choices=ACTORS,required=True);args=ap.parse_args();os.chdir(OUT)
    install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'diagnostics_denied.jsonl')
    run(args.actor)


if __name__=='__main__':main()
