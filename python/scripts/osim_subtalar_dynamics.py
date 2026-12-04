"""Preregistered native path/ID diagnostics; no dynamics qualification."""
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
from motiogen.evalkit.alignment.core.subtalar_experiment import VARIANTS,load_experiment
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe,continuity_metrics
from motiogen.evalkit.alignment.core.actor_projection import IDS
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2
from scipy.spatial.transform import Rotation

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')


def prepare():
    reg=read(asset(OUT/'registration.json'))
    write_new(OUT/'dynamics_registration.json',dict(protocol=reg['dynamics_protocol'],
        numerical_gates=dict(max_mass_condition=1e12,max_relative_mass_asymmetry=1e-10,
            max_generalized_force_warning_native_units=1e6,max_equal_topology_path_point_step_m=.01),
        refinement=dict(subdivisions=[2,4,8,16],max_cells_per_background=100,
            note='All suspect intervals retained; excess cells remain unresolved. No threshold adjusted after results.'),
        reverse_sweep_length_tolerance_m=1e-4,
        actual_sample_selection='17 evenly spaced inclusive endpoints per motion plus each subtalar min/max and both endpoints of its largest adjacent step.',
        derivative_policy='Raw native-clock central differences (one-sided endpoints); no smoothing; static and raw-derivative ID reported separately.',
        inverse_dynamics_limit='Residual mobility forces ignoring constraint reactions; 39 full native speeds, including dependent coordinates. Not constrained human joint torques.',
        path_limit='Finite sampled native muscle paths and wrapping topology; no exhaustive mesh-intersection or anatomical safety proof.',
        inertia_verified=False,force_eligible=False))


def load(actor,variant):
    r=read(asset(OUT/'registration.json'));f=read(asset(OUT/actor.replace('/','__')/('selected_'+variant+'.json')))
    local=copy.deepcopy(r);local['model_contract']=r['variants'][variant]
    p=load_experiment(f,local,read(r['model_contract']))
    return p,NativeDynamicsProbe(p.freeze['model'],p.fk.names)


def packed_mass(m):
    return {k:v for k,v in m.items() if k not in ('matrix','gravity_residual')}


def grid(actor):
    registration=read(asset(OUT/'dynamics_registration.json'));protocol=registration['protocol']
    p,probe=load(actor,VARIANTS[1]);_,locked=load(actor,VARIANTS[0])
    dest=OUT/actor.replace('/','__')/'dynamics_grid';dest.mkdir(exist_ok=False)
    fk=p.fk;x0=np.array([fk.defaults[fk.index[n]] for n in fk.free]);q0=fk.full_coordinates(x0[None])[0]
    unlocked_m=probe.mass_probe(q0);locked_m=locked.mass_probe(q0)
    equivalence=dict(gravity_max_abs=float(abs(unlocked_m['gravity_residual']-locked_m['gravity_residual']).max()),
        mass_max_abs=float(abs(unlocked_m['matrix']-locked_m['matrix']).max()))
    angles=np.arange(-35,35+.125,.25);rows=[];mass_rows=[]
    for side in ('l','r'):
        for knee in protocol['knee_background_degrees']:
            for ankle in protocol['ankle_background_degrees']:
                x=np.tile(x0,(len(angles),1));x[:,fk.fi['subtalar_angle_'+side]]=np.deg2rad(angles)
                x[:,fk.fi['knee_angle_'+side]]=np.deg2rad(knee);x[:,fk.fi['ankle_angle_'+side]]=np.deg2rad(ankle)
                q=fk.full_coordinates(x);L=[];R=[];D=[];counts=[];forces=[];point_steps=[];last=None
                for i,qi in enumerate(q):
                    g=probe.geometry(qi,side);L.append(g['length_m']);R.append(g['moment_arm_m']);counts.append(g['path_point_counts'])
                    if last is not None:
                        steps=[float(np.max(np.linalg.norm(a-b,axis=1))) for a,b in zip(last,g['path_points']) if a.shape==b.shape]
                        point_steps.append(max(steps,default=0.))
                    last=g['path_points'];D.append(probe.derivative_error(qi,side,protocol['finite_difference_rad']))
                    forces.append(probe.inverse_dynamics(qi))
                L=np.array(L);R=np.array(R);D=np.array(D);forces=np.array(forces);counts=np.array(counts)
                reverse=np.array([probe.lengths(qi,g['names']) for qi in q[::-1]])[::-1]
                metrics=continuity_metrics(L,R,D,protocol);suspects=metrics['suspect_intervals'];refinements=[]
                for i in suspects[:registration['refinement']['max_cells_per_background']]:
                    levels=[]
                    for n in registration['refinement']['subdivisions']:
                        xx=np.repeat(x[i:i+1],n+1,axis=0);xx[:,fk.fi['subtalar_angle_'+side]]=np.linspace(x[i,fk.fi['subtalar_angle_'+side]],x[i+1,fk.fi['subtalar_angle_'+side]],n+1)
                        gg=[probe.geometry(qq,side,False) for qq in fk.full_coordinates(xx)]
                        ll=np.array([v['length_m'] for v in gg]);rr=np.array([v['moment_arm_m'] for v in gg])
                        levels.append(dict(subdivisions=n,length_max_step_m=float(abs(np.diff(ll,axis=0)).max()),moment_arm_max_step_m=float(abs(np.diff(rr,axis=0)).max())))
                    refinements.append(dict(interval=i,angle_degrees=angles[i:i+2].tolist(),levels=levels,
                        remains_over_threshold=levels[-1]['length_max_step_m']>protocol['adjacent_length_jump_m'] or levels[-1]['moment_arm_max_step_m']>protocol['adjacent_moment_arm_jump_m']))
                identifier=f'{side}_knee{knee}_ankle{ankle}'
                path=dest/(identifier+'.npz');np.savez_compressed(path,angles_deg=angles,q=q,length_m=L,moment_arm_m=R,derivative_error_m=D,
                    path_point_counts=counts,path_point_step_m=point_steps,reverse_length_m=reverse,static_ID=forces,muscles=np.array(g['names']),coordinate_names=np.array(fk.names))
                row=dict(side=side,knee_deg=knee,ankle_deg=ankle,grid_points=len(q),muscles=g['names'],arrays=asset(path),**metrics,
                    reverse_sweep_max_difference_m=float(abs(reverse-L).max()),path_topology_transition_cells=int(np.any(np.diff(counts,axis=0)!=0,axis=1).sum()),
                    equal_topology_point_max_step_m=max(point_steps),static_ID_finite=bool(np.isfinite(forces).all()),static_ID_max_abs=float(abs(forces).max()),
                    refinements=refinements,unrefined_suspect_cells=max(0,len(suspects)-len(refinements)))
                rows.append(row)
                for i in (0,len(angles)//2,len(angles)-1):
                    m=probe.mass_probe(q[i]);mp=dest/(identifier+f'_mass_{i}.npz');np.savez_compressed(mp,matrix=m['matrix'],gravity_residual=m['gravity_residual'])
                    mass_rows.append(dict(side=side,knee_deg=knee,ankle_deg=ankle,subtalar_deg=float(angles[i]),arrays=asset(mp),**packed_mass(m)))
                print(json.dumps(dict(actor=actor,grid=identifier,suspect_cells=len(suspects),finite=row['finite'],static_ID_finite=row['static_ID_finite'])),flush=True)
    gates=registration['numerical_gates']
    write_new(dest/'result.json',dict(actor_id=actor,registration=asset(OUT/'dynamics_registration.json'),model=p.freeze['model'],curves=rows,mass=mass_rows,
        locked_unlocked_zero_equivalence=equivalence,disabled_force_components=probe.disabled,
        native_numerical_finite=all(r['finite'] and r['length_positive'] and r['static_ID_finite'] for r in rows),
        mass_numeric_gate=all(r['condition']<=gates['max_mass_condition'] and r['relative_symmetry_error']<=gates['max_relative_mass_asymmetry'] and r['min_symmetric_eigenvalue']>0 for r in mass_rows),
        path_jump_gate=all(not r['unrefined_suspect_cells'] and not any(v['remains_over_threshold'] for v in r['refinements']) for r in rows),
        derivative_warnings=sum(r['derivative_warning_samples'] for r in rows),
        inertia_verified=False,force_eligible=False,mesh_collision_absence_proved=False))


def trajectory(actor):
    p,probe=load(actor,VARIANTS[1]);parent=OUT/actor.replace('/','__');run=read(asset(parent/VARIANTS[1]/'run/result.json'))
    dest=parent/'dynamics_trajectory';dest.mkdir(exist_ok=False);rows=[]
    for i,ref in enumerate(run['records']):
        record=read(ref);verify_asset(record['states'])
        with np.load(record['states']['path'],allow_pickle=False) as f:q=f['q'];t=f['time'];status=f['solver_status']
        selected=set(np.linspace(0,len(q)-1,17).astype(int).tolist())
        for side in ('l','r'):
            a=q[:,p.fk.index['subtalar_angle_'+side]];j=int(np.argmax(abs(np.diff(a))))
            selected.update((int(np.argmin(a)),int(np.argmax(a)),j,j+1))
        selected=np.array(sorted(selected));qd=np.gradient(q,t,axis=0);qdd=np.gradient(qd,t,axis=0)
        static=[];dynamic=[];length=[];arms=[];derivatives=[];names=None
        for idx in selected:
            static.append(probe.inverse_dynamics(q[idx]));dynamic.append(probe.inverse_dynamics(q[idx],qd[idx],qdd[idx]));gg=[]
            for side in ('l','r'):gg.append(probe.geometry(q[idx],side))
            length.append(np.concatenate([g['length_m'] for g in gg]));arms.append(np.concatenate([g['moment_arm_m'] for g in gg]));names=[n for g in gg for n in g['names']]
            derivatives.append(np.concatenate([probe.derivative_error(q[idx],s) for s in ('l','r')]))
        static=np.array(static);dynamic=np.array(dynamic);length=np.array(length);arms=np.array(arms);derivatives=np.array(derivatives)
        path=dest/f'record_{i:02d}.npz';np.savez_compressed(path,indices=selected,time=t[selected],q=q[selected],qd=qd[selected],qdd=qdd[selected],status=status[selected],
            static_ID=static,raw_derivative_ID=dynamic,length_m=length,moment_arm_m=arms,derivative_error_m=derivatives,muscles=np.array(names),coordinate_names=np.array(p.fk.names))
        largest=np.unravel_index(np.argmax(abs(dynamic)),dynamic.shape)
        row=dict(motion_id=record['motion_id'],role=record['role'],original_frames=len(q),samples=len(selected),indices=selected.tolist(),arrays=asset(path),
            sampled_unresolved=int((status[selected]==0).sum()),native_readback=record['native_audit'],
            finite=bool(all(np.isfinite(v).all() for v in (static,dynamic,length,arms,derivatives))),length_positive=bool((length>0).all()),
            static_ID_max_abs=float(abs(static).max()),raw_derivative_ID_max_abs=float(abs(dynamic).max()),
            peak_raw_ID=dict(frame=int(selected[largest[0]]),coordinate=p.fk.names[largest[1]],value=float(dynamic[largest])),
            derivative_warning_samples=int((np.max(abs(derivatives),axis=(1,2))>1e-4).sum()),
            max_speed_native=float(abs(qd[selected]).max()),max_acceleration_native=float(abs(qdd[selected]).max()))
        rows.append(row);print(json.dumps(dict(actor=actor,motion=record['motion_id'],samples=len(selected),finite=row['finite'])),flush=True)
    write_new(dest/'result.json',dict(actor_id=actor,records=rows,model=p.freeze['model'],registration=asset(OUT/'dynamics_registration.json'),
        all_sampled_native_finite=all(r['finite'] and r['length_positive'] for r in rows),inertia_verified=False,force_eligible=False,
        note='Raw q derivatives can be large where independent-frame fits jump. Finite ID is not a physiological force or inertia certificate.'))


def derivative_followup(actor):
    """Diagnose existing warnings without changing the registered pass gates."""
    p,probe=load(actor,VARIANTS[1]);_,locked=load(actor,VARIANTS[0]);parent=OUT/actor.replace('/','__')
    original=read(asset(parent/'dynamics_grid/result.json'));dest=parent/'dynamics_derivative_followup';dest.mkdir(exist_ok=False)
    steps=[1e-2,1e-3,1e-4,1e-5,1e-6]
    write_new(dest/'registration.json',dict(selection='Worst discrepancy in each of the 18 registered grid curves, plus neutral q; no new acceptance threshold.',
        finite_difference_rad=steps,repeat_lengths=10,original_warning_threshold_m=1e-4,thresholds_unchanged=True))
    rows=[]
    for curve in original['curves']:
        with np.load(curve['arrays']['path'],allow_pickle=False) as z:
            D=z['derivative_error_m'];index=np.unravel_index(np.argmax(abs(D)),D.shape);q=z['q'][index[0]];theta=float(z['angles_deg'][index[0]])
        side=curve['side'];g=probe.geometry(q,side,False);mi=index[1];ci=index[2]
        repeated=np.array([probe.lengths(q,g['names']) for _ in range(10)])
        rows.append(dict(side=side,knee_deg=curve['knee_deg'],ankle_deg=curve['ankle_deg'],subtalar_deg=theta,muscle=g['names'][mi],
            coordinate=('subtalar','ankle')[ci],native_moment_arm_m=float(g['moment_arm_m'][mi,ci]),
            length_repeat_peak_to_peak_m=float(np.ptp(repeated,axis=0).max()),
            derivative_errors_m={str(h):float(probe.derivative_error(q,side,h)[mi,ci]) for h in steps}))
    x0=np.array([p.fk.defaults[p.fk.index[n]] for n in p.fk.free]);q=p.fk.full_coordinates(x0[None])[0];neutral=[]
    for side in ('l','r'):
        a=probe.geometry(q,side,False);b=locked.geometry(q,side,False)
        neutral.append(dict(side=side,length_max_difference_m=float(abs(a['length_m']-b['length_m']).max()),
            ankle_moment_arm_max_difference_m=float(abs(a['moment_arm_m'][:,1]-b['moment_arm_m'][:,1]).max()),
            unlocked_ankle_derivative_errors_m=probe.derivative_error(q,side)[:,1].tolist(),
            locked_ankle_derivative_errors_m=locked.derivative_error(q,side)[:,1].tolist(),muscles=a['names']))
    write_new(dest/'result.json',dict(actor_id=actor,rows=rows,neutral_locked_unlocked=neutral,warning_gate_not_overridden=True))


def temporal_control(actor):
    """Same sample indices for locked ID; compare angular jumps to frozen A."""
    parent=OUT/actor.replace('/','__');dest=parent/'dynamics_temporal_control';dest.mkdir(exist_ok=False)
    write_new(dest/'registration.json',dict(selection='Exactly the existing unlocked dynamics sample indices; no resampling or new fitting.',
        jump_threshold_deg=5,source_readout='Observed world foot rotation; sparse proximal SO3 is not fabricated.',
        force_units='pelvis_tx/ty/tz: N; all rotational mobilities: N m; maxima separated.',inertia_verified=False,force_eligible=False))
    p,probe=load(actor,VARIANTS[0]);u,unlocked_probe=load(actor,VARIANTS[1]);reg=read(asset(OUT/'registration.json'))
    source=FrozenPilotSourceV2(asset(OUT/'registration.json'),actor,dest/'source_access.jsonl')
    source.enable_evaluation(next(r['v2_freeze'] for r in reg['actors'] if r['actor_id']==actor))
    unlocked=read(asset(parent/VARIANTS[1]/'run/result.json'));locked=read(asset(parent/VARIANTS[0]/'run/result.json'))
    locked={read(r)['motion_id']:read(r) for r in locked['records']};samples=read(asset(parent/'dynamics_trajectory/result.json'))['records'];rows=[]
    linear=np.array([n in ('pelvis_tx','pelvis_ty','pelvis_tz') for n in p.fk.names])
    def force_summary(F):return dict(linear_max_N=float(abs(F[:,linear]).max()),rotational_max_Nm=float(abs(F[:,~linear]).max()))
    for i,(ref,sample) in enumerate(zip(unlocked['records'],samples)):
        rr=read(ref);assert rr['motion_id']==sample['motion_id'];r,_=source.load(rr['motion_id'])
        verify_asset(rr['states']);verify_asset(locked[rr['motion_id']]['states']);verify_asset(sample['arrays'])
        with np.load(rr['states']['path'],allow_pickle=False) as z:uq=z['q'];T=z['target_transforms'];t=z['time']
        with np.load(locked[rr['motion_id']]['states']['path'],allow_pickle=False) as z:q=z['q'];assert np.array_equal(t,z['time'])
        with np.load(sample['arrays']['path'],allow_pickle=False) as z:indices=z['indices'];unlocked_ID=z['raw_derivative_ID'];unlocked_static=z['static_ID']
        qd=np.gradient(q,t,axis=0);qdd=np.gradient(qd,t,axis=0);control=np.array([probe.inverse_dynamics(q[j],qd[j],qdd[j]) for j in indices])
        static=np.array([probe.inverse_dynamics(q[j]) for j in indices]);assert np.isfinite(control).all()
        jumps={}
        for side,label in [('l','L'),('r','R')]:
            foot=IDS[label+'Foot'];j=abs(np.diff(np.degrees(uq[:,u.fk.index['subtalar_angle_'+side]])))>5
            good=r['rotation_valid'][:-1,foot]&r['rotation_valid'][1:,foot]
            A=r['frames'][:,foot,:3,:3];K=T[:,foot,:3,:3]
            # Invalid source orientations are never passed into SO3 decoding.
            astep=np.full(len(j),np.nan);astep[good]=np.degrees(Rotation.from_matrix(A[:-1][good].transpose(0,2,1)@A[1:][good]).magnitude())
            kstep=np.degrees(Rotation.from_matrix(K[:-1].transpose(0,2,1)@K[1:]).magnitude())
            jumps[side]=dict(adjacent_pairs=len(j),jump_pairs=int(j.sum()),source_observed_jump_pairs=int((j&good).sum()),
                source_foot_step_deg=distribution(astep[j]),target_foot_step_deg=distribution(kstep[j]),
                source_foot_all_step_deg=distribution(astep),target_foot_all_step_deg=distribution(kstep))
        peak=int(indices[np.unravel_index(np.argmax(abs(unlocked_ID)),unlocked_ID.shape)[0]])
        path=dest/f'record_{i:02d}.npz';np.savez_compressed(path,indices=indices,time=t[indices],locked_raw_ID=control,unlocked_raw_ID=unlocked_ID,
            locked_static_ID=static,unlocked_static_ID=unlocked_static,coordinate_names=np.array(p.fk.names))
        rows.append(dict(motion_id=rr['motion_id'],role=rr['role'],frames=len(q),samples=len(indices),arrays=asset(path),jumps=jumps,
            locked_raw_ID=force_summary(control),unlocked_raw_ID=force_summary(unlocked_ID),locked_static_ID=force_summary(static),unlocked_static_ID=force_summary(unlocked_static),
            largest_unlocked_force_frame=peak,locked_mass_condition_at_frame=probe.mass_probe(q[peak])['condition'],unlocked_mass_condition_at_frame=unlocked_probe.mass_probe(uq[peak])['condition']))
    source.verify_inputs()
    write_new(dest/'result.json',dict(actor_id=actor,records=rows,same_sample_indices=True,source_mask_preserved=True,inertia_verified=False,force_eligible=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','grid','trajectory','derivative_followup','temporal_control']);ap.add_argument('--actor',choices=ACTORS);args=ap.parse_args()
    os.chdir(OUT);install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'dynamics_denied.jsonl')
    if args.phase=='prepare':prepare()
    elif args.phase=='grid':grid(args.actor)
    elif args.phase=='trajectory':trajectory(args.actor)
    elif args.phase=='derivative_followup':derivative_followup(args.actor)
    else:temporal_control(args.actor)
    for ref in read(asset(OUT/'registration.json'))['protected_previous']:verify_asset(ref)


if __name__=='__main__':main()
