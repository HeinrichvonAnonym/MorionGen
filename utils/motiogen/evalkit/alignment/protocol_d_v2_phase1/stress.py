"""Original 48 Dev windows × eight observations, fixed B/C numerical policy."""
from pathlib import Path
import numpy as np
from . import ROOT,read,asset,write_new,verify_asset
from .models import context,source_for
from .kinematics import capability,solve_routes,save_native
from ..core.k2_fixed_actor import FixedCapability,FixedActorSolver,CONTINUITY_SHA
from ..core.k2_position_initialization import PositionGeometrySeed
from ..core.continuity_projection_v3_3 import ContinuityProjector
from ..protocol_d_v2.capability import AnatomicalFixedActorSolver
from ..artifacts import identity
from ..core.s7_metrics import interpolate_trajectory,native_readback,error_arrays,summarize,dynamics
from ..core.subtalar_dynamics import NativeDynamicsProbe
from ..s7_formats import resample_observations
from s7_evaluate import head_at


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def legacy_capability(ref,actor,group):
    c=read(ref);f=read(c['freeze']);protocol=read(c['protocol'])
    if c['actor_id']!=actor or protocol['continuity_protocol']['sha256']!=CONTINUITY_SHA:
        raise ValueError('legacy_capability_identity')
    protected=(ref,c['protocol'],c['freeze'],c['model_contract'],f['model'],f['mapping'],f['attachment'])
    return FixedCapability(actor,c['arm'],c['freeze'],c['model_contract'],protocol['continuity_protocol'],identity(c),protected,
        tuple(w['window_id'] for w in group['windows']),group['position_initialization'])


def stress_actor(run,actor):
    reg,row,dest=context(run,actor);cal=read(asset(dest/'calibration_result.json'))
    group=next(g for g in read(asset(run/'panel.json'))['actors'] if g['actor_id']==actor)
    references={r['motion_id']:r for r in map(read,read(asset(dest/'native_result.json'))['records'])}
    directory=dest/'stress';directory.mkdir(exist_ok=False)
    cap,capref=capability(run,row,cal,[w['window_id'] for w in group['windows']],directory/'capability.json')
    routes=group['routes'];D=[arrays(r['D']) for r in routes]
    if any(set(z)!=set(('time','frames','position_valid','rotation_valid')) for z in D):raise ValueError('D_only_schema')
    methods=[r['method'] for r in routes];keys=[r['route'] for r in routes];windows=[r['window_id'] for r in routes]
    source=source_for(row,dest);source.enable_evaluation(cal['freeze'])
    observed={m:source.load(m) for m in dict.fromkeys(w['motion_id'] for w in group['windows'])}
    proxy=read(group['foot_proxy']);results=[]
    for label in ('B','C_old','C_new'):
        if label=='C_new':
            solver=AnatomicalFixedActorSolver(cap,methods[0])
            # The frozen S7-v2 position-only seed already uses calibrated
            # canonical neutral geometry. Preserve it without new weights,
            # observations, range changes or fitted initialization parameters.
            solver.position_solver=ContinuityProjector(solver.projector,cap.protocol)
            seed=PositionGeometrySeed(solver.projector)
            solver.position_solver.p=seed;solver.position_solver.base.p=seed
            current_cap=capref
        else:
            current_cap=group['legacy_capabilities']['B' if label=='B' else 'C']
            legacy=legacy_capability(current_cap,actor,group);legacy.verify()
            solver=FixedActorSolver(legacy,methods[0])
        p=solver.projector
        output=solve_routes(solver,D,keys,methods,windows,actor=actor,label=label+' eight-representation')
        solver.close();probe=NativeDynamicsProbe(p.freeze['model'],p.fk.names)
        arm_dir=directory/label;arm_dir.mkdir(exist_ok=False)
        for route,d,z in zip(routes,D,output):
            md=arm_dir/route['route'];md.mkdir(exist_ok=False)
            z['coordinate_names']=np.asarray(p.fk.names)
            with (md/'trajectory.npz').open('xb') as h:np.savez_compressed(h,**z)
            native=native_readback(p,z,arm_dir)
            native_id=dynamics(probe,z,md/'native_clock_ID.npz')
            w=next(w for w in group['windows'] if w['window_id']==route['window_id']);A=observed[w['motion_id']]
            within=(A['time']>=z['time'][0]-1e-10)&(A['time']<=z['time'][-1]+1e-10)
            t=A['time'][within];ev=interpolate_trajectory(z,t)
            x=ev['q'][:,[p.fk.index[n] for n in p.fk.free]];ev['q']=p.fk.full_coordinates(x)
            R,P=p.canonical(x,head_at(z,t));T=np.broadcast_to(np.eye(4),(len(t),15,4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=P
            ev['target_transforms']=T
            evaluation_native=native_readback(p,ev,arm_dir)
            evaluation_id=dynamics(probe,ev,md/'evaluation_clock_ID.npz')
            input_eval=resample_observations(d,t);comparisons={}
            for reference in ('R_A','R_K_old','R_K_new'):
                if reference=='R_A':rf={k:A[k][within] for k in ('time','frames','position_valid','rotation_valid')}
                else:
                    k=arrays(references[w['motion_id']]['old_K' if reference.endswith('old') else 'new_K']['arrays'])
                    np.testing.assert_array_equal(k['time'],A['time'])
                    rf=dict(time=t,frames=k['target_transforms'][within],position_valid=A['position_valid'][within],rotation_valid=A['rotation_valid'][within])
                errors=error_arrays(T,rf,input_eval['rotation_valid'],ev['observed'],proxy)
                comparisons[reference]=summarize(errors,np.ones(len(t),bool))
            with (md/'evaluation_trajectory.npz').open('xb') as h:np.savez_compressed(h,**ev)
            results.append(write_new(md/'result.json',dict(actor_id=actor,arm=label,method=route['method'],window_id=w['window_id'],motion_id=w['motion_id'],
                D=route['D'],capability=current_cap,trajectory=asset(md/'trajectory.npz'),evaluation_trajectory=asset(md/'evaluation_trajectory.npz'),
                metrics=comparisons,native_clock_readback=native,evaluation_clock_readback=evaluation_native,
                native_clock_dynamics=native_id,evaluation_clock_dynamics=evaluation_id,native_frames=len(d['time']),evaluation_frames=len(t),
                unresolved_frames=int(np.sum(z['solver_status']==0)),no_observation_frames=int(np.sum(z['solver_status']==-1)),
                outside_support_original_frames=int(np.sum(~within)),qualification_promoted=False)))
        del output
    source.verify_inputs()
    write_new(dest/'stress_result.json',dict(actor_id=actor,records=results,D_routes=len(routes),arms=3,
        B_recomputed_once_shared_by_old_and_new_comparisons=True,windows=len(group['windows']),complete=len(results)==3*len(routes)))
    print(actor,'B/C_EIGHT_COMPLETE',len(results),flush=True)
