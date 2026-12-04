"""S7 offline reference process: never called or imported by the fit worker."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.s7_metrics import interpolate_trajectory,canonical_native,native_readback,error_arrays,summarize,dynamics
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS as DEV_ACTORS,require_actor,install_seal
from motiogen.evalkit.alignment.s7_formats import arrays,resample_observations

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def head_at(ledger,u):
    t=ledger['time'];hi=np.clip(np.searchsorted(t,u),0,len(t)-1);lo=np.maximum(hi-1,0)
    dt=t[hi]-t[lo];a=np.divide(u-t[lo],dt,out=np.zeros(len(u)),where=dt>0)
    A=ledger['target_transforms'][lo,2,:3,:3];B=ledger['target_transforms'][hi,2,:3,:3]
    return A@Rotation.from_rotvec(Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()*a[:,None]).as_matrix()


def evaluate(actor_id,arm,artifact_root=None,protocol_ref=None,panel_ref=None):
    if actor_id not in DEV_ACTORS or arm not in ('B','C'):raise PermissionError('Development B/C audit only')
    cfg=read(protocol_ref or asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);panel=read(panel_ref or asset(CFG/'s7_development_panel_v1.json'))
    if artifact_root is not None:
        candidate=Path(artifact_root).resolve()
        if not candidate.is_relative_to(out.resolve()):raise PermissionError('Audit artifacts must remain under S7 external root')
        out=candidate
    actor=next(a for a in panel['actors'] if a['actor_id']==actor_id);proxy=read(actor['foot_proxy'])
    group=read(asset(out/'fit_groups'/f'{actor_id.replace("/","__")}_{arm}.json'))
    cap=read(read(group['records'][0])['capability'])
    p=Projector(cap['freeze'],dict(model_contract=cfg['model_contract'],solver=dict(orientation_lever_m=.1)))
    probe=NativeDynamicsProbe(p.freeze['model'],p.fk.names)
    dest=out/'evaluations'/arm/actor_id.replace('/','__');dest.mkdir(parents=True,exist_ok=False)
    references={};results=[]
    for ref in group['records']:
        row=read(ref);route=row['route'];window=next(w for w in panel['windows'] if w['window_id']==row['window_id'])
        assert window['actor_id']==actor_id and window['role']=='validation' and window['motion_id'] in actor['validation_motions']
        ledger=arrays(row['trajectory']);D=arrays(row['input']);path=dest/route;path.mkdir()
        native=native_readback(p,ledger,dest)
        native_id=dynamics(probe,ledger,path/'native_clock_ID.npz')
        if window['window_id'] not in references:
            A=arrays(window['source']);K=arrays(window['reference_k']);assert np.array_equal(A['time'],K['time'])
            references[window['window_id']]=(A,K)
        A,K=references[window['window_id']];within=(A['time']>=ledger['time'][0]-1e-10)&(A['time']<=ledger['time'][-1]+1e-10)
        t=A['time'][within];evaluated=interpolate_trajectory(ledger,t)
        x=evaluated['q'][:,[p.fk.index[n] for n in p.fk.free]];evaluated['q']=p.fk.full_coordinates(x)
        head=head_at(ledger,t);R,P=p.canonical(x,head);T=np.tile(np.eye(4),(len(t),15,1,1));T[...,:3,:3]=R;T[...,:3,3]=P
        evaluated['target_transforms']=T;eval_native=native_readback(p,evaluated,dest)
        eval_id=dynamics(probe,evaluated,path/'evaluation_clock_ID.npz')
        input_eval=resample_observations(D,t)
        refs=dict(R_A={k:A[k][within] for k in ('time','frames','position_valid','rotation_valid')},
            R_K=dict(time=t,frames=K['target_transforms'][within],position_valid=A['position_valid'][within],rotation_valid=A['rotation_valid'][within]))
        qref=K['q'][within];names=K['coordinate_names'].tolist();masks={'all':np.ones(len(t),bool)}
        deep=np.any([abs(qref[:,names.index('knee_angle_'+s)]-np.deg2rad(140))<=1e-8 for s in ('l','r')],axis=0)
        masks.update(knee_below_140=~deep,knee_at_140=deep)
        for side in ('l','r'):
            masks['standing_'+side]=(qref[:,names.index('knee_angle_'+side)]<=np.deg2rad(15))&(abs(qref[:,names.index('hip_flexion_'+side)])<=np.deg2rad(15))
        metrics={};error_payload={}
        for label,reference in refs.items():
            errors=error_arrays(T,reference,input_eval['rotation_valid'],evaluated['observed'],proxy)
            metrics[label]={scope:summarize(errors,mask) for scope,mask in masks.items()}
            error_payload.update({label+'__'+k:v for k,v in errors.items()})
        np.savez_compressed(path/'paired_errors.npz',time=t,**error_payload,**masks)
        np.savez_compressed(path/'evaluation_trajectory.npz',**evaluated)
        unresolved=np.flatnonzero(ledger['solver_status']==0)
        result=write_new(path/'result.json',dict(route=route,actor_id=actor_id,arm=arm,method=row['method'],window_id=row['window_id'],
            fit=ref,metrics=metrics,paired_errors=asset(path/'paired_errors.npz'),evaluation_trajectory=asset(path/'evaluation_trajectory.npz'),
            native_clock_readback=native,evaluation_clock_readback=eval_native,native_clock_dynamics=native_id,evaluation_clock_dynamics=eval_id,
            native_frames=len(ledger['time']),evaluation_frames=len(t),outside_common_time_support_original_frames=int((~within).sum()),
            original_input_frames_retained=True,unresolved_frames=unresolved.tolist(),unresolved_count=len(unresolved),
            no_observation_frames=int((ledger['solver_status']==-1).sum()),domain_warning_frames=int(ledger['outside_musculoskeletal_domain'].sum()),
            geometry_interpretation='same frozen actor target' if arm=='C' else 'generic target versus actor R_K also includes geometry/readout mismatch',
            foot_height_axis='EvalKit Z-up height equals internal Y-up component; fixed tracking proxy, not measured sole contact',
            axial_errors_observation_masked=True,metrics_not_fed_back_to_fitter=True,**FLAGS))
        results.append(result);print(route,arm,'audited',len(t),'frames',flush=True)
    write_new(out/'evaluation_groups'/f'{actor_id.replace("/","__")}_{arm}.json',dict(actor_id=actor_id,arm=arm,records=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actor',required=True);parser.add_argument('--arm',required=True);parser.add_argument('--artifact-root');parser.add_argument('--protocol');parser.add_argument('--panel');args=parser.parse_args()
    require_actor(args.actor);install_seal()
    evaluate(args.actor,args.arm,args.artifact_root,asset(args.protocol) if args.protocol else None,asset(args.panel) if args.panel else None)
