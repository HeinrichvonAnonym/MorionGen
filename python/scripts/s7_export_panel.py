"""S7-1 isolated reference-side export and conversion acceptance. No fit imports."""
from pathlib import Path
import json
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.s7_formats import (arrays,decode,resample_observations,public_names,SEGMENTS,
    native_public_readout,public_mapping,POSITION_METHODS)
from motiogen.evalkit.alignment.s7_degradation import build_rig,retarget,serialize

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def differences(d,r):
    valid=d['position_valid']&r['position_valid'];dp=np.linalg.norm(d['frames'][...,:3,3]-r['frames'][...,:3,3],axis=-1)*1000
    dp[~valid]=np.nan;angles=np.full(valid.shape,np.nan)
    rotvalid=d['rotation_valid']&r['rotation_valid']
    if rotvalid.any():angles[rotvalid]=np.degrees(Rotation.from_matrix(r['frames'][...,:3,:3][rotvalid].transpose(0,2,1)@d['frames'][...,:3,:3][rotvalid]).magnitude())
    return dict(position_mm=distribution(dp),rotation_deg=distribution(angles),
        per_segment={b:dict(position_mm=distribution(dp[:,i]),rotation_deg=distribution(angles[:,i])) for i,b in enumerate(CANONICAL_BODIES)},
        possible_position_values=dp.size,valid_position_values=int(valid.sum()),valid_rotation_values=int(rotvalid.sum()))


def record(ref):
    z=arrays(ref);return {k:z[k] for k in ('time','frames','position_valid','rotation_valid')}


def export_sample(method,source,times,rig,dest):
    """Fresh-export path, including past PRIMAL context and HumanML T-1 codec."""
    sample=resample_observations(source,times);encoded=retarget(sample,rig)
    history=None
    if method=='primal':
        dt=float(np.median(np.diff(times)));past=times[0]+np.array([-2.,-1.])*dt
        if past[0]<source['time'][0]-1e-10:raise ValueError('Insufficient strictly past PRIMAL context')
        history=resample_observations(source,past)
    refs=serialize(method,sample,rig,dest,history=history)
    if method=='omnicontrol':
        from motiogen.evalkit.alignment.s7_humanml_codec import roundtrip
        P,V,pv,rv=encoded;_,decoded=roundtrip(P)
        encoded=decoded,V[:-1],pv[:-1],rv[:-1]
    return refs,encoded


def main():
    pref=asset(CFG/'s7_k2_fixed_actor_v1.json');cfg=read(pref);panel=read(asset(CFG/'s7_development_panel_v1.json'));out=Path(cfg['output_root'])
    caps=read(asset(out/'capabilities.json'));rows=[];jobs=[];cache={}
    for window in panel['windows']:
        actor=next(a for a in panel['actors'] if a['actor_id']==window['actor_id'])
        assert window['role']=='validation' and window['motion_id'] in actor['validation_motions'] and window['motion_id'] not in actor['calibration_motion_ids']
        R=record(window['source']);K=arrays(window['reference_k'])
        assert np.array_equal(R['time'],K['time'])
        RK=dict(R,frames=K['target_transforms']);freeze=read(actor['freeze']);mapping=read(freeze['mapping'])['public_features']
        for method in cfg['methods']:
            route=f'{window["window_id"]}_{method}';dest=out/'panel_v2'/route
            if (dest/'conversion.json').exists():
                receipt=read(asset(dest/'conversion.json'));rows.append(asset(dest/'conversion.json'))
            else:
                dest.mkdir(parents=True,exist_ok=False)
                try:
                    if window['k4_window_key']:
                        refs=window['k4_routes'][method]['inputs'];encoded=None;rig=None
                    else:
                        key=(actor['actor_id'],method)
                        if key not in cache:cache[key]=build_rig(actor,method,ROOT)
                        rig=cache[key];lo,hi=window['bounds_s'];fps=cfg['fps'][method]
                        times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
                        refs,encoded=export_sample(method,R,times,rig,dest/'native')
                    D,meta=decode(method,refs);t=D['time'];ra=resample_observations(R,t);rk=resample_observations(RK,t)
                    path=dest/'D_canonical.npz';np.savez_compressed(path,**D)
                    # The worker-facing file contains D only, with all absent
                    # rotations numerically identity AND explicitly invalid.
                    codec=dict(status='historical_exact_hash_reuse' if encoded is None else 'checked',position_max_m=0.,rotation_max_deg=0.)
                    if encoded is not None:
                        P,V,pv,rv=encoded;names=public_names(rig['names']);ids=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES]
                        good=D['position_valid'];codec['position_max_m']=float(np.max(abs(D['frames'][...,:3,3][good]-P[:,ids][good]),initial=0))
                        if method not in POSITION_METHODS:
                            expected=V[:,ids]@meta['canonical_basis'];good=D['rotation_valid']
                            codec['rotation_max_deg']=float(np.degrees(Rotation.from_matrix(expected[good].transpose(0,2,1)@D['frames'][...,:3,:3][good]).magnitude()).max(initial=0)) if good.any() else 0.
                        if codec['position_max_m']>cfg['conversion_gates']['codec_position_max_m'] or codec['rotation_max_deg']>cfg['conversion_gates']['codec_rotation_max_deg']:
                            raise ValueError('Native encoding roundtrip failed fixed precision gate')
                    channels=native_public_readout(D,public_mapping(meta,method),method)
                    nativepath=dest/'native_features.npz';np.savez_compressed(nativepath,time=t,**channels['features'],**channels['geometry'])
                    reference=dest/'offline_reference.npz'
                    np.savez_compressed(reference,time=t,A_frames=ra['frames'],K_frames=rk['frames'],position_valid=ra['position_valid'],rotation_valid=ra['rotation_valid'])
                    receipt=dict(status='passed',route=route,actor_id=actor['actor_id'],window_id=window['window_id'],method=method,
                        D=asset(path),native_inputs=refs,native_features=asset(nativepath),native_feature_scope=channels['scope'],offline_reference=asset(reference),
                        source_reference=window['source'],target_reference=window['reference_k'],protocol=pref,frames=len(t),fps=float(1/np.median(np.diff(t))),
                        time_support_s=[float(t[0]),float(t[-1])],historical_exact_input=window['k4_window_key'] is not None,
                        encoding_roundtrip=codec,D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),
                        independent_rotation_observations=int(D['rotation_valid'].sum()),outside_musculoskeletal_domain_frames=int(channels['geometry']['outside_musculoskeletal_domain'].sum()),
                        target_model_changed=False,reference_available_to_fitter=False,unobserved_rotation_filled=False,
                        full_SE3_granted=False,representation_loss_threshold_tuned=False)
                    rows.append(write_new(dest/'conversion.json',receipt))
                except Exception as e:
                    receipt=dict(status='failed',route=route,actor_id=actor['actor_id'],method=method,error=type(e).__name__+': '+str(e),traceback=traceback.format_exc())
                    rows.append(write_new(dest/'conversion_failed.json',receipt))
                    print(json.dumps(dict(route=route,status='failed',reason=receipt['error'])),flush=True);continue
            for arm in ('B','C'):
                cap=next(r['capability'] for r in caps['entries'] if r['actor_id']==actor['actor_id'] and r['arm']==arm)
                job=dict(schema='s7-D-only-job-v1',route=route,actor_id=actor['actor_id'],window_id=window['window_id'],method=method,arm=arm,
                    D=receipt['D'],capability=cap,protocol=pref,output=str(out/'fits'/arm/route))
                jobpath=out/'jobs_v2'/f'{arm}_{route}.json'
                if not jobpath.exists():write_new(jobpath,job)
                jobs.append(asset(jobpath))
            print(json.dumps(dict(route=route,status=receipt['status'],frames=receipt['frames'])),flush=True)
    failures=[r for r in rows if read(r)['status']!='passed']
    result=dict(protocol=pref,routes=len(rows),passed_routes=len(rows)-len(failures),failed_routes=len(failures),all_routes_retained=len(rows)==256,
        conversion_gate_passed=len(rows)==256 and not failures,records=rows,jobs=jobs,fit_routes_started=0)
    write_new(out/'conversion_acceptance_v2.json',result)
    if not result['conversion_gate_passed']:raise SystemExit('S7-1 conversion gate failed; S7-2 remains sealed')


if __name__=='__main__':main()
