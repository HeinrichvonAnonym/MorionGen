"""Call byte-frozen S7-v2 codecs. No stress fit may precede the 128-route gate."""
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,install_seal
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.han_degradation_v1 import build_rig
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,public_names,SEGMENTS,POSITION_METHODS,native_public_readout,public_mapping
from s7_export_panel import export_sample,differences
from s7_conversion_audit import audit_route
from s8_part2_prepare import ROOT,OUT

def main():
    install_seal();registration=read(asset(OUT/'registration.json'))
    for ref in registration['s7_implementation']:verify_asset(ref)
    caps=read(asset(OUT/'capabilities.json'));pref=caps['protocol'];cfg=read(pref);panel=read(caps['panel']);cache={};refs=[];audits=[];failures=[]
    for w in panel['windows']:
        assert w['actor_id'] in ACTORS and w['role']=='validation'
        a=next(a for a in panel['actors'] if a['actor_id']==w['actor_id']);assert w['motion_id'] in a['validation_motions'] and w['motion_id'] not in a['calibration_motion_ids']
        R=arrays(w['source']);K=arrays(w['reference_k'])
        for method in cfg['methods']:
            route=w['window_id']+'_'+method;dest=OUT/'panel'/route;dest.mkdir(parents=True,exist_ok=False)
            try:
                key=(a['actor_id'],method)
                if key not in cache:cache[key]=build_rig(a,method,ROOT)
                rig=cache[key];lo,hi=w['bounds_s'];fps=cfg['fps'][method];times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
                native,encoded=export_sample(method,R,times,rig,dest/'native');D,meta=decode(method,native)
                names=public_names(rig['names']);ids=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES]
                good=D['position_valid'];codec=float(abs(D['frames'][...,:3,3][good]-encoded[0][:,ids][good]).max(initial=0));assert codec<=1e-10
                angle=0.
                if method not in POSITION_METHODS:
                    good=D['rotation_valid'];expected=encoded[1][:,ids]@meta['canonical_basis']
                    if good.any():angle=float(np.degrees(Rotation.from_matrix(expected[good].transpose(0,2,1)@D['frames'][...,:3,:3][good]).magnitude()).max(initial=0))
                    assert angle<=1e-8
                ra=resample_observations(R,D['time']);rk=resample_observations(dict(R,frames=K['target_transforms']),D['time'])
                np.savez_compressed(dest/'D_canonical.npz',**D)
                channels=native_public_readout(D,public_mapping(meta,method),method);np.savez_compressed(dest/'native_features.npz',time=D['time'],**channels['features'],**channels['geometry'])
                np.savez_compressed(dest/'offline_reference.npz',time=D['time'],A_frames=ra['frames'],K_frames=rk['frames'],position_valid=ra['position_valid'],rotation_valid=ra['rotation_valid'])
                row=dict(route=route,actor_id=a['actor_id'],window_id=w['window_id'],family=w['family'],method=method,protocol=pref,D=asset(dest/'D_canonical.npz'),
                    native_inputs=native,native_features=asset(dest/'native_features.npz'),offline_reference=asset(dest/'offline_reference.npz'),frames=len(D['time']),historical_exact_input=False,
                    D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),R_A_minus_R_K=differences(ra,rk),
                    independent_rotation_observations=int(D['rotation_valid'].sum()),outside_musculoskeletal_domain_frames=int(channels['geometry']['outside_musculoskeletal_domain'].sum()),
                    encoding_roundtrip=dict(position_max_m=codec,rotation_max_deg=angle),geometry_updates=0)
                ref=write_new(dest/'conversion.json',row);refs.append(ref);audits.append(audit_route(row,OUT))
                if row['D_minus_R_A']['position_mm']['rms']>cfg['conversion_new_window_position_RMS_gate_mm']:
                    failures.append(dict(route=route,reason='D_minus_R_A_RMS_above_frozen_20mm_gate',value=row['D_minus_R_A']['position_mm']['rms']))
                print(route,'R_A',row['D_minus_R_A']['position_mm']['rms'],'R_K',row['D_minus_R_K']['position_mm']['rms'],flush=True)
            except Exception as e:
                failure=dict(route=route,error=str(e),traceback=traceback.format_exc());failures.append(failure);write_new(dest/'failed.json',failure);print(failure,flush=True)
    gate=dict(records=refs,native_audits=audits,failures=failures,accepted=len(refs)==128 and len(audits)==128 and not failures,fit_started=False,routes=128,conversion_RMS_limit_mm=20.,S7_v2_exporter_bytes_unchanged=True,Han_auxiliary_aliases=asset(ROOT/'config/evalkit_osim_alignment_v1/han17_auxiliary_nodes_v1.json'))
    write_new(OUT/'conversion_gate.json',gate)
    if not gate['accepted']:raise SystemExit('Conversion gate failed. STOP before B/C fitting; no tuning.')

if __name__=='__main__':main()
