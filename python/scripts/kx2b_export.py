"""96 heldout exports through the frozen S7-v2 codecs and conversion gates."""
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.kx2b_access import ROOT,OUT,read,write,asset,require_actor
from motiogen.evalkit.alignment.kx2b_sources import grant_refs
from motiogen.evalkit.alignment.han_degradation_v1 import build_rig as frozen_build_rig
from motiogen.evalkit.alignment.core.kx2b_protocol import scoped
build_rig=scoped(frozen_build_rig,{"require_actor":require_actor})
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,native_public_readout,public_mapping,public_names,SEGMENTS,POSITION_METHODS
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from s7_export_panel import export_sample,differences
from s7_conversion_audit import audit_route


def main():
    pref=asset(OUT/'runtime_protocol.json');cfg=read(pref);panel=read(OUT/'panel.json');rows=[];audits=[];failures=[];cache={}
    for missing in panel.get('missing_windows',[]):
        for method in cfg['methods']:
            failure=dict(missing,route=missing['window_id']+'_'+method,method=method,reason='no_frozen_validation_window',attempted=False)
            failures.append(failure);write(OUT/'export_failures'/(failure['route']+'.json'),failure)
    for w in panel['windows']:
        require_actor(w['actor_id']);a=next(a for a in panel['actors'] if a['actor_id']==w['actor_id']);grant_refs(a['actor_id'],a)
        assert w['role']=='validation' and w['motion_id'] in a['validation_motions'] and w['motion_id'] not in a['calibration_motion_ids']
        R=arrays(w['source']);K=arrays(w['reference_k']);np.testing.assert_array_equal(R['time'],K['time'])
        for method in cfg['methods']:
            route=w['window_id']+'_'+method;dest=OUT/'exports'/route
            try:
                dest.mkdir(parents=True,exist_ok=False);key=(a['actor_id'],method)
                if key not in cache:cache[key]=build_rig(a,method,ROOT)
                rig=cache[key];lo,hi=w['bounds_s'];fps=cfg['fps'][method];times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
                native,expected=export_sample(method,R,times,rig,dest/'native');D,meta=decode(method,native)
                names=public_names(rig['names']);ids=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES]
                good=D['position_valid'];codec=float(abs(D['frames'][...,:3,3][good]-expected[0][:,ids][good]).max(initial=0));rot=0.
                if method not in POSITION_METHODS:
                    er=expected[1][:,ids]@meta['canonical_basis'];goodrot=D['rotation_valid']
                    if goodrot.any():rot=float(np.degrees(Rotation.from_matrix(er[goodrot].transpose(0,2,1)@D['frames'][...,:3,:3][goodrot]).magnitude()).max(initial=0))
                if codec>cfg['conversion_gates']['codec_position_max_m'] or rot>cfg['conversion_gates']['codec_rotation_max_deg']:raise ValueError('fixed_codec_precision_gate')
                ra=resample_observations(R,D['time']);rk=resample_observations(dict(R,frames=K['target_transforms']),D['time'])
                np.savez_compressed(dest/'D_canonical.npz',**D)
                channels=native_public_readout(D,public_mapping(meta,method),method)
                np.savez_compressed(dest/'native_features.npz',time=D['time'],**channels['features'],**channels['geometry'])
                row=dict(status='passed',actor_id=a['actor_id'],route=route,method=method,window_id=w['window_id'],protocol=pref,D=asset(dest/'D_canonical.npz'),
                    native_inputs=native,native_features=asset(dest/'native_features.npz'),frames=len(D['time']),historical_exact_input=False,
                    window_bounds_s=w['bounds_s'],native_time_support_s=[float(D['time'][0]),float(D['time'][-1])],
                    native_duration_s=float(D['time'][-1]-D['time'][0]),native_fps=float(1/np.median(np.diff(D['time']))),
                    D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),R_A_minus_R_K=differences(ra,rk),
                    independent_rotation_observations=int(D['rotation_valid'].sum()),outside_musculoskeletal_domain_frames=int(channels['geometry']['outside_musculoskeletal_domain'].sum()),
                    encoding_roundtrip=dict(position_max_m=codec,rotation_max_deg=rot),source_rig_version=rig['version'],geometry_updates=0)
                rows.append(write(dest/'conversion.json',row));audits.append(audit_route(row,OUT))
                if row['D_minus_R_A']['position_mm']['rms']>cfg['conversion_new_window_position_RMS_gate_mm']:
                    failures.append(dict(route=route,reason='D_minus_R_A_RMS_above_frozen_20_mm',value=row['D_minus_R_A']['position_mm']['rms']))
                print(route,'D−R_A RMS mm',row['D_minus_R_A']['position_mm']['rms'],flush=True)
            except Exception as exc:
                failure=dict(route=route,actor_id=a['actor_id'],method=method,reason=repr(exc),traceback=traceback.format_exc())
                failures.append(failure);write(OUT/'export_failures'/(route+'.json'),failure);print(failure,flush=True)
    result=dict(records=rows,native_audits=audits,accepted=len(rows)==96 and len(audits)==96 and not failures,failures=failures,expected_routes=96,
        attempted_routes=len(panel['windows'])*8,unattempted_missing_window_routes=len(panel.get('missing_windows',[]))*8,
        successful_exports=len(rows),fit_started=False,conversion_RMS_limit_mm=cfg['conversion_new_window_position_RMS_gate_mm'])
    write(OUT/'conversion_gate.json',result)
    if not result['accepted']:print('Whole-panel gate FAIL retained; only explicitly authorized history-context failures may be excluded by the next stage.',flush=True)


if __name__=='__main__':main()
