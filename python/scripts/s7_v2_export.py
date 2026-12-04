"""Full-window conversion gate before any S7-v2 fit; historical D immutable."""
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from motiogen.evalkit.alignment.s7_degradation import build_rig
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,native_public_readout,public_mapping,POSITION_METHODS,public_names,SEGMENTS
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from s7_export_panel import export_sample,differences
from s7_conversion_audit import audit_route
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'

def main():
    pref=asset(CFG/'s7_k2_fixed_actor_v2.json');cfg=read(pref);out=Path(cfg['output_root']);old=Path(read(cfg['parent_protocol'])['output_root'])
    panel=read(asset(CFG/'s7_development_panel_v2.json'));prior=read(asset(old/'final_reviewed/conversion_manifest.json'))
    tests=ET.parse(out/'unit_tests2.xml');assert not tests.findall('.//failure') and not tests.findall('.//error')
    rows=[];audits=[];failures=[];cache={};work=out/'export_complete'
    for previous in prior['records']:
        before=read(previous);route=before['route'];method=before['method'];dest=work/'panel'/route
        if (dest/'conversion.json').exists():row=read(asset(dest/'conversion.json'))
        else:
            w=next(w for w in panel['windows'] if w['window_id']==before['window_id']);a=next(a for a in panel['actors'] if a['actor_id']==w['actor_id'])
            assert w['role']=='validation' and w['motion_id'] in a['validation_motions'] and w['motion_id'] not in a['calibration_motion_ids']
            dest.mkdir(parents=True,exist_ok=False)
            if w['k4_window_key']:
                verify_asset(before['D']);D,_=decode(method,before['native_inputs']);frozen=arrays(before['D'])
                for k in D:np.testing.assert_array_equal(D[k],frozen[k])
                row=dict(before,protocol=pref,parent_conversion=previous,historical_D_bytes_unchanged=True)
            else:
                R=arrays(w['source']);K=arrays(w['reference_k']);key=(a['actor_id'],method)
                if key not in cache:cache[key]=build_rig(a,method,ROOT)
                rig=cache[key];lo,hi=w['bounds_s'];fps=cfg['fps'][method];times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
                native,expected=export_sample(method,R,times,rig,dest/'native');D,meta=decode(method,native)
                names=public_names(rig['names']);ids=[names.index(SEGMENTS[b]) for b in CANONICAL_BODIES]
                good=D['position_valid'];codec=float(abs(D['frames'][...,:3,3][good]-expected[0][:,ids][good]).max(initial=0));assert codec<=1e-10
                ra=resample_observations(R,D['time']);rk=resample_observations(dict(R,frames=K['target_transforms']),D['time'])
                np.savez_compressed(dest/'D_canonical.npz',**D)
                channels=native_public_readout(D,public_mapping(meta,method),method);np.savez_compressed(dest/'native_features.npz',time=D['time'],**channels['features'],**channels['geometry'])
                np.savez_compressed(dest/'offline_reference.npz',time=D['time'],A_frames=ra['frames'],K_frames=rk['frames'],position_valid=ra['position_valid'],rotation_valid=ra['rotation_valid'])
                row=dict(before,protocol=pref,parent_conversion=previous,D=asset(dest/'D_canonical.npz'),native_inputs=native,
                    native_features=asset(dest/'native_features.npz'),offline_reference=asset(dest/'offline_reference.npz'),frames=len(D['time']),
                    D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),R_A_minus_R_K=differences(ra,rk),
                    independent_rotation_observations=int(D['rotation_valid'].sum()),outside_musculoskeletal_domain_frames=int(channels['geometry']['outside_musculoskeletal_domain'].sum()),
                    encoding_roundtrip=dict(position_max_m=codec),source_rig_version=rig['version'],geometry_updates=0)
            write_new(dest/'conversion.json',row)
        ref=asset(dest/'conversion.json');rows.append(ref)
        path=work/'conversion_audit_v3'/route/'result.json'
        try:
            audit=asset(path) if path.exists() else audit_route(row,work);audits.append(audit)
            if not row['historical_exact_input'] and row['D_minus_R_A']['position_mm']['rms']>cfg['conversion_new_window_position_RMS_gate_mm']:
                failures.append(dict(route=route,reason='new_window_D_minus_R_A_RMS_above_20_mm',value=row['D_minus_R_A']['position_mm']['rms']))
            print(route,'R_A',round(row['D_minus_R_A']['position_mm']['rms'],3),'R_K',round(row['D_minus_R_K']['position_mm']['rms'],3),flush=True)
        except Exception as e:failures.append(dict(route=route,reason=str(e)));print(route,'FAILED',str(e),flush=True)
    result=dict(records=rows,native_audits=audits,accepted=len(rows)==256 and len(audits)==256 and not failures,failures=failures,
        routes=256,new_export_routes=112,historical_identical_routes=144,fit_started=False,conversion_RMS_limit_mm=cfg['conversion_new_window_position_RMS_gate_mm'])
    write_new(out/'conversion_gate.json',result)
    if not result['accepted']:raise SystemExit('Conversion gate failed; no fitting permitted')
if __name__=='__main__':main()
