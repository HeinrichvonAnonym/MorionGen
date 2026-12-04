"""Complete declared native schemas; preserve every earlier trial and input hash.

Only the 14 newly generated OmniControl routes change D (real T-1 RIC codec).
CHOIS auxiliary points, CLoSD canonical view and PRIMAL past context must leave
canonical D byte-for-byte equal as arrays. Historical 144 routes are untouched.
"""
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,public_mapping,native_public_readout
from motiogen.evalkit.alignment.s7_degradation import build_rig,serialize,retarget
from s7_export_panel import differences
from s7_conversion_audit import audit_route

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'

def main():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);dest=out/'format_completion';dest.mkdir(exist_ok=True)
    panel=read(asset(CFG/'s7_development_panel_v1.json'));old=read(asset(out/'conversion_acceptance_v2.json'))
    write_new(dest/'preregistration.json',dict(reason='Complete native schemas, not a solver/model/hyperparameter change',
        methods=['chois','closd','primal','omnicontrol'],historical_routes_changed=0,
        chois='24 points / 22 rotations; auxiliary hand points invalid',closd='24 native / canonical22; unavailable DOF/contact declared',
        primal='two context frames at t0-2/30 and t0-1/30, strictly before evaluation',
        omnicontrol='NumPy extract_features equations; 263 fields, T-1; original SDK heading gauge Gaussian20; position-derived only; no filtering decoded positions',
        thresholds_changed=False,implementation=[asset(ROOT/'utils/motiogen/evalkit/alignment'/s) for s in ('s7_formats.py','s7_degradation.py','s7_humanml_codec.py')]))
    rows=[];changed=[];native=[]
    for oldref in old['records']:
        r=read(oldref);m=r['method']
        if r['historical_exact_input'] or m not in ('chois','closd','primal','omnicontrol'):
            rows.append(oldref);native.append(asset(out/'conversion_audit_v3'/r['route']/'result.json'));continue
        w=next(w for w in panel['windows'] if w['window_id']==r['window_id']);a=next(a for a in panel['actors'] if a['actor_id']==r['actor_id'])
        assert w['role']=='validation' and w['motion_id'] in a['validation_motions']
        R=arrays(w['source']);K=arrays(w['reference_k']);rig=build_rig(a,m,ROOT);lo,hi=w['bounds_s'];fps=cfg['fps'][m]
        times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
        sample=resample_observations(R,times);history=resample_observations(R,lo+np.array([-2,-1])/fps) if m=='primal' else None
        if history is not None and history['time'][0]<R['time'][0]:raise ValueError('Unavailable past context; no future substitution')
        folder=dest/'panel'/r['route'];folder.mkdir(parents=True)
        refs=serialize(m,sample,rig,folder/'native',history=history);D,meta=decode(m,refs);prior=arrays(r['D'])
        same=all(np.array_equal(D[k],prior[k]) for k in D)
        if m!='omnicontrol' and not same:raise ValueError('Schema-only completion changed D: '+r['route'])
        np.savez_compressed(folder/'D_canonical.npz',**D)
        # Array-identical schema additions retain the original input asset/caches.
        dref=r['D'] if same else asset(folder/'D_canonical.npz')
        public=native_public_readout(D,public_mapping(meta,m),m)
        np.savez_compressed(folder/'native_features.npz',time=D['time'],**public['features'],**public['geometry'])
        ra=resample_observations(R,D['time']);rk=resample_observations(dict(R,frames=K['target_transforms']),D['time'])
        receipt=dict(r,D=dref,native_inputs=refs,native_features=asset(folder/'native_features.npz'),frames=len(D['time']),
            time_support_s=[float(D['time'][0]),float(D['time'][-1])],D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),
            outside_musculoskeletal_domain_frames=int(public['geometry']['outside_musculoskeletal_domain'].sum()),
            supersedes=oldref,canonical_D_unchanged=same,format_completion=asset(dest/'preregistration.json'))
        if m=='omnicontrol':
            pre=retarget(sample,rig)[0];decoded=meta['native_positions'];receipt['codec_loss_m']=float(abs(pre[:len(decoded)]-decoded).max())
            receipt['encoding_roundtrip']=dict(status='RIC decoder used as actual input',position_max_m=0.,rotation_max_deg=None,
                source_to_RIC_position_loss_m=receipt['codec_loss_m'],lost_endpoint_frames=len(pre)-len(decoded),full_SO3_granted=False)
        rr=write_new(folder/'conversion.json',receipt);rows.append(rr);native.append(audit_route(receipt,dest))
        if not same:changed.append(r['route'])
        print(r['route'],'changed D',not same,flush=True)
    assert len(rows)==256 and len(changed)==14
    write_new(dest/'conversion_acceptance.json',dict(records=rows,changed_routes=changed,routes=256,passed_routes=256,failed_routes=0,
        conversion_gate_passed=True,independent_native_records=native,old_trials_retained=True,parameters_retuned=False))

if __name__=='__main__':main()
