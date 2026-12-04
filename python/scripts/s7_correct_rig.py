"""Correct canonical semantic row order in new-window D rigs, never target models."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,public_mapping,native_public_readout,SEGMENTS,public_names,POSITION_METHODS
from motiogen.evalkit.alignment.s7_degradation import source_rest,build_rig,serialize,retarget
from s7_export_panel import differences
from s7_conversion_audit import audit_route
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'

def main():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);dest=out/'rig_correction';dest.mkdir()
    panel=read(asset(CFG/'s7_development_panel_v1.json'));old=read(asset(out/'format_completion/conversion_acceptance.json'))
    write_new(dest/'preregistration.json',dict(reason='Fix source rig dictionary enumeration versus canonical contract order; no scientific parameter adjustment',
        canonical_names=list(CANONICAL_BODIES),historical_changes=0,geometry_changes=0,solver_changes=0,windows_changed=14,routes_changed=112,
        implementation=[asset(ROOT/'utils/motiogen/evalkit/alignment'/s) for s in ('s7_formats.py','s7_degradation.py','s7_humanml_codec.py')]))
    rows=[];native=[];changed=[]
    for oldref in old['records']:
        r=read(oldref);m=r['method']
        if r['historical_exact_input']:
            rows.append(oldref);native.append(asset(out/'conversion_audit_v3'/r['route']/'result.json'));continue
        w=next(w for w in panel['windows'] if w['window_id']==r['window_id']);a=next(a for a in panel['actors'] if a['actor_id']==r['actor_id'])
        assert w['role']=='validation' and w['motion_id'] in a['validation_motions']
        R=arrays(w['source']);K=arrays(w['reference_k']);rig=build_rig(a,m,ROOT);neutral,_=source_rest(a);nn=public_names(rig['names'])
        for i,body in enumerate(CANONICAL_BODIES):
            j=nn.index(SEGMENTS[body]);assert rig['source_nodes'][j]==body
            np.testing.assert_array_equal(rig['neutral_joints'][j],neutral[i])
        lo,hi=w['bounds_s'];fps=cfg['fps'][m];times=lo+np.arange(int(np.floor((hi-lo)*fps+1e-8))+1)/fps
        sample=resample_observations(R,times);history=resample_observations(R,lo+np.array([-2,-1])/fps) if m=='primal' else None
        if history is not None:assert history['time'][0]>=R['time'][0]
        folder=dest/'panel'/r['route'];folder.mkdir(parents=True)
        refs=serialize(m,sample,rig,folder/'native',history=history);D,meta=decode(m,refs);np.savez_compressed(folder/'D_canonical.npz',**D)
        pre,_,_,_=retarget(sample,rig);expected=pre[:len(D['time'])]
        if m=='omnicontrol':
            from motiogen.evalkit.alignment.s7_humanml_codec import roundtrip
            _,expected=roundtrip(pre)
        ids=[nn.index(SEGMENTS[b]) for b in CANONICAL_BODIES];valid=D['position_valid']
        codec_max=float(abs(D['frames'][...,:3,3][valid]-expected[:,ids][valid]).max(initial=0))
        assert codec_max<=1e-10
        public=native_public_readout(D,public_mapping(meta,m),m);np.savez_compressed(folder/'native_features.npz',time=D['time'],**public['features'],**public['geometry'])
        ra=resample_observations(R,D['time']);rk=resample_observations(dict(R,frames=K['target_transforms']),D['time'])
        receipt=dict(r,D=asset(folder/'D_canonical.npz'),native_inputs=refs,native_features=asset(folder/'native_features.npz'),frames=len(D['time']),
            time_support_s=[float(D['time'][0]),float(D['time'][-1])],D_minus_R_A=differences(D,ra),D_minus_R_K=differences(D,rk),
            outside_musculoskeletal_domain_frames=int(public['geometry']['outside_musculoskeletal_domain'].sum()),
            supersedes=oldref,rig_correction=asset(dest/'preregistration.json'),semantic_mapping_checked=True,
            encoding_roundtrip=dict(status='passed',position_max_m=codec_max),
            codec_loss_m=float(abs(pre[:len(D['time'])]-meta['native_positions']).max()) if m=='omnicontrol' else 0.)
        rr=write_new(folder/'conversion.json',receipt);rows.append(rr);native.append(audit_route(receipt,dest));changed.append(r['route'])
        print(r['route'],'passed',flush=True)
    assert len(rows)==256 and len(changed)==112
    write_new(dest/'conversion_acceptance.json',dict(records=rows,changed_routes=changed,routes=256,passed_routes=256,failed_routes=0,
        conversion_gate_passed=True,independent_native_records=native,old_trials_retained=True,parameters_retuned=False))
if __name__=='__main__':main()
