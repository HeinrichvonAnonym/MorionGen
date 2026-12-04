"""Register exactly the three reviewed engineering changes; reuse all geometry."""
from pathlib import Path
import copy
import subprocess
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s7_v2_k2_core_fix')


def main():
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip().startswith('0605998f')
    oldref=asset(CFG/'s7_k2_fixed_actor_v1.json');old=read(oldref)
    cfg=dict(old,version='S7-v2',baseline='0605998ff368d57a1fbfc4fe072e5bfb7f5d9fa3',output_root=str(OUT),parent_protocol=oldref,
        position_initialization='current_D_geometry_v2',evaluation_interpolation='segment_PCHIP_C1_no_unwrap_no_extrapolation',
        conversion_new_window_position_RMS_gate_mm=20.,
        authorized_changes=['canonical_rig_basis_and_auxiliary_source_frames','position_only_current_D_3D_seed','evaluation_segment_PCHIP'],
        geometry_changes=0,solver_weight_changes=0,maximum_iterations=120)
    pref=write_new(CFG/'s7_k2_fixed_actor_v2.json',cfg)
    panel=read(asset(CFG/'s7_development_panel_v1.json'));panel=dict(panel,version='S7-v2',parent_panel=asset(CFG/'s7_development_panel_v1.json'))
    import json
    path=CFG/'s7_development_panel_v2.json';payload=json.dumps(panel,separators=(',',':'))+'\n';assert len(payload)<500000
    with path.open('x') as f:f.write(payload)
    prior=read(asset(Path(old['output_root'])/'capabilities_verified.json'));rows=[]
    for r in prior['entries']:
        cap=read(r['capability']);frozen=read(cap['freeze'])
        for k in ('model','mapping','attachment'):verify_asset(frozen[k])
        updated=dict(cap,protocol=pref)
        ref=write_new(OUT/'capabilities'/f'{r["actor_id"].replace("/","__")}_{r["arm"]}.json',updated)
        rows.append(dict(r,capability=ref))
    write_new(OUT/'capabilities.json',dict(entries=rows,protocol=pref,geometries_reused=True))
if __name__=='__main__':main()
