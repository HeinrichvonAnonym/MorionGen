"""Correct only evaluation-clock status metadata; fitted states/metrics unchanged.

Status 2 means interpolated, not solver-converged. Exact native unresolved status
0 is retained. Native fit trajectories and every numerical result remain frozen.
"""
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.s7_formats import arrays
from motiogen.evalkit.alignment.core.s7_metrics import interpolate_trajectory
ROOT=Path(__file__).resolve().parents[2]

def main():
    out=Path(read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json'))['output_root']);dest=out/'evaluation_status';dest.mkdir()
    rows=[];interpolated=exact_unresolved=0
    for ref in read(asset(out/'summary_reviewed/final_routes.json'))['records']:
        r=read(ref)
        if r['arm']=='A':rows.append(ref);continue
        native=arrays(read(r['fit'])['trajectory']);old=arrays(r['evaluation_trajectory']);new=interpolate_trajectory(native,old['time'])
        # Reuse assembled coupled q and native FK, do not evaluate or fit again.
        old.update({k:new[k] for k in ('solver_status','endpoint_solver_status','interpolated')})
        folder=dest/r['arm']/r['route'];folder.mkdir(parents=True);np.savez_compressed(folder/'evaluation_trajectory.npz',**old)
        for k,v in arrays(r['evaluation_trajectory']).items():
            if k!='solver_status':np.testing.assert_array_equal(old[k],v)
        interpolated+=int(old['interpolated'].sum());exact_unresolved+=int((old['solver_status']==0).sum())
        rows.append(write_new(folder/'result.json',dict(r,evaluation_trajectory=asset(folder/'evaluation_trajectory.npz'),
            evaluation_status_semantics='-1 no observation; 0 exact native unresolved; 1 exact native converged; 2 interpolated, not a solve',
            numerical_states_metrics_and_ID_unchanged=True,supersedes=ref)))
    write_new(out/'authoritative_routes.json',dict(records=rows,interpolated_evaluation_frames=interpolated,
        exact_unresolved_evaluation_frames=exact_unresolved,frames_removed=0,native_statuses_changed=0,metrics_changed=False))
if __name__=='__main__':main()
