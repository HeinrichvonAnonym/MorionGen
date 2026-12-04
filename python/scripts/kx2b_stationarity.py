"""Whole-interval optical drift disclosure, without changing quiet selection."""
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import ACTORS,read,write
from motiogen.evalkit.alignment.kx2b_runtime import FORCE as OUT
from motiogen.evalkit.alignment.core.s8_core1_math import runs, describe


if __name__=='__main__':
    actors=[]
    for actor in ACTORS:
        rows=[]
        for ref in read(OUT/actor.replace('/','__')/'source_audit/index.json')['records']:
            r=read(ref)
            if not r['arrays']:continue  # Explicit source failure remains in the full source ledger.
            with np.load(r['arrays']['path'],allow_pickle=False) as z:
                p=z['points'];quiet=z['quiet'];hold=z['static_hold'];t=z['time']
            for lo,hi in runs(quiet):
                good=np.isfinite(p[lo]).all(1)&np.isfinite(p[hi-1]).all(1)
                delta=p[hi-1,good]-p[lo,good]
                rows.append(dict(motion_id=r['motion_id'],family=r['family'],start=int(lo),end_exclusive=int(hi),
                    duration_s=float(t[hi-1]-t[lo]),common_endpoint_markers=int(good.sum()),
                    endpoint_displacement_m=describe(np.linalg.norm(delta,axis=1)),
                    mean_endpoint_translation_m=delta.mean(0).tolist() if len(delta) else [None]*3,
                    total_force_observable_frames=int(hold[lo:hi].sum())))
        actors.append(dict(actor_id=actor,intervals=rows,
            endpoint_displacement_p95_across_intervals_m=describe([r['endpoint_displacement_m']['p95'] for r in rows if r['endpoint_displacement_m']['p95'] is not None])))
    write(OUT/'stationarity_drift.json',dict(actors=actors,selection_changed=False,
        interpretation='1-second local stationarity is not zero whole-interval drift. Endpoint marker displacements are disclosed without a new acceptance threshold.'))
