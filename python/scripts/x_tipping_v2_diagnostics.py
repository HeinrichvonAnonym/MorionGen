"""Expose native/grid contact inconsistency without changing scores or predictions."""
import numpy as np
from x_tipping_v2_access import *
from x_tipping_v2_geometry import CASES

def main():
    reg=read(OUT/'registration.json');rows=[]
    for r in reg['routes']:
        require_actor(r['actor_id']);dest=OUT/'runs'/r['window_id']/r['label']
        for name,kind,d in CASES:
            rec=read(dest/(name+'.json'))
            if not rec['flight'] or kind not in ('forward','lateral'):continue
            z=arrays(r['actor_id'],rec['arrays']);bad=z['eligible']&~z['active'].any(1)
            rows.append(dict(actor=r['actor_id'],window=r['window_id'],label=r['label'],family=r['family'],case=name,frames=np.flatnonzero(bad).tolist(),times=z['time'][bad].tolist(),minimum_sole_y_m=z['polygons'][bad,:,:,1].min((1,2)).tolist(),J_force_bw=z['J_force'][bad].tolist(),native_hover_frames=rec['hover_frames']))
    a=read(OUT/'analysis.json');result=dict(schema='x-tip-v2-grid-contact-limitations-v1',affected_frames=sum(len(r['frames']) for r in rows),affected_cases=len(rows),total=a['coverage']['total'],rows=rows,max_minimum_sole_y_m=max(max(r['minimum_sole_y_m']) for r in rows),
        peak_ground_correction_acceleration_mps2=max(r['ground_shift_acceleration_max_mps2'] for r in a['geometry']),
        interpretation='Native sample minima are preserved to roundoff. Linear interpolation of all sole vertices does not commute with min/contact classification, producing short false-flight intervals on the250Hz evaluation grid. Scores and all denominators remain unchanged; this is an unresolved engineering limitation, not evidence for physical infeasibility.',
        status='awaiting_user_choice_of_uniform_grid_rerun_or_diagnostic_delivery')
    write(OUT/'grid_contact_diagnostics.json',result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
