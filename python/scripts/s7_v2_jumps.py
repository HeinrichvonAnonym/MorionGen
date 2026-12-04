"""Read-only original native-coordinate wrap and residual-alert provenance."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.s7_formats import arrays
ROOT=Path(__file__).resolve().parents[2]

def main(current=False):
    cfg=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json'));out=Path(cfg['output_root']);old=Path(read(cfg['parent_protocol'])['output_root'])
    rows=[];alerts=[]
    index=out/'summary/final_routes.json' if current else old/'authoritative_routes.json'
    for ref in read(asset(index))['records']:
        row=read(ref)
        if row['arm']!='C':continue
        fit=read(row['fit']);z=arrays(fit['trajectory']);D=arrays(fit['input']);names=z['coordinate_names'].tolist()
        ids=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]
        jumps=abs(np.degrees(np.diff(z['q'][:,ids],axis=0)));flat=np.unravel_index(np.argmax(jumps),jumps.shape);frame,k=flat;coord=names[ids[k]]
        i=int(frame)+1;value=float(jumps[flat])
        if current or value>180 or row['native_clock_dynamics']['alarm_10kN']:
            valid=D['rotation_valid'][i]&D['rotation_valid'][i-1]
            rot=Rotation.from_matrix(D['frames'][i-1,valid,:3,:3].transpose(0,2,1)@D['frames'][i,valid,:3,:3]).magnitude()
            entry=dict(route=row['route'],actor_id=row['actor_id'],coordinate=coord,frame=i,times=z['time'][i-1:i+1].tolist(),
                values_deg=np.degrees(z['q'][i-1:i+1,ids[k]]).tolist(),jump_deg=value,previous_status=int(z['solver_status'][i-1]),status=int(z['solver_status'][i]),
                warm_start=bool(z['warm_start'][i]),source_break=bool(z['source_break'][i]),observed_source_max_SO3_step_deg=float(np.degrees(rot).max(initial=0)),
                source_rotation_mask_changed=bool(np.any(D['rotation_valid'][i]!=D['rotation_valid'][i-1])),
                native_root_force_peak_N=row['native_clock_dynamics']['root_force_peak_N'],evidence=ref)
            rows.append(entry)
            if row['native_clock_dynamics']['alarm_10kN']:alerts.append(entry)
    write_new(out/('v2_wrap_and_native_alert_audit.json' if current else 'v1_wrap_and_native_alert_audit.json'),dict(rows=rows,C_native_alarm_routes=len(alerts),alerts=alerts,
        ranges_changed=False,coordinates_unwrapped=False,maximum_jump=max(rows,key=lambda r:r['jump_deg'])))
    print('alerts',len(alerts),'maximum',max(rows,key=lambda r:r['jump_deg']))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--current',action='store_true');a=p.parse_args();main(a.current)
