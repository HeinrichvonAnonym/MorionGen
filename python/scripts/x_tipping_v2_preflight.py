"""Pure geometry feasibility, before dynamics and before choosing any outcome."""
import numpy as np
from x_tipping_v2_inputs import *
from x_tipping_v2_geometry import inject,CASES

def main():
    reg=read(TIP1/'registration.json');rows=[]
    for i in range(len(reg['routes'])):
        r,m,fk,z,local=source_route(reg,i)
        for name,kind,d in CASES:
            if kind not in ('forward','lateral'):continue
            _,diag,geometry=inject(fk,z['q'],z['time'],z['valid'],z['source_break'],local,kind,d,alignment='none')
            rows.append(dict(route=i,actor=r['actor_id'],label=r['label'],window=r['window_id'],case=name,**diag))
        print(i,r['actor_id'],r['label'],flush=True)
    write(OUT/'preflight_unaligned.json',dict(rows=rows,all_target=all(r['target_reached'] for r in rows),max_XML_excess=max(r['XML_excess'] for r in rows),max_angle_jump=max(r['relative_rotation_jump_deg'] for r in rows)))
if __name__=='__main__':main()
