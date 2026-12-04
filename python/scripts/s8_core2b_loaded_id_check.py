"""Independent native applied-load ID check of cached Newton--Euler closure."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_math import differentiate,interpolate_segments
from motiogen.evalkit.alignment.s8_core2b_source import table


def main():
    reg=read(OUT/'registration.json');rows=[]
    for subject in SUBJECTS:
        sid='subject'+str(subject);records=[r for r in reg['records'] if r['subject']==sid];m=next(m for m in reg['models'] if m['actor_id']=='opencap/'+sid)
        names,_,_=table(Path(records[0]['sources']['ik']['path']).read_bytes());e=NativeDemand(m['model']['path'],names[1:])
        for r in records:
            record=read(OUT/sid/r['motion']/'native.json');verify(record['arrays'])
            with np.load(record['arrays']['path'],allow_pickle=False) as z:
                t=z['source_time'];q=z['source_q'];valid=z['source_q_valid'];qd,qdd,_=differentiate(q,t,valid)
                ids=np.flatnonzero(valid&np.isfinite(qdd).all(1));ids=ids[[0,len(ids)//2,-1]]
                gold=interpolate_segments(z['force_time'],z['force_native_wrench'],np.ones(len(z['force_time']),bool),t)
                for i in ids:
                    generalized,f,moment=e.solve(q[i],qd[i],qdd[i],gold[i],t[i]);p=e.vec3(e.bodies['pelvis'].getTransformInGround(e.state).p())
                    actual=np.r_[f,moment+np.cross(p,f)];expected=z['source_required'][i]-gold[i].sum(0)
                    error=float(abs(actual-expected).max())
                    if error>1e-7:raise ValueError('native_external_load_identity')
                    rows.append(dict(subject=sid,motion=r['motion'],native_frame=int(i),time=float(t[i]),pelvis_generalized=generalized[e.root_indices].tolist(),physical_world_origin=actual.tolist(),identity_error=error))
    write(OUT/'loaded_ID_validation.json',dict(native_check_frames=len(rows),records=94,max_error=max(r['identity_error'] for r in rows),root_generalized_order=['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz'],rows=rows,force_application='Native PrescribedForce on source calcn L/R, world force and moment at world origin; gravity on, internal actuators off',zero_force_probe_only=False))
    print('native loaded ID checks',len(rows),'max',max(r['identity_error'] for r in rows),flush=True)


if __name__=='__main__':main()
