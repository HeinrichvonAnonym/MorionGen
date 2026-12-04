"""Independent numerical cone checks; filtered displays are audited separately."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from motiogen.evalkit.alignment.core.s8_core2a_predict import GRID
from motiogen.evalkit.alignment.s8_core1_source import polygon_distance
from s8_core2a_predict import key


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');selected=set(read(OUT/'execution_plan.json')['prediction_motions']);rows=[]
    for row in reg['records']:
        if row['motion_id'] not in selected:continue
        require_actor(row['actor_id']);base=OUT/row['actor_id'].replace('/','__')
        n=read(base/'native'/row['motion_id']/'result.json');p=read(base/'prediction'/row['motion_id']/'result.json')
        with np.load(n['arrays']['path'],allow_pickle=False) as a:poly=a['polygons'];active=a['optical_contact'];eligible=a['eligible']
        checks={}
        with np.load(p['arrays']['path'],allow_pickle=False) as a:
            for f,w in [('physics',0.),*GRID]:
                for band in ('raw','lp10'):
                    name=key(f,w)+'_'+band;v=a[name];valid=eligible&np.isfinite(v).all((1,2));force,cop,free=wrench_components(v)
                    fn=force[:,:,1];radius=np.linalg.norm(poly[:,:,:,[0,2]]-cop[:,:,[0,2]][:,:,None],axis=-1).max(-1)
                    good=valid[:,None]&(fn>1e-8);distance=[]
                    for i,j in zip(*np.nonzero(good)):distance.append(polygon_distance(poly[i,j][:,[0,2]],cop[i,j,[0,2]]))
                    def high(x,mask):return float(np.max(x[mask],initial=0.))
                    checks[name]=dict(frames=int(valid.sum()),normal_violation_N=high(-fn,np.broadcast_to(valid[:,None],fn.shape)),
                        friction_violation_N=high(np.linalg.norm(force[:,:,[0,2]],axis=-1)-.8*fn,np.broadcast_to(valid[:,None],fn.shape)),
                        cop_outside_max_m=max(distance,default=0.),free_moment_bound_violation_Nm=high(abs(free[:,:,1])-.8*radius*fn,good),
                        inactive_wrench_max=high(np.max(abs(v),axis=-1),valid[:,None]&~active))
        rows.append(dict(actor_id=row['actor_id'],motion_id=row['motion_id'],checks=checks))
    write(OUT/'physics_constraints.json',dict(records=rows,nominal_mu=.8,filtered_outputs_not_assumed_cone_feasible=True))
    print('Physics audits',len(rows),flush=True)
