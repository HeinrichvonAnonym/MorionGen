"""Only four actor identities and pinned kinematic windows enter this experiment."""
import numpy as np
from x_tipping_v2_access import *
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
TIP1=DISK/'outputs/20261201_x_tipping_injection_dev'

def source_route(reg,index):
    r=reg['routes'][index];require_actor(r['actor_id']);m=next(m for m in reg['models'] if m['actor_id']==r['actor_id'])
    verify(m['model']);verify(reg['contract']);fk=TargetFK(m['model'],read(reg['contract']))
    z=arrays(r['actor_id'],r['q']);sel=(z['time']>=r['bounds_s'][0]-1e-8)&(z['time']<=r['bounds_s'][1]+1e-8)
    data={k:z[k][sel] for k in ('q','time','observed','source_break','target_transforms')};data['source_break']=data['source_break'].copy();data['source_break'][0]=True
    data['valid']=data['observed']&np.isfinite(data['q']).all(1)
    if not data['valid'].all():raise ValueError('preflight_requires_explicit_invalid_segment_handling')
    local=next(a['local_vertices_calcn'] for a in read(V1/'rigid_shoe_attachments.json')['actors'] if a['actor_id']==r['actor_id']);local={k:np.asarray(v) for k,v in local.items()}
    return r,m,fk,data,local
