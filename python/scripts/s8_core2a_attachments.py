"""One fixed optical-shoe attachment per actor, before defect experiments."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');actors=[]
    for actor in ACTORS:
        require_actor(actor);options=sorted([r for r in reg['records'] if r['actor_id']==actor and r['action'] in ('static','idling') and r['states']],
            key=lambda r:(r['action']!='static',r['motion_id']))
        for row in options:
            n=read(OUT/actor.replace('/','__')/'native'/row['motion_id']/'result.json')
            with np.load(n['arrays']['path'],allow_pickle=False) as a:
                with np.load(row['arrays']['path'],allow_pickle=False) as raw:quiet=raw['quiet']
                valid=quiet&a['optical_valid']&np.isfinite(a['foot_origin']).all((1,2))&np.isfinite(a['polygons']).all((1,2,3))
                if not valid.any():continue
                i=int(np.flatnonzero(valid)[0]);local={}
                for k,s in ((0,'l'),(2,'r')):local[s]=((a['polygons'][i,k//2]-a['foot_origin'][i,k])@a['foot_rotation'][i,k]).tolist()
                actors.append(dict(actor_id=actor,source_motion=row['motion_id'],source_frame=i,time_s=float(a['time'][i]),
                    native_receipt=asset(OUT/actor.replace('/','__')/'native'/row['motion_id']/'result.json'),
                    source_optical=row['arrays'],local_vertices_calcn=local,force_used=False,
                    policy='first lexical static then idling independent optical quiet row; rigid attachment only, no new scale or floor shift; source q from frozen R_K'))
                break
        else:raise ValueError('no_independent_shoe_attachment_'+actor)
    write(OUT/'rigid_shoe_attachments.json',dict(actors=actors,model_changes=0,defect_or_prediction_error_used=False))
    print('Four immutable optical shoe attachments',flush=True)
