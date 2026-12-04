"""Evidence-tiered KX1 dynamics and all-body COM / actual mesh sole proxies."""
import numpy as np
from scipy.spatial import ConvexHull
from . import read,asset,write_new
from .models import context
from .stress import arrays
from ..core.target_kinematics import TargetFK,NativeTarget
from ..protocol_d_v2.anatomy import meshes,vec
from ..protocol_d_v2.evaluation import proxy_dynamics
from ..core.s8_core1_math import describe
from ..core.handoff_contract import FLAGS
from x_tipping_injection import signed_distance


def proxy_actor(run,actor):
    reg,row,dest=context(run,actor)
    cal=read(asset(dest/'calibration_result.json'));newmx=read(cal['mx'])
    domain=read(read(row['registration'])['model_contract'])
    modelrefs={'new':newmx['model'],'old':row['old_model']}
    nr=read(asset(dest/'native_result.json'));root=dest/'proxy';root.mkdir(exist_ok=False);results=[]
    engines={};geometry={}
    for label,ref in modelrefs.items():
        fk=TargetFK(ref,domain);native=NativeTarget(ref,fk.names)
        engines[label]=(fk,native)
        geometry[label]=[g for g in meshes(ref['path']) if g['body'].startswith(('calcn','toes'))]
    for index,record in enumerate(map(read,nr['records'])):
        md=root/f'record_{index:04d}';md.mkdir(exist_ok=False);branches={}
        for label,ref in modelrefs.items():
            z=arrays(record[label+'_K']['arrays']);fk,native=engines[label];names=list(native.bodies)
            weights=np.array([native.bodies[b].getMass() for b in names]);mass=float(weights.sum())
            local_com=np.array([vec(native.bodies[b].getMassCenter()) for b in names])
            n=len(z['time']);com=np.empty((n,3));sole=np.empty((n,2));outside=np.full(n,np.nan);active=np.zeros((n,2),bool)
            for first in range(0,n,256):
                T=native.evaluate(z['q'][first:first+256],names)
                c=np.einsum('nbij,bj->nbi',T[...,:3,:3],local_com)+T[...,:3,3]
                com[first:first+len(T)]=np.average(c,axis=1,weights=weights)
                footclouds=[]
                for side in ('l','r'):
                    parts=[]
                    for g in geometry[label]:
                        if not g['body'].endswith('_'+side):continue
                        b=names.index(g['body']);v=g['vertices'];v=v[ConvexHull(v).vertices]
                        parts.append(np.einsum('nij,vj->nvi',T[:,b,:3,:3],v)+T[:,b,None,:3,3])
                    footclouds.append(np.concatenate(parts,axis=1))
                for j,cloud in enumerate(footclouds):sole[first:first+len(T),j]=cloud[:,:,1].min(1)
                active[first:first+len(T)]=sole[first:first+len(T)]<=.02
                for j in range(len(T)):
                    use=active[first+j]
                    if not use.any() or not z['observed'][first+j]:continue
                    points=np.concatenate([footclouds[k][j] for k in np.flatnonzero(use)])[:,[0,2]]
                    outside[first+j]=signed_distance(points,com[first+j,[0,2]])
            path=md/(label+'_geometry.npz')
            with path.open('xb') as h:np.savez_compressed(h,time=z['time'],COM_m=com,sole_m=sole,active_proxy=active,
                COM_outside_m=outside,observed=z['observed'],source_break=z['source_break'])
            dynamics=proxy_dynamics(ref,fk,z,mass,md/(label+'_dynamics.json'))
            branches[label]=dict(geometry=asset(path),dynamics=dynamics,total_frames=n,observed_frames=int(z['observed'].sum()),
                inferred_support_frames=int(np.sum(active.any(1)&z['observed'])),unsupported_proxy_frames=int(np.sum(~active.any(1)&z['observed'])),
                COM_outside_proxy=describe(outside),COM_outside_frames=int(np.sum(outside>0)),sole_height_m=describe(sole),
                penetration_proxy_frames=int(np.sum((sole.min(1)<-.025)&z['observed'])),mass_kg=mass,
                actual_contact_truth=False,measured_force_truth=False,fall_verdict='UNVERIFIABLE_WITHOUT_CONTACT_AND_FORCE_TRUTH',**FLAGS)
        results.append(write_new(md/'result.json',dict(actor_id=actor,motion_id=record['motion_id'],branches=branches)))
        if index%20==0:print(actor,'PROXY',index+1,'/',len(nr['records']),flush=True)
    write_new(dest/'proxy_result.json',dict(actor_id=actor,records=results,complete=True,
        evidence_level='model_mass_properties_native_runnability_and_kinematic_COM_sole_proxies',
        mass_status=row['mass_status'],measured_load_closure='UNVERIFIABLE',actual_tipping='UNVERIFIABLE',qualification_promoted=False))
