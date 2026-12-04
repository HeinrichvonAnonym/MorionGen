"""Four Han KX-dev actors; three-action freeze and unchanged v3.3 projection."""
from pathlib import Path
import argparse,copy,json,time
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import require_actor,install_seal
from motiogen.evalkit.alignment.core.han_actor_projection import calibrate,calibrate_nonfoot_frames,freeze_readout
from motiogen.evalkit.alignment.han_projection_source import HanProjectionSource
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import ContinuityProjector,source_events,REASONS
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import audit_history,native_audit_source
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.core.actor_projection_v2 import measure,summary
from motiogen.evalkit.alignment.core.continuity_audit_v3_1 import jumps
from motiogen.evalkit.alignment.core.s7_metrics import dynamics
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
from motiogen.evalkit.alignment.projection_sources_temporal import ArrivalCursor,current_batch
from s8_han_prepare import OUT

def context(actor,phase):
    require_actor(actor);regref=asset(OUT/'registration.json');reg=read(regref);cfg=read(reg['protocol'])
    for ref in reg['s7_implementation']:verify_asset(ref)
    dest=OUT/actor.replace('/','__');dest.mkdir(exist_ok=True)
    source=HanProjectionSource(regref,actor,dest/(phase+'_access.jsonl'))
    return regref,reg,cfg,dest,source

def calibration(actor):
    rr,reg,cfg,dest,source=context(actor,'calibration')
    expected=[m['motion_id'] for m in source.actor['motions'] if m['role']=='calibration']
    records=[source.load(m) for m in expected]
    geometry=calibrate(source.access,source,records,dest/'calibration_geometry')
    settings=copy.deepcopy(reg);settings['solver']['maximum_iterations']=24;p=Projector(geometry,settings)
    for index,r in enumerate(records):
        frames=[]
        for lo in range(0,len(r['time']),256):
            part={k:v[lo:lo+256] if isinstance(v,np.ndarray) and len(v)==len(r['time']) else v for k,v in r.items()}
            _,T,_,_,_=p.solve(part);frames.append(T)
        r['v1_target']=np.concatenate(frames)
        np.savez_compressed(dest/f'calibration_template_{index}.npz',time=r['time'],target_transforms=r['v1_target'])
    conventions=calibrate_nonfoot_frames(records,expected)
    freeze=freeze_readout(dest/'target',actor,geometry,conventions,rr)
    write_new(dest/'selected_freeze.json',freeze);write_new(dest/'foot_proxy_definition.json',source.proxy)
    write_new(dest/'canonical_source_features.json',source.mapping)
    source.verify_inputs();print(actor,'frozen',flush=True)

def solve(actor):
    rr,reg,cfg,parent,source=context(actor,'solve');freeze=read(asset(parent/'selected_freeze.json'));source.enable_evaluation(freeze)
    p=Projector(freeze,reg);solver=ContinuityProjector(p,cfg['continuity_protocol']);dest=parent/'solve';dest.mkdir(exist_ok=False)
    cursors=[ArrivalCursor(source.load(m['motion_id']),{}) for m in source.actor['motions']]
    buffers={};start=time.monotonic();count=0
    for tick in range(max(c.count for c in cursors)):
        active,current=current_batch(cursors,tick);batch=solver.step([c.motion_id for c in active],current)
        for i,c in enumerate(active):
            if c.motion_id not in buffers:buffers[c.motion_id]={k:np.empty((c.count,)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
            for k,v in batch.items():buffers[c.motion_id][k][tick]=v[i]
        count+=len(active)
        if tick%256==0:print(json.dumps(dict(actor=actor,tick=tick,frames=count,seconds=time.monotonic()-start)),flush=True)
    refs=[]
    for i,c in enumerate(cursors):
        r,_=c.completed();ledger=buffers[c.motion_id];ledger.update(time=r['time'],coordinate_names=np.array(p.fk.names))
        events=source_events(r)
        for k,v in events.items():np.testing.assert_array_equal(ledger[k],v)
        history=audit_history(ledger);path=dest/f'record_{i:03d}.npz';np.savez_compressed(path,**ledger)
        refs.append(write_new(dest/f'record_{i:03d}.json',dict(actor_id=actor,motion_id=c.motion_id,role=c.role,frames=c.count,states=asset(path),history=history)))
    source.verify_inputs()
    write_new(dest/'result.json',dict(actor_id=actor,freeze=freeze,records=refs,frames=count,elapsed_seconds=time.monotonic()-start,candidates=1,maximum_iterations=120,models_updated=0))

def audit(actor):
    rr,reg,cfg,parent,source=context(actor,'audit');freeze=read(asset(parent/'selected_freeze.json'));source.enable_evaluation(freeze)
    p=Projector(freeze,reg);dest=parent/'audit';dest.mkdir(exist_ok=False);native=NativeAudit(p,dest);probe=NativeDynamicsProbe(p.freeze['model'],p.fk.names)
    run=read(asset(parent/'solve/result.json'));parts=[];roles=[];refs=[];unresolved=[]
    for i,ref in enumerate(run['records']):
        row=read(ref);r=source.load(row['motion_id']);verify_asset(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in z.files}
        events=source_events(r)
        for k,v in events.items():np.testing.assert_array_equal(ledger[k],v)
        na=native.record(native_audit_source(r,ledger),ledger);v=measure(r,ledger,p,source.proxy);q=ledger['q']
        deep=np.any([abs(q[:,p.fk.index['knee_angle_'+s]]-np.deg2rad(140))<=1e-8 for s in ('l','r')],axis=0)
        v.update(knee_below_140=~deep,knee_at_140=deep,all_free_interior=~v['domain_bound_limited'])
        for s in ('l','r'):v['standing_'+s]=(q[:,p.fk.index['knee_angle_'+s]]<=np.deg2rad(15))&(abs(q[:,p.fk.index['hip_flexion_'+s]])<=np.deg2rad(15))
        path=dest/f'errors_{i:03d}.npz';np.savez_compressed(path,time=r['time'],**v);parts.append(v);roles.extend([row['role']]*len(q))
        dyn=dynamics(probe,ledger,dest/f'dynamics_{i:03d}.npz')
        bad=np.flatnonzero(ledger['solver_status']==0)
        unresolved.extend(dict(motion_id=row['motion_id'],frame=int(j),time=float(r['time'][j]),gradient=float(ledger['projected_gradient'][j])) for j in bad)
        bits=ledger['source_break_reasons']
        refs.append(write_new(dest/f'record_{i:03d}.json',dict(row,errors=asset(path),native_audit=na['audit'],dynamics=dyn,jumps=jumps(ledger),
            source_audit=dict(source_breaks=int(ledger['source_break'].sum()),reasons={k:int(np.sum((bits&(1<<j))!=0)) for j,k in enumerate(REASONS)}))))
        print(json.dumps(dict(actor=actor,motion=row['motion_id'],frames=len(q),unresolved=len(bad),native=na['audit']['canonical_position_max_m'],dynamics=dyn['root_force_peak_N'])),flush=True)
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};roles=np.array(roles);scopes={}
    for role in ('calibration','validation'):
        mask=roles==role;scopes[role]=dict(all=summary(data,mask),domain={k:summary(data,mask&data[k]) for k in ('knee_below_140','knee_at_140','all_free_interior')},standing={s:summary(data,mask&data['standing_'+s]) for s in ('l','r')})
    source.verify_inputs();u=write_new(dest/'unresolved.json',dict(actor_id=actor,frames=unresolved))
    write_new(dest/'result.json',dict(actor_id=actor,freeze=freeze,frames=len(roles),records=refs,scopes=scopes,unresolved=u,unresolved_count=len(unresolved),geometry_updates=0,**FLAGS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibration','solve','audit']);p.add_argument('--actor',required=True);a=p.parse_args()
    require_actor(a.actor);denied=install_seal();globals()[a.phase](a.actor);assert not denied
