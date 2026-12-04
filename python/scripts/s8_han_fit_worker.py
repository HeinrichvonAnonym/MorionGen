"""S7-2 worker: D-only manifests, one fixed geometry and isolated route states."""
import argparse
import encodings.cp437  # NumPy ZIP filenames: load stdlib codec before sealing I/O.
from pathlib import Path
import time
import json
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.k2_fixed_actor import FixedActorSolver,RuntimeReadSeal
from motiogen.evalkit.alignment.core.han_fixed_actor import load_capability
from motiogen.evalkit.alignment.core.han_kxdev_access import require_actor as require_development,install_seal
from motiogen.evalkit.alignment.core.continuity_projection_v3_1 import audit_history
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS


def execute(plan_ref,actor,arm):
    require_development(actor);plan=read(plan_ref)
    if arm not in ('B','C') or plan['schema']!='s7-D-only-execution-v1':raise PermissionError('Unregistered experimental arm')
    gate=read(plan['stage1_gate'])
    if not gate['accepted']:raise PermissionError('S7-1 acceptance required')
    for ref in gate['runtime_implementation']:verify_asset(ref)
    group=next(g for g in plan['groups'] if g['actor_id']==actor and g['arm']==arm)
    jobs=[read(r) for r in group['jobs']]
    if any(set(j)!={'schema','route','actor_id','window_id','method','arm','D','capability','protocol','output'} for j in jobs):
        raise PermissionError('Non-D field in runtime manifest')
    if any(j['actor_id']!=actor or j['arm']!=arm for j in jobs):raise PermissionError('Mixed actor or arm')
    first=jobs[0];cap=load_capability(first['capability'],actor_id=actor,window_id=first['window_id'],method=first['method'],protocol_ref=first['protocol'])
    if any(j['capability']!=first['capability'] or j['protocol']!=first['protocol'] for j in jobs):raise PermissionError('Per-route geometry change')
    solver=FixedActorSolver(cap,first['method']);records=[];ledgers={};start=time.monotonic()
    guard=RuntimeReadSeal([j['D']['path'] for j in jobs])
    with guard:
        for job in jobs:
            verify_asset(job['D'])
            with np.load(job['D']['path'],allow_pickle=False) as z:r={k:z[k] for k in z.files}
            if set(r)!={'time','frames','position_valid','rotation_valid'}:raise PermissionError('D schema contains undeclared field')
            records.append(r)
        for tick in range(max(len(r['time']) for r in records)):
            active=[i for i,r in enumerate(records) if tick<len(r['time'])]
            current={k:np.stack([records[i][k][tick] for i in active]) for k in records[0]}
            batch=solver.step_routes([jobs[i]['route'] for i in active],[jobs[i]['window_id'] for i in active],[jobs[i]['method'] for i in active],current)
            for j,i in enumerate(active):
                if i not in ledgers:ledgers[i]={k:np.empty((len(records[i]['time']),)+v.shape[1:],dtype=v.dtype) for k,v in batch.items()}
                for k,v in batch.items():ledgers[i][k][tick]=v[j]
            if tick%25==0:print(json.dumps(dict(actor=actor,arm=arm,tick=tick,seconds=time.monotonic()-start)),flush=True)
    solver.close();receipts=[]
    for i,job in enumerate(jobs):
        dest=Path(job['output']);dest.mkdir(parents=True,exist_ok=False)
        ledger=ledgers[i];ledger.update(time=records[i]['time'],coordinate_names=np.array(solver.projector.fk.names))
        history=audit_history(ledger);path=dest/'trajectory.npz';np.savez_compressed(path,**ledger)
        receipts.append(write_new(dest/'result.json',dict(schema='k2-fixed-actor-result-v1',route=job['route'],actor_id=actor,arm=arm,
            method=job['method'],window_id=job['window_id'],input=job['D'],capability=job['capability'],cache_identity=cap.identity,
            trajectory=asset(path),history=history,frames=len(ledger['time']),converged=int((ledger['solver_status']==1).sum()),
            unresolved=int((ledger['solver_status']==0).sum()),no_observation=int((ledger['solver_status']==-1).sum()),
            model=solver.projector.freeze['model'],head_attachment=solver.projector.freeze['attachment'],
            source_files_read=sorted(set(e['path'] for e in guard.opens)),reference_reads=0,models_updated=0,candidates=1,maximum_iterations=120,
            elapsed_group_seconds=time.monotonic()-start,**FLAGS)))
    write_new(Path(plan['output_root'])/'fit_groups'/f'{actor.replace("/","__")}_{arm}.json',dict(actor_id=actor,arm=arm,records=receipts,
        seconds=time.monotonic()-start,read_seal_denials=guard.denials,only_D_arrays_opened_inside_fit=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--actor',required=True);p.add_argument('--arm',required=True)
    a=p.parse_args();require_development(a.actor);install_seal();execute(asset(a.plan),a.actor,a.arm)
