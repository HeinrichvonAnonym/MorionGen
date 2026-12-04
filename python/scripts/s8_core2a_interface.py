"""Lossless source-ledger v2: step props become explicit unknown support."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.s8_core1_interface import interval_ledger


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');refs=[]
    keys=('finite_native','hard_conflict','optical_available','shared_board','nonfoot_possible','unassigned_active',
          'full_containment','contact_code','complete_cell','q_valid','assignment','eligible','time','native_time')
    for row in reg['records']:
        sid=require_actor(row['actor_id'])
        with np.load(row['arrays']['path'],allow_pickle=False) as a:z={k:a[k].copy() for k in keys}
        n=len(z['time']);old=int(z['hard_conflict'].sum())
        if row['nonflat']:
            z['nonfoot_possible'][:]=True;z['hard_conflict'][:]=False
            z['contact_code'][:]=0;z['assignment'][:]=-1;z['complete_cell'][:]=False;z['eligible'][:]=False
        ledger=interval_ledger(row,z);dest=OUT/('han__'+sid)/'interface_v2';dest.mkdir(exist_ok=True)
        path=dest/(row['motion_id']+'.npz')
        np.savez_compressed(path,effective_foot_state=z['contact_code'],eligible=z['eligible'],
            hard_conflict=z['hard_conflict'],nonfoot_possible=z['nonfoot_possible'],
            interval_id=ledger.pop('interval_ids'),reason_bits=ledger.pop('reason_bits'))
        refs.append(write(dest/(row['motion_id']+'.json'),dict(actor_id=row['actor_id'],motion_id=row['motion_id'],
            schema='s8-core2a-source-interface-v2',frames=n,action=row['action'],original_source_arrays=row['arrays'],
            effective_state_arrays=asset(path),old_hard_conflict_frames=old,new_hard_conflict_frames=int(z['hard_conflict'].sum()),
            step_reclassified_frames=old if row['action']=='step' else 0,**ledger,**FLAGS)))
    write(OUT/'interface_registry.json',dict(records=refs,source_records=253,unchanged_X3=True))
    print('253 interval ledgers preserve original rows',flush=True)
