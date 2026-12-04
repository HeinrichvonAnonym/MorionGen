"""Frozen X4.1 closure v2 on every registered Track B trajectory."""
import argparse
from motiogen.evalkit.alignment.kx2b_access import ACTORS,read,write,require_actor
from motiogen.evalkit.alignment.kx2b_runtime import DYNAMICS,FORCE,bind_io
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from s8_core2a_native import run as frozen_run

def main(actor,pilot=False):
    require_actor(actor);reg=read(DYNAMICS/'registration.json')
    model=next(x for x in reg['models'] if x['actor_id']==actor);details=read(model['receipt'])
    engine=NativeDemand(model['model']['path'],details['coordinate_names'])
    run=bind_io(frozen_run,DYNAMICS,X3=FORCE)
    for row in reg['records']:
        if row['actor_id']!=actor or pilot and row['motion_id'] not in reg['pilots']:continue
        if row['arrays'] is None:
            write(DYNAMICS/actor.replace('/','__')/'native'/row['motion_id']/'result.json',dict(actor_id=actor,motion_id=row['motion_id'],family=row['family'],
                source_frames=0,source_frame_denominator_unknown=True,source_eligible=0,scored_frames=0,native_failure_frames=0,domain_overshoot_frames=0,
                native_attempted=False,source_receipt=row['source_receipt'],unscored_reason='source_decode_failure_retained_in_source_denominator',arrays=None,branches={},elapsed_seconds=0))
            continue
        result=run(row,model,engine)
        print(row['motion_id'],result['scored_frames'],result['native_failure_frames'],round(result['elapsed_seconds'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args();main(a.actor,a.pilot)
