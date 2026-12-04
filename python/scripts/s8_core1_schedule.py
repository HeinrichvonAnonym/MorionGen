"""Deterministic source-qualified pilot and wall-time-only scheduling choice."""
import argparse
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import OUT, ACTORS, FLAGS, read, write, asset, install_guard
from motiogen.evalkit.alignment.core.s8_core1_math import runs


def candidates():
    rows=[]
    for actor in ACTORS:
        for ref in read(OUT/actor.replace('/','__')/'source_audit/index.json')['records']:
            r=read(ref)
            if not r.get('states') or not r.get('arrays'):continue
            with np.load(r['arrays']['path'],allow_pickle=False) as z:
                intervals=[[int(lo+27),int(hi-27)] for lo,hi in runs(z['eligible']) if hi-lo>54]
                count=sum(hi-lo for lo,hi in intervals)
            rows.append(dict(actor_id=actor,motion_id=r['motion_id'],family=r['family'],reference_frames=r['expected_frames'],source_common_frames=count,source_intervals=intervals,source_audit=ref))
    return sorted(rows,key=lambda r:(r['actor_id'],r['motion_id']))


def main(phase):
    install_guard()
    if phase=='pilot':
        rows=candidates();eligible=[r for r in rows if r['source_common_frames']>0];chosen=[];missing=[]
        for family in ('static','jump'):
            group=[r for r in eligible if r['family']==family]
            if group:chosen.append(group[0])
            else:missing.append(family)
        write(OUT/'closure_pilot_plan.json',dict(candidates=rows,pilot=chosen,missing_pilot_families=missing,
            source_qualified_records=len(eligible),source_common_frames=sum(r['source_common_frames'] for r in eligible),selection_before_ID=True,**FLAGS))
        for r in chosen:print(r['actor_id'],r['motion_id'],r['source_common_frames'])
    else:
        pilot=read(OUT/'closure_pilot_plan.json');rates=[];inits=[];receipts=[]
        for p in pilot['pilot']:
            ref=asset(OUT/p['actor_id'].replace('/','__')/'closure'/p['motion_id']/'result.json');r=read(ref);receipts.append(ref)
            rates.append(r['elapsed_seconds']/p['source_common_frames']);inits.append(r['initialization_seconds'])
        if not rates:raise ValueError('no_source_qualified_pilot')
        allrows=[r for r in pilot['candidates'] if r['source_common_frames']>0]
        # Conservative estimate: one worker, including per-record initialization,
        # even though the execution launcher permits two worker processes.
        estimate=1.25*(max(rates)*sum(r['source_common_frames'] for r in allrows)+max(inits)*len(allrows))
        selected=allrows if estimate<=7200 else []
        missing=[]
        for actor in ACTORS:
            for family in ('static','walk','squat','jump'):
                group=[r for r in allrows if r['actor_id']==actor and r['family']==family]
                if not group:missing.append(dict(actor_id=actor,family=family))
                elif estimate>7200:selected.append(group[0])
        write(OUT/'closure_execution_plan.json',dict(mode='full' if estimate<=7200 else 'deterministic_stratified_panel',
            predicted_wall_seconds_conservative=estimate,limit_seconds=7200,safety_multiplier=1.25,maximum_workers=2,
            eligible_records=len(allrows),eligible_common_frames=sum(r['source_common_frames'] for r in allrows),
            selected=selected,selected_motions=[r['motion_id'] for r in selected],pilot_receipts=receipts,
            missing_actor_family_cells=missing,selection_uses_residual=False,**FLAGS))
        print('estimate',estimate,'selected',len(selected),'eligible',len(allrows),'missing cells',missing)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','schedule']);main(p.parse_args().phase)
