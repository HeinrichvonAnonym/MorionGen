"""Exact certificate for zero-demand safety versus loaded-reference COP."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import GRID,key
from s8_core2a_v3_predict import load_array


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');rows=[];examples=[];remaining={key(f,w):0 for f,w in GRID}
    for source in reg['records']:
        actor=source['actor_id'];require_actor(actor)
        if source['motion_id'] not in reg['prediction_motions']:continue
        z=load_array(actor,source['native_arrays']);bw=ANTHRO[actor][0]*9.80665;eligible=z['eligible']
        p=OUT/actor.replace('/','__')/'prediction'/source['motion_id']/'result.json';result=read(p)
        pred=load_array(actor,result['arrays']);negative=eligible&(z['required_lp10'][:,1]<=0)
        loaded=eligible[:,None]&(z['gold_lp10'][:,:,1]>.05*bw)
        conflict=negative[:,None]&loaded;active=z['optical_contact']
        missing={}
        for family,weight in GRID:
            name=key(family,weight);w=pred[name+'_lp10']
            np.testing.assert_array_equal(w[negative],np.zeros((int(negative.sum()),2,6)))
            undefined=loaded&(~np.isfinite(w).all(2)|(w[:,:,1]<=1e-10))
            missing[name]=int(undefined.sum());remaining[name]+=int(np.sum(undefined&~conflict))
        rows.append(dict(actor_id=actor,motion_id=source['motion_id'],family=source['family'],eligible_frames=int(eligible.sum()),
            nonpositive_demand_frames=int(negative.sum()),conflicting_frames=int(conflict.any(1).sum()),
            conflicting_foot_frames=int(conflict.sum()),conflicting_active_foot_frames=int(np.sum(conflict&active)),
            missing_COP=missing,source=source['native_arrays'],prediction=asset(p)))
        for i,foot in zip(*np.nonzero(conflict)):
            examples.append(dict(actor_id=actor,motion_id=source['motion_id'],frame=int(i),foot=int(foot),time_s=float(z['time'][i]),
                optical_active=bool(active[i,foot]),raw_required_vertical_bw=float(z['required'][i,1]/bw),
                lp10_required_vertical_bw=float(z['required_lp10'][i,1]/bw),gold_foot_vertical_bw=float(z['gold_lp10'][i,foot,1]/bw),
                all_configurations_predicted_vertical_bw=0.))
    assert len(rows)==27
    total=dict(records=27,conflicting_records=sum(r['conflicting_foot_frames']>0 for r in rows),
        nonpositive_demand_frames=sum(r['nonpositive_demand_frames'] for r in rows),
        conflicting_frames=sum(r['conflicting_frames'] for r in rows),conflicting_foot_frames=len(examples),
        conflicting_active_foot_frames=sum(r['conflicting_active_foot_frames'] for r in rows))
    write(OUT/'nonpositive_demand_conflicts.json',dict(schema='s8-core2a-v3-rule-conflict-certificate',totals=total,
        rows=rows,examples=examples,unexplained_missing_COP=remaining,
        proof='Any loaded gold foot on a required_y<=0 frame receives exactly zero predicted normal force by the requested safety rule. Its COP is undefined; unchanged score makes the whole record normalized_error None. Each actor OOF record appears once, so any such record prevents finite OOF ranking for every family.',
        scoring_rules_changed=False,frames_excluded=0,external_lock=True,**FLAGS))
    print('Safety/COP conflict certificate:',total,'other missing:',remaining,flush=True)
