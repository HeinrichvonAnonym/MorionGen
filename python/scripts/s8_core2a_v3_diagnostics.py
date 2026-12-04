"""All-panel constraints and explicit missing-COP causes, without retuning."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import GRID,key
from s8_core2a_v3_predict import load_array


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json');rows=[];maxima={};missing={key(f,w):dict(gold_loaded_foot_frames=0,undefined_COP=0,optical_inactive=0,active_zero_load=0,records_with_missing=0) for f,w in GRID}
    reference_inactive_load=0;reference_loaded=0
    for source in reg['records']:
        if source['motion_id'] not in reg['prediction_motions']:continue
        require_actor(source['actor_id']);r=read(OUT/source['actor_id'].replace('/','__')/'prediction'/source['motion_id']/'result.json')
        rows.append(dict(actor_id=source['actor_id'],motion_id=source['motion_id'],constraints=r['constraints']))
        z=load_array(source['actor_id'],source['native_arrays']);pred=load_array(source['actor_id'],r['arrays'])
        bw=ANTHRO[source['actor_id']][0]*9.80665;eligible=z['eligible'];loaded=eligible[:,None]&(z['gold_lp10'][:,:,1]>.05*bw)
        reference_inactive_load+=int(np.sum(loaded&~z['optical_contact']));reference_loaded+=int(loaded.sum())
        for f,w in GRID:
            name=key(f,w);p=pred[name+'_lp10'];undefined=loaded&(~np.isfinite(p).all(2)|(p[:,:,1]<=1e-10))
            target=missing[name];target['gold_loaded_foot_frames']+=int(loaded.sum());target['undefined_COP']+=int(undefined.sum())
            target['optical_inactive']+=int(np.sum(undefined&~z['optical_contact']));target['active_zero_load']+=int(np.sum(undefined&z['optical_contact']))
            target['records_with_missing']+=int(undefined.any())
        for name,check in r['constraints'].items():
            target=maxima.setdefault(name,{k:0 for k in check if k!='numerical_zero_at_1e_9'})
            for k in target:target[k]=max(target[k],check[k])
    assert len(rows)==27
    passed=all(c['numerical_zero_at_1e_9'] for r in rows for c in r['constraints'].values())
    write(OUT/'physics_constraints.json',dict(records=rows,maxima=maxima,missing_COP=missing,
        reference_loaded_foot_frames=reference_loaded,reference_loaded_but_optically_inactive=reference_inactive_load,
        constraint_tolerance=1e-9,all_27_all_configurations_pass=passed,output_filter_passes=0))
    print('All 27 constraint gates:',passed,'; missing COP retained:',{k:v['records_with_missing'] for k,v in missing.items()},flush=True)
    if not passed:raise SystemExit(1)
