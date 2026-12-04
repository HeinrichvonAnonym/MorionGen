"""Match demands before solving, preserve feasible output without post-filtering."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v2_access import *
from motiogen.evalkit.alignment.core.s8_core2a_v2_predict import GRID,predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit
from motiogen.evalkit.alignment.core.s8_core2a_math import residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score


def load_array(actor,ref):
    require_actor(actor);verify(ref)
    with np.load(ref['path'],allow_pickle=False) as a:return {k:a[k] for k in a.files}


def run(row):
    sid=require_actor(row['actor_id']);dest=OUT/('han__'+sid)/'prediction'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    started=time.monotonic();z=load_array(row['actor_id'],row['native_arrays']);mass,height=ANTHRO[row['actor_id']]
    matched=inputs(z);outputs,diag=predict_arrays(matched,mass,height,[('physics',0.),*GRID])
    raw,rawdiag=predict_arrays(inputs(z,False),mass,height,[('physics',0.)])
    scores={};checks={};arrays={'time':z['time'],'eligible':z['eligible'],'joint_moments_lp10':matched['joint_moments']}
    support_count=np.sum(z['gold_tristate']==2,axis=1)
    for name,w in outputs.items():
        arrays[name+'_lp10']=w
        scores[name]={'lp10':{kind:score(w,z['gold_lp10'],z['time'],z['eligible'],mass,height,row['events'],mask)
            for kind,mask in [('all',None),('single',support_count==1),('double',support_count==2)]}}
        checks[name]=audit(w,z['polygons'],z['optical_contact'],z['eligible'])
    arrays['physics_raw']=raw['physics_0']
    file=dest/'predictions.npz';np.savez_compressed(file,**arrays)
    result=dict(actor_id=row['actor_id'],motion_id=row['motion_id'],original_group=row['original_group'],family=row['family'],
        source_frames=len(z['time']),evaluation_frames=int(z['eligible'].sum()),arrays=asset(file),source=row['native_receipt'],
        scores=scores,events=row['events'],event_source=row['event_receipt'],prediction_diagnostics=diag,raw_physics_diagnostics=rawdiag,
        constraints=checks,output_filter_passes=0,
        physics_matched=residual_metrics(z['required_lp10'],outputs['physics_0'],z['eligible']&np.isfinite(outputs['physics_0']).all((1,2)),mass,height),
        physics_raw=residual_metrics(z['required'],raw['physics_0'],z['eligible']&np.isfinite(raw['physics_0']).all((1,2)),mass,height),
        elapsed_seconds=time.monotonic()-started,**FLAGS)
    write(dest/'result.json',result);print(row['motion_id'],result['evaluation_frames'],round(result['elapsed_seconds'],2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--motions',nargs='*');a=p.parse_args()
    require_actor(a.actor);install_guard();reg=read(OUT/'registration.json');selected=a.motions or reg['prediction_motions']
    for row in reg['records']:
        if row['actor_id']==a.actor and row['motion_id'] in selected:run(row)
