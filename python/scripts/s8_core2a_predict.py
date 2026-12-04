"""All fixed candidates; GT is accessed only by the separate scoring path."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_predict import solve,GRID,constraint_metrics
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass,runs,residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score,events


def key(f,w):return f+'_'+format(w,'g')


def predict_arrays(z,mass,height,configurations=GRID,mu=.8,polygons=None):
    """Intentionally accept a whitelist of geometry/demand fields, no GT."""
    allowed={'time','required','COM','joint_moments','joint_points','foot_subtree','polygons','optical_contact','optical_valid','evaluation_support'}
    if set(z)-allowed:raise ValueError('prediction_input_contains_nonwhitelisted_field')
    t=z['time'];poly=z['polygons'] if polygons is None else polygons
    valid=z['evaluation_support']&z['optical_valid']&np.isfinite(z['required']).all(1)
    outputs={key(f,w):np.full((len(t),2,6),np.nan) for f,w in configurations};failures={k:[] for k in outputs}
    kkt={k:0. for k in outputs};previous={k:None for k in outputs};last=-2
    for i in np.flatnonzero(valid):
        active=z['optical_contact'][i]
        if i!=last+1 or not np.array_equal(active,z['optical_contact'][last]):previous={k:None for k in outputs}
        for family,weight in configurations:
            name=key(family,weight)
            try:
                result,diagnostic=solve(z['required'][i],z['COM'][i],poly[i],active,z['joint_moments'][i],
                    z['joint_points'][i],z['foot_subtree'],mass,height,family,weight,mu,previous[name],t[i]-t[last] if last>=0 else None)
                outputs[name][i]=result;previous[name]=result;kkt[name]=max(kkt[name],diagnostic['kkt'])
            except Exception as exc:
                previous[name]=None
                if len(failures[name])<20:failures[name].append(dict(frame=int(i),reason=type(exc).__name__+': '+str(exc)))
        last=i
    return outputs,dict(kkt_max=kkt,failure_examples=failures,prediction_frames=int(valid.sum()))


def run(row):
    sid=require_actor(row['actor_id']);source=OUT/('han__'+sid)/'native'/row['motion_id']/'result.json'
    native=read(source);dest=OUT/('han__'+sid)/'prediction'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    started=time.monotonic();verify(native['arrays'])
    with np.load(native['arrays']['path'],allow_pickle=False) as data:z={k:data[k] for k in data.files}
    mass,height=ANTHRO[row['actor_id']]
    inputs={k:z[k] for k in ('time','required','COM','joint_moments','joint_points','foot_subtree','polygons','optical_contact','optical_valid')}
    inputs['evaluation_support']=z['eligible']
    outputs,diag=predict_arrays(inputs,mass,height,[('physics',0.),*GRID])
    with np.load(row['arrays']['path'],allow_pickle=False) as data:quiet=data['quiet']
    event_rows=events(z['optical_contact'],z['eligible'],quiet,row['family']);scores={};arrays={}
    for name,pred in outputs.items():
        finite=np.isfinite(pred).all((1,2));filtered,_=lowpass(pred,z['eligible']&finite,10)
        arrays[name+'_raw']=pred;arrays[name+'_lp10']=filtered
        scores[name]={}
        for bandwidth,w in (('raw',pred),('lp10',filtered)):
            support_count=np.sum(z['gold_tristate']==2,axis=1)
            scores[name][bandwidth]={kind:score(w,z['gold_'+bandwidth],z['time'],z['eligible'],mass,height,event_rows,mask)
                for kind,mask in [('all',None),('single',support_count==1),('double',support_count==2)]}
    # Physics-only 10 Hz demand feasibility is a separate no-behavior-prior solve.
    physics_inputs={**inputs,'required':z['required_lp10']}
    physics10,pdiag=predict_arrays(physics_inputs,mass,height,[('physics',0.)])
    arrays['physics_demand10']=physics10['physics_0']
    arrays['time']=z['time'];arrays['eligible']=z['eligible']
    path=dest/'predictions.npz';np.savez_compressed(path,**arrays)
    result=dict(actor_id=row['actor_id'],motion_id=row['motion_id'],original_group=row['original_group'],family=row['family'],
        source_frames=len(z['time']),evaluation_frames=int(z['eligible'].sum()),prediction_diagnostics=diag,
        arrays=asset(path),source=asset(source),scores=scores,events=event_rows,
        pure_physics_demand10=residual_metrics(z['required_lp10'],physics10['physics_0'],z['eligible']&np.isfinite(physics10['physics_0']).all((1,2)),mass,height),
        scoring_filter='Constrained native prediction and gold each receive one identical 10Hz pass; geometry-varying filtered outputs are not asserted pointwise cone-feasible. Physics-only demand10 lower bound is separate.',
        elapsed_seconds=time.monotonic()-started,**FLAGS)
    write(dest/'result.json',result);print(row['motion_id'],result['evaluation_frames'],round(result['elapsed_seconds'],3),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--motions',nargs='*');a=p.parse_args()
    require_actor(a.actor);install_guard();reg=read(OUT/'registration.json')
    selected=a.motions or read(OUT/'execution_plan.json')['prediction_motions']
    for r in reg['records']:
        if r['actor_id']==a.actor and r['motion_id'] in selected:run(r)
