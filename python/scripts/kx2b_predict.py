"""Frozen J/L/physics kernels; gold is passed only to the scoring functions."""
import argparse
import time
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import OUT,ACTORS,ANTHRO,read,write,asset,verify,require_actor
from motiogen.evalkit.alignment.kx2b_runtime import DYNAMICS,FLAGS
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit
from motiogen.evalkit.alignment.core.s8_core2a_math import residual_metrics
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score,events

KERNELS=[('minimum_joint_moment_temporal',.0001),('legacy',0.),('physics',0.)]

def arrays(ref):
    verify(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}

def run(row):
    actor=row['actor_id'];require_actor(actor);parent=DYNAMICS/actor.replace('/','__')
    dest=parent/'prediction'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    native_ref=asset(parent/'native'/row['motion_id']/'result.json');native=read(native_ref);z=arrays(native['arrays'])
    mass,height=ANTHRO[actor];start=time.monotonic();matched=inputs(z)
    outputs,diag=predict_arrays(matched,mass,height,KERNELS)
    raw,rawdiag=predict_arrays(inputs(z,False),mass,height,[('physics',0.)])
    with np.load(row['arrays']['path'],allow_pickle=False) as source:quiet=source['quiet']
    ev=events(z['optical_contact'],z['eligible'],quiet,row['family']);support=(z['gold_tristate']==2).sum(1)
    scores={};positive={};constraints={};payload={'time':z['time'],'eligible':z['eligible'],'joint_moments_lp10':matched['joint_moments'],'physics_raw':raw['physics_0']}
    for name,w in outputs.items():
        payload[name+'_lp10']=w
        scores[name]={'lp10':{kind:score(w,z['gold_lp10'],z['time'],z['eligible'],mass,height,ev,mask) for kind,mask in [('all',None),('single',support==1),('double',support==2)]}}
        positive[name]=score(w,z['gold_lp10'],z['time'],z['eligible']&(z['required_lp10'][:,1]>0),mass,height,ev)
        constraints[name]=audit(w,z['polygons'],z['optical_contact'],z['eligible'])
    file=dest/'predictions.npz';np.savez_compressed(file,**payload)
    result=dict(actor_id=actor,motion_id=row['motion_id'],original_group=row['original_group'],family=row['family'],source_frames=len(z['time']),evaluation_frames=int(z['eligible'].sum()),
        arrays=asset(file),source=native_ref,scores=scores,positive_demand_diagnostic=positive,events=ev,prediction_diagnostics=diag,raw_physics_diagnostics=rawdiag,constraints=constraints,
        nonpositive_gold_loaded_foot_frames=int(np.sum(z['eligible'][:,None]&(z['required_lp10'][:,1,None]<=0)&(z['gold_lp10'][:,:,1]>.05*mass*9.80665))),
        output_filter_passes=0,predictor_input_keys=sorted(matched),
        physics_matched=residual_metrics(z['required_lp10'],outputs['physics_0'],z['eligible']&np.isfinite(outputs['physics_0']).all((1,2)),mass,height),
        physics_raw=residual_metrics(z['required'],raw['physics_0'],z['eligible']&np.isfinite(raw['physics_0']).all((1,2)),mass,height),elapsed_seconds=time.monotonic()-start,**FLAGS)
    write(dest/'result.json',result);print(row['motion_id'],result['evaluation_frames'],round(result['elapsed_seconds'],2),flush=True)
    return result

def schedule():
    reg=read(DYNAMICS/'registration.json');pilots=[]
    for name in reg['pilots']:
        row=next(r for r in reg['records'] if r['motion_id']==name);parent=DYNAMICS/row['actor_id'].replace('/','__')
        pilots.append((read(parent/'native'/name/'result.json'),read(parent/'prediction'/name/'result.json')))
    nc=max(n['elapsed_seconds']/n['source_frames'] for n,p in pilots);pc=max(p['elapsed_seconds']/max(1,p['evaluation_frames']) for n,p in pilots)
    candidates=sorted((r for r in reg['records'] if r['states'] and not r['nonflat'] and r['eligible_optical_frames']),key=lambda r:(r['actor_id'],r['motion_id']))
    reserve=1.25*(12000*nc+7*(12000+15000)*(pc/3)*2+60)
    def estimate(rows):return 1.25*(sum(r['frames'] for r in reg['records'] if r['states'])*nc+sum(r['eligible_optical_frames'] for r in rows)*pc+20)/2+reserve/2
    full=estimate(candidates);chosen=candidates;mode='full'
    if full>7200:
        mode='deterministic_panel';names=set()
        for actor in ACTORS:
            for family in ('static','walk','squat','jump','other'):
                group=[r for r in candidates if r['actor_id']==actor and r['family']==family]
                if group:names.add(group[0]['motion_id'])
        names.update(r['motion_id'] for r in candidates if r['family'] in ('walk','jump'))
        names.update(w['motion_id'] for w in read(OUT/'selected_panel.json')['windows'])
        chosen=[r for r in candidates if r['motion_id'] in names]
    write(DYNAMICS/'execution_plan.json',dict(mode=mode,prediction_motions=[r['motion_id'] for r in chosen],source_eligible_records=len(candidates),source_eligible_frames=sum(r['eligible_optical_frames'] for r in candidates),prediction_records=len(chosen),prediction_frames_estimate=sum(r['eligible_optical_frames'] for r in chosen),not_selected_motions=[r['motion_id'] for r in candidates if r not in chosen],native_seconds_per_frame=nc,prediction_seconds_per_frame_all_configurations=pc,conservative_full_seconds=full,conservative_selected_seconds=estimate(chosen),propagation_reserve_seconds=reserve,workers=2,margin=1.25,selected_without_score_access=True,all_walk_jump_in_panel=True,**FLAGS))
    print('timing schedule',mode,len(chosen),'full minutes',full/60,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor');p.add_argument('--pilot',action='store_true');p.add_argument('--schedule',action='store_true');a=p.parse_args()
    if a.schedule:schedule()
    else:
        require_actor(a.actor);reg=read(DYNAMICS/'registration.json');selected=reg['pilots'] if a.pilot else read(DYNAMICS/'execution_plan.json')['prediction_motions']
        for row in reg['records']:
            if row['actor_id']==a.actor and row['motion_id'] in selected:run(row)
