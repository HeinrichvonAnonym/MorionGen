"""Pin existing native demand receipts; no raw acquisition or ID is rerun."""
import subprocess,sys
import numpy as np
import scipy
from motiogen.evalkit.alignment.s8_core2a_v3_access import *


def main():
    install_guard();old=read(V1/'registration.json');plan=read(V1/'execution_plan.json')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()=='521a797d260834805705051f7fd0cb27d2c3127f'
    protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_v3_protocol.json')
    write(OUT/'protocol_freeze.json',dict(protocol=protocol,baseline='521a797d',external_lock=True,**FLAGS))
    refs=[protocol,asset(V1/'registration.json'),asset(V1/'execution_plan.json'),
          asset(V1/'20261129_s8_core2a_han_xpred_and_propagation.summary.json'),asset(V1/'rigid_shoe_attachments.json')]
    records=[];eligible_count=0
    for source in old['records']:
        sid=require_actor(source['actor_id']);p=V1/('han__'+sid)/'native'/source['motion_id']/'result.json'
        native=read(p);ref=asset(p);refs.append(ref)
        row={**source,'native_receipt':ref,'native_arrays':native['arrays'],'native_scored_frames':native['scored_frames']}
        if native['scored_frames']:
            verify(native['arrays']);refs.append(native['arrays']);eligible_count+=1
        if source['motion_id'] in plan['prediction_motions']:
            previous=V1/('han__'+sid)/'scores'/(source['motion_id']+'.json');row['event_receipt']=asset(previous)
            row['events']=read(previous)['events'];refs.append(row['event_receipt'])
        records.append(row)
    routes=[]
    for actor in ACTORS:
        require_actor(actor)
        for ref in read(V1/actor.replace('/','__')/'propagation/index.json')['records']:
            prior=read(ref);assert prior['actor_id']==actor
            refs.extend([ref,prior['arrays']]);verify(prior['arrays'])
            route={k:prior[k] for k in ('actor_id','window_id','motion_id','label','family','native_hz','source_eligible_frames','common_kinematic_frames')}
            route.update(prior_receipt=ref,prior_arrays=prior['arrays'])
            if prior['label']!='R_K':
                p=Path(prior['arrays']['path']).parent/'native_receipt.json';native=read(p)
                refs.extend([asset(p),native['arrays']]);verify(native['arrays']);route['native_receipt']=asset(p);route['native_arrays']=native['arrays']
            routes.append(route)
    assert len(records)==253 and eligible_count==209 and len(routes)==144
    assert sum(r['label']!='R_K' for r in routes)==128 and len(plan['prediction_motions'])==27
    for model in old['models']:
        require_actor(model['actor_id']);refs.extend([model['parent'],model['model'],model['receipt']])
    frozen=[]
    for commit in ('ce86a76b','521a797d'):
        for name in subprocess.check_output(['git','diff-tree','--no-commit-id','--name-only','-r',commit],cwd=ROOT,text=True).splitlines():
            if name=='config/evalkit_osim_alignment_v1/active_architecture_v1.json':continue
            frozen.append(asset(ROOT/name))
    v2reg=read(V2/'registration.json');refs.extend(v2reg['inputs'])
    summary_name='20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json'
    assert (V2/summary_name).read_bytes()==(ROOT/'develop_logs/notes'/summary_name).read_bytes()
    refs.extend([asset(V2/'registration.json'),asset(V2/summary_name),asset(V2/'cross_validation.json'),asset(V2/'physics_constraints.json'),asset(V2/'joint_regression/pytest_results_accepted.xml')])
    for row in records:
        require_actor(row['actor_id'])
        if row['motion_id'] not in plan['prediction_motions']:continue
        p=V2/row['actor_id'].replace('/','__')/'prediction'/row['motion_id']/'result.json'
        r=read(p);verify(r['arrays']);row['v2_prediction']=asset(p);row['v2_prediction_arrays']=r['arrays']
        refs.extend([asset(p),r['arrays']])
    refs.extend(frozen);refs=list({r['path']:r for r in refs}.values())
    for ref in refs:verify(ref)
    write(OUT/'registration.json',dict(schema='s8-core2a-v3-inputs',records=records,routes=routes,models=old['models'],
        prediction_motions=plan['prediction_motions'],pilots=old['pilots'],inputs=refs,eligible_native_arrays=209,FK_native_arrays=128,
        protocol=protocol,frozen_prior_files=frozen,old_plan=asset(V1/'execution_plan.json'),new_native_ID_calls=0,new_K2_calls=0,external_lock=True,**FLAGS))
    write(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,
        opensim=read(X3/'environment.json')['opensim'],threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    print('SHA-verified reuse: 209 source / 128 FK native arrays; 253 rows / 27 predictions / 16 windows retained',flush=True)


if __name__=='__main__':main()
