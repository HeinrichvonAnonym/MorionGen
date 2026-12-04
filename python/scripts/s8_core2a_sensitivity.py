"""Fixed selected-candidate friction and bare-bone support controls."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.s8_core1_models import mesh_vertices
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score
from s8_core2a_predict import predict_arrays,key


def main(actor):
    sid=require_actor(actor);install_guard();reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json')
    family,weight=cv['recommended_family'],cv['final_development_weight'];name=key(family,weight)
    selected=set(read(OUT/'execution_plan.json')['prediction_motions']);model=next(m for m in reg['models'] if m['actor_id']==actor)
    meshes=mesh_vertices(model['model']['path']);refs=[]
    for row in reg['records']:
        if row['actor_id']!=actor or row['motion_id'] not in selected:continue
        base=OUT/('han__'+sid);dest=base/'sensitivity'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():refs.append(asset(dest/'result.json'));continue
        started=time.monotonic();native=read(base/'native'/row['motion_id']/'result.json')
        original=read(base/'scores'/f"{row['motion_id']}.json")
        with np.load(native['arrays']['path'],allow_pickle=False) as data:z={k:data[k] for k in data.files}
        inp={k:z[k] for k in ('time','required','COM','joint_moments','joint_points','foot_subtree','polygons','optical_contact','optical_valid')}
        inp['evaluation_support']=z['eligible'];mass,height=ANTHRO[actor];arrays={};results={}
        bones=[]
        for side,s in enumerate(('l','r')):
            points=[]
            for offset,part in enumerate(('calcn','toes')):
                k=side*2+offset
                points.append(np.einsum('nij,kj->nki',z['foot_rotation'][:,k],meshes[part+'_'+s])+z['foot_origin'][:,k,None])
            bones.append(np.concatenate(points,axis=1))
        maximum=max(p.shape[1] for p in bones)
        bones=np.stack([np.concatenate((p,np.repeat(p[:,:1],maximum-p.shape[1],axis=1)),axis=1) for p in bones],axis=1)
        for label,mu,poly in [('mu_0.5',.5,None),('mu_1.2',1.2,None),('bone_mu_0.8',.8,bones)]:
            pred,diag=predict_arrays(inp,mass,height,[(family,weight)],mu,poly)
            raw=pred[name];lp,_=lowpass(raw,z['eligible']&np.isfinite(raw).all((1,2)),10)
            arrays[label+'_raw']=raw;arrays[label+'_lp10']=lp
            results[label]=dict(diagnostics=diag,raw=score(raw,z['gold_raw'],z['time'],z['eligible'],mass,height,original['events']),
                lp10=score(lp,z['gold_lp10'],z['time'],z['eligible'],mass,height,original['events']))
        file=dest/'sensitivity.npz';np.savez_compressed(file,**arrays)
        refs.append(write(dest/'result.json',dict(actor_id=actor,motion_id=row['motion_id'],family=row['family'],
            candidate=dict(family=family,weight=weight),scores=results,arrays=asset(file),elapsed_seconds=time.monotonic()-started)))
        print('sensitivity',row['motion_id'],round(time.monotonic()-started,2),flush=True)
    write(OUT/('han__'+sid)/'sensitivity/index.json',dict(records=refs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);a=p.parse_args();main(a.actor)
