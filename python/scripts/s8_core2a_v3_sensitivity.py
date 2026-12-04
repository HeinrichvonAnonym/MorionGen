"""Fixed candidate controls, matched inputs and no output filtering."""
import argparse,time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_v3_access import *
from motiogen.evalkit.alignment.s8_core1_models import mesh_vertices
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import inputs,audit
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score
from s8_core2a_v3_predict import load_array


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);a=p.parse_args();sid=require_actor(a.actor);install_guard()
    reg=read(OUT/'registration.json');cv=read(OUT/'cross_validation.json');assert cv['recommended_family'] is not None, 'no_finite_official_winner_downstream_not_authorized';family=cv['recommended_family'];weight=cv['final_development_weight'];name=key(family,weight)
    model=next(m for m in reg['models'] if m['actor_id']==a.actor);verify(model['model'])
    import xml.etree.ElementTree as ET
    tree=ET.parse(model['model']['path']);geometry=ROOT.parent/'.local/share/opensimcreator/resources/OpenSimCreator/geometry'
    mesh_refs=[]
    for side in ('l','r'):
        for part in ('calcn','toes'):
            for mesh in tree.findall('.//Body[@name="'+part+'_'+side+'"]//Mesh'):mesh_refs.append(asset(geometry/mesh.findtext('mesh_file')))
    write(OUT/('han__'+sid)/'sensitivity/mesh_inputs.json',dict(model=model['model'],files=mesh_refs))
    meshes=mesh_vertices(model['model']['path']);refs=[]
    for row in reg['records']:
        if row['actor_id']!=a.actor or row['motion_id'] not in reg['prediction_motions']:continue
        dest=OUT/('han__'+sid)/'sensitivity'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():refs.append(asset(dest/'result.json'));continue
        start=time.monotonic();z=load_array(a.actor,row['native_arrays']);inp=inputs(z);mass,height=ANTHRO[a.actor];bones=[]
        for side,s in enumerate(('l','r')):
            points=[]
            for offset,part in enumerate(('calcn','toes')):
                k=side*2+offset;points.append(np.einsum('nij,kj->nki',z['foot_rotation'][:,k],meshes[part+'_'+s])+z['foot_origin'][:,k,None])
            bones.append(np.concatenate(points,axis=1))
        maximum=max(b.shape[1] for b in bones)
        bones=np.stack([np.concatenate((b,np.repeat(b[:,:1],maximum-b.shape[1],axis=1)),axis=1) for b in bones],axis=1)
        arrays={};scores={};checks={}
        for label,mu,poly,floor in [('floor_0.001',.8,None,.001),('floor_0.005',.8,None,.005),('floor_0.01',.8,None,.01),('mu_0.5',.5,None,.005),('mu_1.2',1.2,None,.005),('bone_mu_0.8',.8,bones,.005)]:
            pred,diag=predict_arrays(inp,mass,height,[(family,weight)],mu,poly,f_floor=floor);w=pred[name];arrays[label]=w
            if label=='floor_0.005':
                main=read(OUT/('han__'+sid)/'prediction'/row['motion_id']/'result.json')
                prior=load_array(a.actor,main['arrays'])[name+'_lp10']
                np.testing.assert_allclose(w,prior,atol=1e-12,rtol=0,equal_nan=True)
            scores[label]=score(w,z['gold_lp10'],z['time'],z['eligible'],mass,height,row['events'])
            checks[label]=audit(w,z['polygons'] if poly is None else poly,z['optical_contact'],z['eligible'],mu)
        path=dest/'sensitivity.npz';np.savez_compressed(path,**arrays)
        refs.append(write(dest/'result.json',dict(actor_id=a.actor,motion_id=row['motion_id'],family=row['family'],scores=scores,constraints=checks,
            arrays=asset(path),floor_values=[.001,.005,.01],output_filter_passes=0,contact_rule='frozen optical contact held constant for geometry sensitivity',elapsed_seconds=time.monotonic()-start)))
        print('sensitivity',row['motion_id'],round(time.monotonic()-start,2),flush=True)
    write(OUT/('han__'+sid)/'sensitivity/index.json',dict(records=refs))
