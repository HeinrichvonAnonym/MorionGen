#!/usr/bin/env python
"""Verify algebraic approved-ROM chains against independent native OpenSim FK."""
from __future__ import annotations
import argparse
from itertools import product
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.model_resources import model_path
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.rom.exact_rotation import reduce_chain,forward,distance,membership,segment_basis,feature_rotation
from motiogen.evalkit.rom.gold import Rig,kinematic_copy
from osim_alignment import environment


def register(config,output):
    cfg=json.loads(config.read_text());gold_path=ROOT/cfg['gold'];gold=json.loads(gold_path.read_text());objects=[]
    paths={config,gold_path,ROOT/cfg['signoff'],Path(__file__),ROOT/'python/scripts/osim_alignment.py',
           ROOT/'utils/motiogen/model_resources.py',ROOT/'utils/motiogen/config.py',ROOT/'config/biomechanics_models.json'}
    paths.update((ROOT/'utils/motiogen/evalkit/rom').glob('*.py'))
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.add(ROOT/'utils/motiogen/evalkit/k/constraints.py')
    for obj in cfg['objects']:
        spec=gold['models'][obj['gold_model']];p=model_path(spec['registry']);ref=asset(p)
        if ref['sha256']!=spec['sha256']:raise ValueError('Approved reference model identity changed')
        drivers=spec['sides'][obj['side']]['drivers'][obj['feature']]
        definition=reduce_chain(p,obj['proximal'],obj['distal'],drivers,spec.get('range_overrides_deg'))
        copy=kinematic_copy(p,output.with_name(output.stem+'_models')/(obj['feature']+'_'+obj['side']))
        rig=Rig(copy,spec);side=spec['sides'][obj['side']]
        hinge=side['elbow_coordinate' if obj['feature']=='shoulder' else 'knee_coordinate']
        rig.neutral();rig.set({**dict.fromkeys(drivers,0.),hinge:np.radians(side['flexed_deg'][obj['feature']])})
        definition.update(feature_basis_at_zero=segment_basis(*rig.ball(obj['feature'],obj['side'])).tolist(),
            feature_side=obj['side'],feature_basis_origin='Approved gold model at zero driver coordinates and the approved flexed distal hinge; no actor data or K fit')
        objects.append(dict(obj,model=ref,spec=spec,definition=definition));paths.add(p)
        paths.add(copy)
    refs=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','config','python'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'exact-ROM-rotation-validation-v1','config':cfg,'objects':objects,'identity':refs,
        'environment':environment(),'reference':'Approved source OSIM evaluated at independently prescribed coordinates',
        'k_fit_used':False,'k2_0_allowed':False})
    print('registered',[(o['feature'],o['side'],len(o['definition']['original_factors']),len(o['definition']['factors'])) for o in objects],flush=True)


def check(registration):
    r=json.loads(registration.read_text())
    if r['environment']!=environment():raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def validate(registration,output):
    r=check(registration);output.mkdir(parents=True,exist_ok=False);results=[]
    cfg=r['config'];precision=numerical_precision(**cfg['numerical_budget']);eps=precision.rotation_rad
    for obj in r['objects']:
        label=obj['feature']+'_'+obj['side'];d=obj['definition'];b=np.array(d['bounds_rad'])
        rig=Rig(kinematic_copy(obj['model']['path'],output/'models'/label),obj['spec'])
        rng=np.random.default_rng(cfg['seed']);random=rng.uniform(b[:,0],b[:,1],(cfg['random_states'],3))
        corners=np.array(list(product(*b)));center=b.mean(1)
        probes=list(random)+list(corners);labels=['random']*len(random)+['corner']*len(corners)
        for i in range(3):
            for edge,sign in ((0,-1),(1,1)):
                for displacement in (0.,-cfg['boundary_step_rad'],cfg['boundary_step_rad']):
                    q=center.copy();q[i]=b[i,edge]+sign*displacement;probes.append(q);labels.append('boundary')
        q=np.asarray(probes);native=[];features=[]
        side=obj['spec']['sides'][obj['side']]
        hinge=side['elbow_coordinate' if obj['feature']=='shoulder' else 'knee_coordinate']
        hinge_value=np.radians(side['flexed_deg'][obj['feature']])
        # Source coordinates outside range are intentional probes. Disable
        # OpenSim's automatic clamping so the raw response remains observable.
        for name in d['drivers']:rig.coords.get(name).setClamped(rig.state,False)
        for values in q:
            rig.neutral();rig.set({**dict(zip(d['drivers'],values)),hinge:hinge_value})
            native.append(rig.rotation(obj['proximal']).T@rig.rotation(obj['distal']))
            features.append(feature_rotation(d,*rig.ball(obj['feature'],obj['side'])))
        native=np.asarray(native);features=np.asarray(features);pred=forward(d,q);err=distance(pred,native)
        feature_error=distance(features,native)
        rows=[]
        for i,(values,rotation,group) in enumerate(zip(q,features,labels)):
            verdict=membership(d,rotation,eps)
            known_inside=bool(np.all(values>=b[:,0]) and np.all(values<=b[:,1]))
            rows.append({'index':i,'group':group,'source_coordinates_rad':values.tolist(),
                         'known_in_domain':known_inside,'verdict':verdict,'forward_error_rad':float(err[i])})
        false_reject=[x['index'] for x in rows if x['known_in_domain'] and x['verdict']['status']=='outside']
        interior_missing=[x['index'] for x in rows if x['group']=='random' and x['verdict']['status']!='inside']
        # Finite differences test the response, including the full coupled chain.
        response_errors=[]
        for axis in range(3):
            probe=q[:64].copy();probe[:,axis]+=cfg['perturbation_rad'];ref=[]
            for values in probe:
                rig.neutral();rig.set(dict(zip(d['drivers'],values)));ref.append(rig.rotation(obj['proximal']).T@rig.rotation(obj['distal']))
            response_errors.extend(distance(pred[:64].transpose(0,2,1)@forward(d,probe),native[:64].transpose(0,2,1)@np.asarray(ref)).tolist())
        status='passed' if not false_reject and not interior_missing and float(err.max())<=eps and float(feature_error.max())<=eps and max(response_errors)<=2*eps else 'failed'
        result={'id':label,'status':status,'model':obj['model'],'definition':d,'frames':len(q),'rows':rows,
            'rotation_max_rad':float(err.max()),'response_max_rad':max(response_errors),'precision':vars(precision),
            'approved_ball_feature_rotation_max_rad':float(feature_error.max()),
            'false_rejected_legal_states':false_reject,'interior_without_witness':interior_missing,
            'counts':{s:sum(x['verdict']['status']==s for x in rows) for s in ('inside','outside','unknown')},
            'scope':'Continuous approved reference rotation set only; actor-to-feature mapping and full A remain separate',
            'independent_reference':True,'k_fit_used':False,'k2_0_allowed':False}
        path=output/(label+'.json');write_new(path,result)
        summary={k:result[k] for k in ('id','status','frames','rotation_max_rad','response_max_rad','counts')};summary['result']=asset(path)
        results.append(summary);print(json.dumps(summary),flush=True)
    check(registration)
    write_new(output/'index.json',{'registration':asset(registration),'objects':results,
        'reference_rotation_checks_passed':all(o['status']=='passed' for o in results),'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','validate'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.output.resolve())
