#!/usr/bin/env python
"""Independent scalar-ROM coordinate/frame checks on approved source models."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.model_resources import model_path
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.rom.gold import Rig,kinematic_copy
from motiogen.evalkit.rom.source_scalar import SourceKnee,SourceFootPin,interval_verdict


def signoff_interval(signoff,feature):
    value=signoff['decisions'][feature]['anatomical_interval_deg']
    if isinstance(value,str):
        match=re.search(r'\[\s*([-+.0-9]+)\s*,\s*([-+.0-9]+)\s*\]',value)
        if match is None:raise ValueError('Approved scalar interval is not explicit')
        value=list(map(float,match.groups()))
    bounds=np.asarray(value,float)
    if bounds.shape!=(2,) or bounds[0]>=bounds[1] or not np.isfinite(bounds).all():
        raise ValueError('Finite ordered sign-off interval required')
    return bounds.tolist()


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());gold_path=ROOT/cfg['gold'];signoff_path=ROOT/cfg['signoff']
    gold=json.loads(gold_path.read_text());signoff=json.loads(signoff_path.read_text())
    objects=[];paths=[config,gold_path,signoff_path,Path(__file__),ROOT/'python/scripts/osim_alignment.py',
        ROOT/'utils/motiogen/model_resources.py',ROOT/'utils/motiogen/config.py',ROOT/'config/biomechanics_models.json']
    paths += [ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('artifacts.py','provided_joint.py','transforms.py')]
    paths += [ROOT/'utils/motiogen/evalkit/rom'/n for n in ('gold.py','geometry.py','source_scalar.py')]
    paths += [ROOT/'utils/motiogen/evalkit/k/constraints.py']
    for name in cfg['models']:
        spec=gold['models'][name];path=model_path(spec['registry']);ref=asset(path)
        if ref['sha256']!=spec['sha256']:raise ValueError('Approved original model changed')
        paths.append(path)
        for side in cfg['sides']:
            for feature in cfg['features']:
                if side not in spec['sides']:raise ValueError('Source side not in approved model specification')
                formula=SourceKnee(path,spec,side) if feature=='knee' else SourceFootPin(path,feature,side)
                objects.append({'id':name+'_'+feature+'_'+side,'gold_model':name,'feature':feature,'side':side,
                    'model':ref,'spec':spec,'anatomical_interval_deg':signoff_interval(signoff,feature),
                    'formula_sign':formula.sign,'driver':formula.driver if feature=='knee' else formula.joint.coordinate})
    refs=[asset(p) for p in paths]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils','config'):
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'schema':'approved-scalar-ROM-alignment-v1','config':cfg,'objects':objects,
        'identity':refs,'environment':environment(),'K_used':False,'A_qualified':False,
        'scope':'Original source-model scalar coordinate/frame semantics and prescribed-state response; actor-to-feature mappings remain separate. No sign-off changes or motion-based range estimation.'})
    print('registered',len(objects),'scalar feature/side objects',flush=True)


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Frozen OpenSim environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def run(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False)
    cfg=r['config'];precision=numerical_precision(**cfg['numerical_budget']);rows=[]
    for obj in r['objects']:
        side,feature=obj['side'],obj['feature'];b=np.radians(obj['anatomical_interval_deg'])
        formula=(SourceKnee(obj['model']['path'],obj['spec'],side) if feature=='knee'
                 else SourceFootPin(obj['model']['path'],feature,side))
        if formula.sign!=obj['formula_sign']:raise ValueError('Frozen source sign changed')
        if feature=='knee':
            # This only generates boundary probes of the fixed original scalar
            # function. The gate evaluates that function directly; brentq is
            # never used to infer a physiological interval or a fitted pose.
            limits=np.array([brentq(lambda x:float(formula.angle(x))-v,*cfg['knee_probe_coordinate_bracket_rad'],xtol=1e-14)
                             for v in b])
        else:limits=b/formula.sign
        low,high=sorted(limits);rng=np.random.default_rng(cfg['seed'])
        random=rng.uniform(low,high,cfg['random_states'])
        boundary=np.array([v+s*cfg['boundary_step_rad'] for v in limits for s in (-1,0,1)])
        q=np.r_[random,boundary,random[:cfg['response_states']]+cfg['response_step_rad']]
        rig=Rig(kinematic_copy(obj['model']['path'],output/'models'/obj['id']),obj['spec'])
        coordinate=rig.coords.get(obj['driver']);coordinate.setClamped(rig.state,False)
        if feature in ('subtalar','mtp'):
            # Approved sign-off explicitly unlocks these reference extensions.
            coordinate.setLocked(rig.state,False)
        if feature=='knee':rig.calibrate_hinge('knee',side)
        values=[];transforms=[];centre_errors=[]
        original_sign=rig.anatomical_sign(feature,obj['driver'],side) if feature!='knee' else None
        for v in q:
            rig.neutral();rig.set({obj['driver']:float(v)})
            parent=formula.joint.parent;child=formula.joint.child
            body=rig.model.getBodySet();pp=body.get(parent).getPositionInGround(rig.state);cp=body.get(child).getPositionInGround(rig.state)
            pp=np.array([pp.get(k) for k in range(3)]);cp=np.array([cp.get(k) for k in range(3)])
            rotation=rig.rotation(parent);t=np.eye(4)
            t[:3,:3]=rotation.T@rig.rotation(child);t[:3,3]=rotation.T@(cp-pp);transforms.append(t)
            if feature=='knee':
                values.append(np.radians(rig.hinge('knee',side)))
                centre_errors.extend(float(np.linalg.norm(raw-rotation.T@(rig.centre(obj['spec']['sides'][side][name])-pp)))
                                     for raw,name in zip(formula.centres(v),('hip','knee','ankle')))
            else:
                values.append(original_sign*v)
        actual=np.asarray(transforms);native=np.asarray(values)
        expected=(formula.joint.relative({obj['driver']:q}) if feature=='knee' else formula.joint.relative(q))
        from motiogen.evalkit.alignment.transforms import errors
        pe,re=errors(expected,actual,precision)
        predicted=formula.angle(q);angle_error=abs(predicted-native)
        source_verdict=interval_verdict(predicted,b,precision.rotation_rad)
        native_verdict=interval_verdict(native,b,precision.rotation_rad)
        false_out=np.flatnonzero((source_verdict=='outside')&(native_verdict!='outside'))
        disagreement=np.flatnonzero(source_verdict!=native_verdict)
        n=cfg['random_states'];response_start=n+len(boundary);count=cfg['response_states']
        response=abs((predicted[response_start:]-predicted[:count])-(native[response_start:]-native[:count]))
        status=('passed' if pe.max()<=precision.translation_m and re.max()<=precision.rotation_rad
                and angle_error.max()<=precision.rotation_rad and response.max()<=2*precision.rotation_rad
                and (not centre_errors or max(centre_errors)<=precision.translation_m)
                and not len(disagreement) and not len(false_out) else 'failed')
        detail={'object':obj,'status':status,'frames':len(q),'random_states':n,'boundary_states':len(boundary),
            'response_states':count,'translation_max_m':float(pe.max()),'rotation_max_rad':float(re.max()),
            'anatomical_angle_max_error_rad':float(angle_error.max()),'anatomical_response_max_error_rad':float(response.max()),
            'centre_max_error_m':max(centre_errors,default=0.),'false_outside_indices':false_out.tolist(),
            'verdict_disagreement_indices':disagreement.tolist(),'source_coordinate_boundary_rad':limits.tolist(),
            'probes':[{'q_rad':float(x),'source_anatomical_rad':float(y),'native_anatomical_rad':float(z),
                       'source_verdict':str(a),'native_verdict':str(b)} for x,y,z,a,b in zip(q,predicted,native,source_verdict,native_verdict)],
            'precision':vars(precision),'precision_scope':'Existing engineering FK budget only; this verifies the algebra/coordinate convention, not the outstanding formal precision certificate.',
            'K_used':False,'A_qualified':False,'K_allowed':False}
        path=output/(obj['id']+'.json');write_new(path,detail)
        rows.append({'id':obj['id'],'status':status,'frames':len(q),'result':asset(path)})
        print(json.dumps({k:detail[k] for k in ('status','frames','translation_max_m','rotation_max_rad','anatomical_angle_max_error_rad')}|{'id':obj['id']}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'objects':rows,
        'all_source_semantics_passed':all(x['status']=='passed' for x in rows),'A_qualified':False,'K_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
