#!/usr/bin/env python
"""Test a common moving-girdle structural hypothesis on disjoint optical records."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.marker_clusters import track
from motiogen.evalkit.alignment.spherical_arc import calibrate_arc,arc_coordinates,compile_surface_girdle,evaluate_surface_girdle


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    decoded_path=ROOT/cfg['decoded'];calibration_path=ROOT/cfg['calibration']
    data=json.loads(decoded_path.read_text());cal=json.loads(calibration_path.read_text())
    if data['registration']!=cal['registration']:raise ValueError('Original point/template registration differs')
    verify_asset(data['registration']);paths.update([decoded_path,calibration_path,Path(data['registration']['path'])])
    for ref in [s['decoded'] for s in data['rows']]+[a['calibration'] for a in cal['actors']]:verify_asset(ref);paths.add(Path(ref['path']))
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('__init__.py','artifacts.py','marker_clusters.py','spherical_arc.py','transforms.py'))
    references=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in references:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snap/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'config':cfg,'decoded':asset(decoded_path),'prior_calibration':asset(calibration_path),
        'source_registration':data['registration'],'identity':references,'environment':environment(),
        'K_used':False,'k2_0_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def observations(row,template,config):
    with np.load(row['decoded']['path']) as z:p=z['points'];names=z['names'].tolist()
    frames,_=track(p[:,[names.index(n) for n in config['thorax_markers']]],template,row['source']['recording_id'])
    if not np.isfinite(frames).all():raise ValueError('Missing source support frames; no implicit replacement')
    targets={side:p[:,names.index(name)] for side,name in config['moving_markers'].items()}
    relative={side:np.einsum('tji,tj->ti',frames[:,:3,:3],point-frames[:,:3,3]) for side,point in targets.items()}
    return frames,targets,relative


def calibrate(registration,output):
    import opensim as osim
    osim.Logger.setLevelString('error');r=checked(registration);cfg=r['config']
    data=json.loads(Path(r['decoded']['path']).read_text());prior=json.loads(Path(r['prior_calibration']['path']).read_text())
    output.mkdir(parents=True,exist_ok=False);actors=[]
    for actor in prior['actors']:
        template=json.loads(Path(actor['calibration']['path']).read_text())['templates']['thorax_surface']
        rows=[s for s in data['rows'] if s['actor_id']==actor['actor_id'] and s['role']=='calibration']
        grouped={name:[] for name in cfg['moving_markers']}
        for row in rows:
            _,_,relative=observations(row,template,cfg)
            for side,points in relative.items():grouped[side].append({'points':points,'recording_id':row['source']['recording_id']})
        geometry={side:calibrate_arc(records) for side,records in grouped.items()};model=None
        if all(g['status']=='candidate' for g in geometry.values()):
            path=output/(actor['actor_id'].replace('/','_')+'.osim');description=compile_surface_girdle(geometry,path)
            model={'asset':asset(path),'description':description}
        path=output/(actor['actor_id'].replace('/','_')+'.json')
        write_new(path,{'actor_id':actor['actor_id'],'source_template':actor['calibration'],'thorax_template':template,
            'geometry':geometry,'model':model,'A_passed':False,'scope':cfg['scope']})
        actors.append({'actor_id':actor['actor_id'],'calibration':asset(path)})
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'actors':actors})


def validate(registration,calibration,output):
    import opensim as osim
    from motiogen.evalkit.alignment.transforms import numerical_precision
    osim.Logger.setLevelString('error');r=checked(registration);cfg=r['config'];models=json.loads(calibration.read_text())
    if models['registration']!=asset(registration):raise ValueError('Changed common calibration')
    data=json.loads(Path(r['decoded']['path']).read_text());output.mkdir(parents=True,exist_ok=False);actors=[]
    precision=numerical_precision(**cfg['numeric_model_precision'])
    for item in models['actors']:
        verify_asset(item['calibration']);model=json.loads(Path(item['calibration']['path']).read_text());rows=[]
        for row in data['rows']:
            if row['actor_id']!=item['actor_id'] or row['role']!='validation':continue
            if model['model'] is None:
                rows.append({'source':row['source'],'frames':row['frames'],'status':'unidentifiable_common_arc'});continue
            verify_asset(model['model']['asset']);frames,targets,relative=observations(row,model['thorax_template'],cfg)
            q={};analytic={};residual={}
            for side,p in relative.items():
                q[side],local,residual[side]=arc_coordinates(p,model['geometry'][side])
                analytic[side]=np.einsum('tij,tj->ti',frames[:,:3,:3],local)+frames[:,:3,3]
            prediction=evaluate_surface_girdle(model['model']['asset']['path'],frames,q);sides={}
            for side,points in prediction.items():
                numeric=np.linalg.norm(points-analytic[side],axis=-1);error=np.linalg.norm(points-targets[side],axis=-1)
                if not np.all(numeric<=precision.translation_m):raise ValueError('OSIM source-arc realization differs from independent analytic geometry')
                old=np.asarray(model['thorax_template']['template_m'])[cfg['thorax_markers'].index(cfg['moving_markers'][side])]
                rigid=np.linalg.norm(relative[side]-old,axis=-1)
                sides[side]={'observed_frames':len(error),'source_radial_error_max_m':float(error.max()),
                    'source_radial_error_median_m':float(np.median(error)),'original_rigid_point_error_max_m':float(rigid.max()),
                    'osim_analytic_max_m':float(numeric.max()),'radius_and_centre_not_refit':True,
                    'qualification':'No independent measurement uncertainty; no positive anatomical acceptance'}
            rows.append({'source':row['source'],'frames':row['frames'],'sides':sides,'status':'evaluated'})
        actors.append({'actor_id':item['actor_id'],'calibration':item['calibration'],'validation':rows,'A_passed':False})
        print(json.dumps({'actor':item['actor_id'],'records':len(rows),'model_created':model['model'] is not None}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'calibration':asset(calibration),'actors':actors,
        'scope':cfg['scope'],'source_to_model_is_not_fully_independent_pose_reference':True,
        'independence':'Validation uses the frozen radius and centre, with torso placement from three independent chest markers. Shoulder point direction sets its two angular nuisance variables; only the remaining radial invariant is independently testable. Do not claim all three point components or shoulder axial rotation independently recovered.',
        'A_passed':False,'k2_0_allowed':False,'K_fit_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','calibrate','validate'])
    for name in ('config','registration','calibration'):p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='calibrate':calibrate(a.registration.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.calibration.resolve(),a.output.resolve())
