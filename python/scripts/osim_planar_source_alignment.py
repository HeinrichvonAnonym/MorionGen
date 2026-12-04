#!/usr/bin/env python
"""Full original Falling Heads points, frozen planar geometry and projection tests."""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.planar_sources import trajectory_table,calibrate_planar,project_template,compile_planar_probe,evaluate_planar_probe


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());source=Path(cfg['source_root'])
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',source/'time.txt',source/'ReadMeTrajectories.txt',source/'Demographic_Characteristics_Participants.txt'}
    expected={f'{axis}traj_allparticipants_{condition}_{marker}.txt' for axis in 'xy' for condition in cfg['conditions'] for marker in cfg['markers']}
    if {p.name for p in source.glob('*traj*.txt')}!=expected:raise ValueError('Original point field roster differs')
    paths.update(source/n for n in expected)
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('__init__.py','artifacts.py','planar_sources.py','transforms.py'))
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'identity':refs,'environment':environment(),'K_used':False,'k2_0_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def decode(registration,output):
    r=checked(registration);cfg=r['config'];source=Path(cfg['source_root']);output.mkdir(parents=True,exist_ok=False)
    time_bytes=(source/'time.txt').read_text();times=np.array([float(v) for v in time_bytes.strip().split(',')])
    if times.shape!=(cfg['frames_per_trial'],) or not np.isfinite(times).all() or not np.all(np.diff(times)>0):
        raise ValueError('Invalid original source clock')
    if not np.array_equal(times,np.loadtxt(source/'time.txt',delimiter=',')):raise ValueError('Independent time decoding differs')
    expected={f'P{actor}_T{trial}' for actor in range(1,cfg['actors']+1) for trial in range(1,cfg['trials_per_condition']+1)}
    rows=[];field_refs=[]
    for condition in cfg['conditions']:
        tables={}
        for marker in cfg['markers']:
            for axis in 'xy':
                path=source/f'{axis}traj_allparticipants_{condition}_{marker}.txt'
                names,data=trajectory_table(path.read_bytes())
                oracle=np.loadtxt(path,delimiter=',',skiprows=1)
                if set(names)!=expected or data.shape!=(len(times),len(expected)):raise ValueError('Source actor/trial denominator differs')
                if not np.array_equal(data,oracle,equal_nan=True):raise ValueError('Independent table decoding differs')
                tables[marker,axis]=(names,data);field_refs.append(asset(path))
        for actor in range(1,cfg['actors']+1):
            for trial in range(1,cfg['trials_per_condition']+1):
                name=f'P{actor}_T{trial}';points=np.empty((len(times),len(cfg['markers']),2))
                for j,marker in enumerate(cfg['markers']):
                    for k,axis in enumerate('xy'):
                        names,data=tables[marker,axis];points[:,j,k]=data[:,names.index(name)]
                identifier=f'{condition}_{name}';path=output/(identifier+'.npz')
                np.savez_compressed(path,points=points,times=times,names=np.array(cfg['markers']),observed=np.isfinite(points))
                rows.append({'actor_id':f'falling_heads/P{actor}','condition':condition,'trial':trial,'id':identifier,
                    'role':'calibration' if trial==cfg['calibration_trial'] else 'validation','decoded':asset(path),
                    'frames':len(times),'missing_scalar_observations':int((~np.isfinite(points)).sum())})
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'rows':rows,'source_fields':field_refs,
        'source_clock':asset(source/'time.txt'),'nominal_rate_hz':cfg['nominal_rate_hz_from_readme'],
        'mean_source_interval_s':float(np.mean(np.diff(times))),
        'nominal_clock_max_difference_s':float(np.max(abs(times-times[0]-np.arange(len(times))/cfg['nominal_rate_hz_from_readme']))),
        'source_clock_accuracy_qualified':False,'native_dimension':2,'depth_filled':False,'independent_parser_max_difference':0.,'A_passed':False})


def calibrate(registration,decoded,output):
    import opensim as osim
    osim.Logger.setLevelString('error');r=checked(registration);data=json.loads(decoded.read_text())
    if data['registration']!=asset(registration):raise ValueError('Decoded source identity differs')
    output.mkdir(parents=True,exist_ok=False);actors=[]
    for actor in sorted({row['actor_id'] for row in data['rows']}):
        rows=[row for row in data['rows'] if row['actor_id']==actor and row['role']=='calibration'];records=[]
        for row in rows:
            verify_asset(row['decoded'])
            with np.load(row['decoded']['path']) as z:records.append({'id':row['id'],'points':z['points'][:,:3],
                'view_sign':r['config'].get('condition_view_signs',{}).get(row['condition'],1)})
        geometry=calibrate_planar(records);stem=actor.replace('/','_');model=output/(stem+'.osim')
        compile_planar_probe(geometry,model);path=output/(stem+'.json')
        write_new(path,{'actor_id':actor,'geometry':geometry,'model':asset(model),'sources':rows,'scope':r['config']['scope']})
        actors.append({'actor_id':actor,'calibration':asset(path)})
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'decoded':asset(decoded),'actors':actors})


def validate(registration,calibration,output):
    import opensim as osim
    from motiogen.evalkit.alignment.transforms import numerical_precision
    osim.Logger.setLevelString('error');r=checked(registration);cal=json.loads(calibration.read_text());cfg=r['config']
    if cal['registration']!=asset(registration):raise ValueError('Calibration identity differs')
    verify_asset(cal['decoded']);data=json.loads(Path(cal['decoded']['path']).read_text())
    output.mkdir(parents=True,exist_ok=False);actors=[];bound=numerical_precision(**cfg['numerical_budget'])
    for actor in cal['actors']:
        verify_asset(actor['calibration']);definition=json.loads(Path(actor['calibration']['path']).read_text());verify_asset(definition['model']);rows=[]
        for row in data['rows']:
            if row['actor_id']!=actor['actor_id'] or row['role']!='validation':continue
            verify_asset(row['decoded'])
            with np.load(row['decoded']['path']) as z:points=z['points'][:,:3]
            sign=cfg.get('condition_view_signs',{}).get(row['condition'],1)
            prediction,rotation,translation,valid=project_template(points,definition['geometry'],sign)
            evaluated=evaluate_planar_probe(definition['model']['path'],rotation[valid],translation[valid],view_sign=sign)
            deep=evaluate_planar_probe(definition['model']['path'],rotation[valid],translation[valid],depth=.5,view_sign=sign)
            numeric=np.linalg.norm(evaluated-prediction[valid],axis=-1)
            if not np.all(numeric<=bound.translation_m):raise ValueError('OSIM projection differs from independent planar operator')
            if not np.array_equal(evaluated,deep):raise ValueError('Orthographic operator depth unexpectedly observable')
            present=valid & np.isfinite(points[:,2]).all(-1);error=np.linalg.norm(prediction[present,2]-points[present,2],axis=-1)
            lengths=np.linalg.norm(points[:,1]-points[:,0],axis=-1)
            rows.append({'source':row,'support_frames':int(valid.sum()),'withheld_frames':int(present.sum()),
                'withheld_marker_max_m':float(error.max()) if len(error) else None,'withheld_marker_median_m':float(np.median(error)) if len(error) else None,
                'marker_1_2_projected_length_min_m':float(np.min(lengths[valid])) if valid.any() else None,
                'marker_1_2_projected_length_max_m':float(np.max(lengths[valid])) if valid.any() else None,
                'sdk_analytic_max_m':float(numeric.max()) if len(numeric) else None,
                'different_depth_same_projection':True,'frozen_condition_view_sign':sign,'source_A_passed':False})
        actors.append({'actor_id':actor['actor_id'],'calibration':actor['calibration'],'validation':rows})
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'calibration':asset(calibration),'actors':actors,
        'scope':cfg['scope'],'qualification':'Decoder/operator implementation only; independent source uncertainty and calibrated camera are absent',
        'all_original_records_retained':True,'K_used':False,'A_passed':False,'k2_0_allowed':False})
    print(len(actors),'actors',sum(len(a['validation']) for a in actors),'validation records',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','decode','calibrate','validate'])
    for name in ('config','registration','decoded','calibration'):p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='decode':decode(a.registration.resolve(),a.output.resolve())
    elif a.phase=='calibrate':calibrate(a.registration.resolve(),a.decoded.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.calibration.resolve(),a.output.resolve())
