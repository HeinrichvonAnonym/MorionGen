#!/usr/bin/env python
"""Full registered Han B3D source replay and natural-actor geometry checks."""
from __future__ import annotations
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.actor_shape import joint_attachment_distances,compare_shapes
from motiogen.evalkit.alignment.provided_native import NativeProvidedModel


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());sources=[]
    index_path=Path(cfg['archive_index']);archive_index=json.loads(index_path.read_text())
    declared={e['name']:e for e in archive_index['entries'] if '/'+cfg['dataset_namespace']+'/' in e['name'] and e['name'].endswith('.b3d')}
    for path in sorted(Path(cfg['source_root']).rglob('*.b3d')):
        if cfg['dataset_namespace'] not in path.parts:continue
        match=re.fullmatch(r'(s\d+)_split\d+',path.stem)
        if not match:raise ValueError('Source actor identity is ambiguous: '+str(path))
        member=path.relative_to(cfg['source_root']).as_posix()
        if member not in declared or path.stat().st_size!=declared[member]['size']:raise ValueError('Local source differs from published archive inventory')
        sources.append({'actor_id':'han/'+match[1],'source':asset(path),'archive_entry':declared[member]})
    if {s['archive_entry']['name'] for s in sources}!=set(declared):raise ValueError('Missing archive-listed source file')
    if {s['actor_id'] for s in sources}!=set(cfg['required_actors']):raise ValueError('Complete natural actor roster differs')
    paths={config,index_path,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/'utils/motiogen/evalkit/k/constraints.py',Path(cfg['native_python'])}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    for site in Path(cfg['native_python']).parent.parent.glob('lib/python*/site-packages'):
        for package in ('nimblephysics','nimblephysics_libs'):
            paths.update(p for p in (site/package).rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    refs=[asset(p) for p in sorted(paths)]+[r['source'] for r in sources]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'full-b3d-source-registration-v1','config':cfg,'sources':sources,'identity':refs,'environment':environment(),
        'data_use':'Full source definition/motion inspection; previous dev/test tags do not imply unexposed A acceptance. No K fit or X code changes.',
        'source_model_is_independent_anatomical_truth':False,'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(sources),'source files',len(cfg['required_actors']),'natural actors',flush=True)


def checked(registration,native=False):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if native:
        if Path(sys.executable).resolve()!=Path(r['config']['native_python']).resolve():raise ValueError('Wrong registered native environment')
    elif environment()!=r['environment']:raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def inventory(registration,output):
    import nimblephysics as nimble
    r=checked(registration,True);output.mkdir(parents=True,exist_ok=False);rows=[]
    for entry in r['sources']:
        if entry['archive_entry']['size']==0:
            rows.append(dict(entry,model=None,trials=[],status='empty_in_original_archive'))
            continue
        subject=nimble.biomechanics.SubjectOnDisk(entry['source']['path'])
        passes={str(subject.getProcessingPassType(i)).split('.')[-1]:i for i in range(subject.getNumProcessingPasses())}
        kin=passes['KINEMATICS'];path=output/(Path(entry['source']['path']).stem+'.osim')
        path.write_bytes(subject.getOpensimFileText(kin).encode())
        trials=[{'index':i,'name':subject.getTrialName(i),'frames':subject.getTrialLength(i),
                 'dt_s':subject.getTrialTimestep(i),'original_name':subject.getTrialOriginalName(i),
                 'split_index':subject.getTrialSplitIndex(i)} for i in range(subject.getNumTrials())]
        if any(t['frames']<1 or not np.isfinite(t['dt_s']) or t['dt_s']<=0 for t in trials):raise ValueError('Invalid original trial clock')
        tree=ET.parse(path).getroot()
        rows.append(dict(entry,model=asset(path),kinematics_pass=kin,trials=trials,status='available',
                         bodies=[b.get('name') for b in tree.find('Model/BodySet/objects')],
                         attachment_distances=joint_attachment_distances(path)))
    checked(registration,True);write_new(output/'index.json',{'registration':asset(registration),'sources':rows,
        'models_generated_by_agent':False,'k_fit_used':False,'k2_0_allowed':False})
    print(json.dumps({'files':len(rows),'empty_source_files':sum(x['model'] is None for x in rows),'trials':sum(len(x['trials']) for x in rows),
                      'frames':sum(t['frames'] for x in rows for t in x['trials'])}),flush=True)


def native(registration,inventory_path,output):
    import nimblephysics as nimble
    r=checked(registration,True);inv=json.loads(inventory_path.read_text())
    if inv['registration']!=asset(registration):raise ValueError('Source inventory registration differs')
    output.mkdir(parents=True,exist_ok=False);sources=[];started=time.monotonic()
    for entry in inv['sources']:
        if entry['model'] is None:
            sources.append({'actor_id':entry['actor_id'],'source':entry['source'],'model':None,'trials':[],
                            'status':entry['status']})
            continue
        verify_asset(entry['model']);subject=nimble.biomechanics.SubjectOnDisk(entry['source']['path']);kin=entry['kinematics_pass']
        engine=NativeProvidedModel(entry['model']['path'],subject.readSkel(kin,ignoreGeometry=True));trials=[]
        for trial in entry['trials']:
            poses=[]
            for start in range(0,trial['frames'],r['config']['io_chunk_frames']):
                count=min(r['config']['io_chunk_frames'],trial['frames']-start)
                frames=subject.readFrames(trial['index'],start,count,includeSensorData=False,includeProcessingPasses=True)
                if len(frames)!=count:raise ValueError('Native source reader dropped frames')
                poses.extend(np.asarray(f.processingPasses[kin].pos,float).copy() for f in frames)
            poses=np.asarray(poses);transforms=engine.evaluate(poses)
            if np.max(np.linalg.norm(transforms[...,:3,3],axis=-1))>r['config']['numerical_budget']['coordinate_scale_m']:
                raise ValueError('Source exceeds registered numerical coordinate domain')
            path=output/(Path(entry['source']['path']).stem+f'__trial_{trial["index"]:03d}.npz')
            np.savez_compressed(path,poses=poses,frames=transforms,body_names=np.asarray(engine.bodies),
                                coordinate_names=np.asarray(engine.coordinates),times=np.arange(len(poses))*trial['dt_s'])
            trials.append(dict(trial,fixture=asset(path)))
        sources.append({'actor_id':entry['actor_id'],'source':entry['source'],'model':entry['model'],'trials':trials,
                        'native_omitted_bodies':engine.missing,'all_source_bodies_in_reference':engine.bodies})
        print(json.dumps({'source':Path(entry['source']['path']).stem,'trials':len(trials),
            'frames':sum(t['frames'] for t in trials),'elapsed_s':time.monotonic()-started}),flush=True)
    checked(registration,True);write_new(output/'index.json',{'registration':asset(registration),'inventory':asset(inventory_path),
        'sources':sources,'elapsed_s':time.monotonic()-started,'reference':'Original native source FK plus independently evaluated source dependent bodies',
        'k_fit_used':False,'k2_0_allowed':False})


def validate(registration,inventory_path,fixtures,output):
    import opensim as osim
    from motiogen.evalkit.k.constraints import couplers,synchronize
    from motiogen.evalkit.alignment.native import _transforms
    from motiogen.evalkit.alignment.transforms import errors,numerical_precision
    r=checked(registration);inv=json.loads(inventory_path.read_text());data=json.loads(fixtures.read_text())
    if data['registration']!=asset(registration) or data['inventory']!=asset(inventory_path):raise ValueError('Wrong frozen source evidence')
    output.mkdir(parents=True,exist_ok=False);osim.Logger.setLevelString('error');precision=numerical_precision(**r['config']['numerical_budget'])
    results=[];started=time.monotonic()
    if [s['source'] for s in data['sources']]!=[s['source'] for s in inv['sources']]:raise ValueError('Incomplete original source roster')
    for entry in data['sources']:
        if entry['model'] is None:
            results.append({'source':entry['source'],'actor_id':entry['actor_id'],'status':entry['status'],'frames':0})
            continue
        verify_asset(entry['model']);model=osim.Model(entry['model']['path']);state=model.initSystem();cs=model.getCoordinateSet()
        coupling=couplers(model,state);dependent={c.getName() for c,_,_ in coupling};rows=[]
        for trial in entry['trials']:
            verify_asset(trial['fixture'])
            with np.load(trial['fixture']['path']) as z:poses=z['poses'];reference=z['frames'];names=z['coordinate_names'].tolist();bodies=z['body_names'].tolist();times=z['times']
            all_bodies=[model.getBodySet().get(i).getName() for i in range(model.getBodySet().getSize())]
            if bodies!=all_bodies or len(poses)!=trial['frames'] or not np.array_equal(times,np.arange(len(poses))*trial['dt_s']):
                raise ValueError('Source bodies or full trial clock dropped')
            if set(cs.get(i).getName() for i in range(cs.getSize()))-set(names)-dependent:raise ValueError('Unobserved independent source coordinates')
            fs={n:model.getBodySet().get(n) for n in bodies};pred=[]
            for q in poses:
                for name,value in zip(names,q):cs.get(name).setValue(state,float(value),False)
                synchronize(state,coupling);model.realizePosition(state);pred.append(_transforms(fs,state))
            position,rotation=errors(np.asarray(pred),reference,precision)
            passed=bool(np.all(position<=precision.translation_m) and np.all(rotation<=precision.rotation_rad))
            rows.append({'trial':trial['name'],'frames':trial['frames'],'status':'passed' if passed else 'failed',
                         'position_max_m':float(position.max()),'rotation_max_rad':float(rotation.max())})
        result={'actor_id':entry['actor_id'],'source':entry['source'],'model':entry['model'],'trials':rows,
                'all_body_names':all_bodies,'status':'passed' if all(t['status']=='passed' for t in rows) else 'failed',
                'frames':sum(t['frames'] for t in rows),'precision':vars(precision),'k_fit_used':False,
                'scope':'Source model and source motion semantics; source-fitted geometry is not anatomical ground truth or a shared natural-actor qualification'}
        path=output/(Path(entry['source']['path']).stem+'.json');write_new(path,result)
        results.append({'source':entry['source'],'actor_id':entry['actor_id'],'result':asset(path),'status':result['status'],'frames':result['frames']})
        print(json.dumps({'source':Path(entry['source']['path']).stem,'status':result['status'],'frames':result['frames'],'elapsed_s':time.monotonic()-started}),flush=True)
    actors=[]
    for actor in r['config']['required_actors']:
        original_entries=[s for s in inv['sources'] if s['actor_id']==actor]
        entries=[s for s in original_entries if s['model'] is not None];pairs=[]
        for a,b in combinations(entries,2):
            pairs.append({'left':a['model'],'right':b['model'],**compare_shapes(a['attachment_distances'],b['attachment_distances'],precision.translation_m)})
        actors.append({'actor_id':actor,'source_models':len(entries),'original_files':len(original_entries),
            'empty_original_sources':[s['source'] for s in original_entries if s['model'] is None],'pairs':pairs,
            'shared_source_model_status':'refuted' if any(p['status']!='not_refuted' for p in pairs) else 'not_refuted',
            'required_next_step':'No per-action geometry substitution; supplied per-file model fidelity does not establish a common actor',
            'A_qualified':False})
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'inventory':asset(inventory_path),'native':asset(fixtures),
        'source_replay':results,'natural_actors':actors,'elapsed_s':time.monotonic()-started,
        'complete_source_replay_passed':all(s['status']=='passed' for s in results),
        'available_source_replay_passed':all(s['status']=='passed' for s in results if s['status']!='empty_in_original_archive'),
        'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','inventory','native','validate'])
    for name in ('config','registration','inventory','fixtures'):p.add_argument('--'+name,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='inventory':inventory(a.registration.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.inventory.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.inventory.resolve(),a.fixtures.resolve(),a.output.resolve())
