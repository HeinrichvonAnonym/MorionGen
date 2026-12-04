#!/usr/bin/env python
"""Freeze and independently verify body-local pelvis/thorax segment bases."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'utils'), str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import FixedSkeleton, NativeOSIM
from motiogen.evalkit.alignment.bvh_source import reexpress_coordinates
from motiogen.evalkit.alignment.segment_frames import freeze, point_reference, mapped_frame, propagated_precision, assess
from motiogen.evalkit.alignment.transforms import numerical_precision, inverse
from motiogen.evalkit.rom.geometry import frame_from_axes
from osim_admitted_actor_alignment import read
from osim_alignment import environment


def register(config, output):
    cfg = json.loads(config.read_text())
    original = json.loads((ROOT/cfg['bvh_registration']).read_text())
    models = json.loads((ROOT/cfg['bvh_models']).read_text())
    paths = {config, Path(__file__), ROOT/cfg['bvh_registration'], ROOT/cfg['bvh_models'],
             ROOT/'python/scripts/osim_alignment.py', ROOT/'python/scripts/osim_actor_alignment.py',
             ROOT/'python/scripts/osim_admitted_actor_alignment.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update(ROOT/p for p in ('utils/motiogen/evalkit/rom/geometry.py',
        'utils/motiogen/degradation/reference.py', 'utils/motion_retarget/bvh.py',
        'utils/motion_retarget/rotations.py'))
    objects = []
    for row in models['actors']:
        a = next(a for a in original['actors'] if a['actor_id'] == row['actor_id'])
        objects.append({'kind':'bvh','id':row['actor_id'],'actor':row['receipt'],
                        'validation':a['validation'], 'specification':cfg['frames']['bvh'],
                        'numeric':cfg['precision']['float64_bvh']})
    for method in cfg['native_methods']:
        suffix = 'v2_kimodo' if method == 'kimodo' else 'v1_'+method
        folder = ROOT/cfg['native_results']
        actor = asset(folder/('osim_'+suffix)/'actor.actor.json')
        fixtures = [asset(folder/('native_'+suffix)/'receipt.json'),
                    asset(ROOT/cfg['recording_results']/('native_v2_'+method)/'receipt.json')]
        source = json.loads(Path(fixtures[0]['path']).read_text())
        family = cfg['native_families'][method]
        objects.append({'kind':'native','id':source['actor_id'],'method':method,'actor':actor,
            'fixtures':fixtures, 'specification':cfg['frames'][family],
            'numeric':cfg['precision'][source['native']['dtype']]})
    for obj in objects:
        verify_asset(obj['actor']); receipt = json.loads(Path(obj['actor']['path']).read_text())
        verify_asset(receipt['model'])
        paths.update((Path(obj['actor']['path']), Path(receipt['model']['path'])))
        skeleton = FixedSkeleton.from_dict(receipt['geometry'])
        obj['maps'] = {name:freeze(skeleton,spec) for name,spec in obj['specification'].items()}
        precision = numerical_precision(**obj['numeric'])
        # Freeze conditioning bounds before seeing any validation points.
        obj['bounds'] = {name:vars(propagated_precision(mapping,precision)) for name,mapping in obj['maps'].items()}
        for ref in obj.get('fixtures',[]):
            verify_asset(ref);f = json.loads(Path(ref['path']).read_text());verify_asset(f['fixture'])
            paths.update((Path(ref['path']),Path(f['fixture']['path'])))
    refs = [asset(p) for p in sorted(paths)] + list(original['archives'].values())
    snapshot = output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        verify_asset(ref);p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils','config'):
            dst = snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'segment-frame-alignment-v1','config':cfg,'objects':objects,
        'archives':original['archives'],'identity':refs,'environment':environment(),
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'data_use':'Development. BVH recordings previously exposed; this experiment uses interior frames instead of the previous uniform endpoints. Native recordings/probes previously exposed. No blind acceptance claim.',
        'reference':'Original positions or native SDK positions, never K-fitted frames.',
        'scope':'Fixed declared pelvis/thorax frames only; not physical anatomy, ROM approval or complete A.',
        'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(objects),'actors',flush=True)


def checked(path):
    r = json.loads(path.read_text())
    if r['environment'] != environment():raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def validate_object(job):
    obj, registration, output = job
    r = registration
    receipt = json.loads(Path(obj['actor']['path']).read_text());ev = NativeOSIM(receipt)
    names = receipt['geometry']['names'];parts = list(obj['maps']);bodies = [obj['maps'][n]['anchors']['body'] for n in parts]
    precision = numerical_precision(**obj['numeric'])
    bounds = {name:propagated_precision(mapping,precision) for name,mapping in obj['maps'].items()}
    checks = [];old_errors = [];faults = {name:False for name in ('wrong_axis','wrong_zero','pose_dependent_drift')}

    def check(label, q, root, positions, frame_indices, response_parent=None):
        pred = ev.evaluate(q,root,body_names=bodies)
        row = {'source':label,'frame_indices':np.asarray(frame_indices).tolist(),'parts':{}}
        for i,name in enumerate(parts):
            mapping = obj['maps'][name];p = mapped_frame(pred[:,i],mapping)
            target = point_reference(positions,names,mapping)
            row['parts'][name] = assess(p,target,bounds[name])
            if response_parent is not None:
                ids = np.flatnonzero(response_parent >= 0);base = response_parent[ids]
                row['parts'][name]['response'] = assess(inverse(p[base])@p[ids],inverse(target[base])@target[ids],bounds[name])
            for fault in faults:
                bad = p.copy()
                if fault == 'wrong_axis':bad[:,:3,:3] = bad[:,:3,:3]@Rotation.from_euler('X',90,degrees=True).as_matrix()
                elif fault == 'wrong_zero':bad[:,:3,:3] = bad[:,:3,:3]@Rotation.from_euler('Y',15,degrees=True).as_matrix()
                else:bad[len(bad)//2:,:3,:3] = bad[len(bad)//2:,:3,:3]@Rotation.from_euler('Z',15,degrees=True).as_matrix()
                faults[fault] |= assess(bad,target,bounds[name])['status'] == 'failed'
            if name == 'thorax' and obj['kind'] == 'bvh':
                spec = mapping['anchors'];idx = {k:names.index(v) for k,v in spec.items()}
                old = target.copy()
                old[:,:3,:3] = frame_from_axes(positions[:,idx['superior']]-positions[:,names.index('Hips')],
                    positions[:,idx['right']]-positions[:,idx['left']]).swapaxes(-1,-2)
                old_errors.append(assess(p,old,bounds[name]))
        row['status'] = 'passed' if all(v['status']=='passed' and v.get('response',{}).get('status','passed')=='passed' for v in row['parts'].values()) else 'failed'
        checks.append(row)

    if obj['kind'] == 'bvh':
        for raw in obj['validation']:
            source = reexpress_coordinates(read(raw,r['archives']),names,receipt['geometry']['parents'],receipt['geometry']['intrinsic_orders'])
            count = len(source['angles_rad']);n = min(count,r['config']['frames_per_recording'])
            ids = np.unique(np.floor((np.arange(n)+.5)*count/n).astype(int))
            check(raw['package']+'/'+raw['member'],source['angles_rad'][ids],source['root_translation_m'][ids],source['reference'][ids,:,:3,3],ids)
    else:
        for ref in obj['fixtures']:
            f = json.loads(Path(ref['path']).read_text())
            if f['names'] != names:raise ValueError('Native names and frozen model differ')
            with np.load(f['fixture']['path']) as z:a = {k:z[k] for k in z.files}
            check(ref['path'],a['angles_rad'],a['root_m'],a.get('native_positions_m',a.get('positions_m')),np.arange(len(a['angles_rad'])),a.get('response_parent'))
    passed = bool(checks) and all(c['status']=='passed' for c in checks) and all(faults.values())
    result = {'id':obj['id'],'status':'passed' if passed else 'failed','actor':obj['actor'],'maps':obj['maps'],
        'recordings':checks,'negative_controls':faults,
        'old_whole_trunk_definition':None if not old_errors else {'failed_recordings':sum(v['status']=='failed' for v in old_errors),
            'total_recordings':len(old_errors),'rotation_max_rad':max(v['rotation_max_rad'] for v in old_errors)},
        'independent_reference':True,'k_fit_used':False,'anatomical_axes_measured':False,'ROM_qualified':False,'A_passed':False,'k2_0_allowed':False}
    out = Path(output)/(obj['id'].replace('/','__')+'.json');write_new(out,result)
    summary = {'id':obj['id'],'status':result['status'],'result':asset(out),'recordings':len(checks),
        'frames':sum(len(c['frame_indices']) for c in checks),
        'rotation_max_rad':max(v['rotation_max_rad'] for c in checks for v in c['parts'].values()),
        'old_whole_trunk_definition':result['old_whole_trunk_definition']}
    print(json.dumps(summary),flush=True);return summary


def validate(registration, output):
    r = checked(registration);output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=r['config']['workers']) as pool:
        results = list(pool.map(validate_object,[(o,r,str(output)) for o in r['objects']]))
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'objects':results,
        'fixed_frames_passed':bool(results) and all(r['status']=='passed' for r in results),
        'A_passed':False,'k2_0_allowed':False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','validate'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    if a.phase == 'register':register(a.config.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.output.resolve())
