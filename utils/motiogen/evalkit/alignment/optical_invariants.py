"""Source-only necessary-condition diagnostics for fixed optical hypotheses."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import progress,read
from .optical_actor import load
from .marker_clusters import direct_frames
from .rigidity import (percentile_pair_witness,shortest_coverage_interval,
                       allowable_fixed_distance,cross_action_fixed_distance)


def actor_run(entry,cfg,output):
    actor=read(entry['result']);mapping=read(actor['mapping']);rows=[];cross={}
    for row in actor['records']:
        record,p,t,names,raw,reasons=load({'result':read(row['result'])['source']});parts={}
        for body,markers in mapping['groups'].items():
            if len(markers)<2:continue
            points=p[:,[names.index(n) for n in markers]];complete=np.isfinite(points).all((1,2));pair_rows=[]
            pose_valid=np.ones(len(points),bool)
            if body in mapping['supports']:
                _,pose_valid=direct_frames(points,[markers.index(n) for n in mapping['supports'][body]])
            for a,b in combinations(range(len(markers)),2):
                distances=np.linalg.norm(points[complete,a]-points[complete,b],axis=-1)
                mask_a=pose_valid&np.isfinite(points[:,a]).all(-1);mask_b=pose_valid&np.isfinite(points[:,b]).all(-1)
                paired=mask_a&mask_b;separation=np.linalg.norm(points[paired,a]-points[paired,b],axis=-1)
                witness=allowable_fixed_distance(separation,[int(mask_a.sum()),int(mask_b.sum())])
                pair_rows.append({'points':[markers[a],markers[b]],**percentile_pair_witness(distances),
                                  'marginal_mask_necessary_condition':witness})
                if row['role']!='calibration':
                    key=markers[a]+'/'+markers[b]
                    cross.setdefault(body,{}).setdefault(key,[]).append({'member':row['member'],'witness':witness})
            result={'common_reliable_frames':int(complete.sum()),'original_frames':len(p),'pairs':pair_rows,
                    'repaired_values_used':False,'rigid_hypothesis_refuted':any(v['status']=='refuted' for v in pair_rows)}
            refs=mapping.get('complementary_references',{}).get(body,{})
            for held,spec in refs.items():
                support=[markers.index(n) for n in mapping['supports'][body]];other=support.copy()
                other[spec['selected_replace_index']]=markers.index(held)
                a,good_a=direct_frames(points,support);b,good_b=direct_frames(points,other);good=good_a&good_b
                relative=a[good,:3,:3].swapaxes(-1,-2)@b[good,:3,:3]
                angles=np.rad2deg(Rotation.from_matrix(relative).magnitude()) if good.any() else []
                bound=shortest_coverage_interval(angles,.95)
                result['rotation_necessity']={'samples':int(good.sum()),'relative_angle_interval':bound,
                    'any_fixed_frame_rotation_radius_lower_deg':bound['width']/2 if bound else None,
                    'status':'insufficient_observations' if bound is None else 'refuted' if bound['width']/2>1 else 'not_refuted',
                    'argument':'Distance-to-identity is 1-Lipschitz on SO(3). A fixed relative transform within 1 degree on 95% of frames requires their rotation angles to fit within a 2 degree interval.',
                    'applies_to':'Fixed mappings between these raw three-point frames; not a lower bound for every least-squares pose estimator',
                    'constant_transform_fitted':False,'reference_support_from_calibration_only':True}
            parts[body]=result
        ref=write_new(Path(output)/actor['actor_id'].replace('/','_')/(Path(row['member']).stem+'.json'),{
            'actor_id':actor['actor_id'],'member':row['member'],'role':row['role'],'source':read(row['result'])['source'],
            'parts':parts,'source_admission_changed':False,'A_qualified':False,'K_used':False,
            'scope':'Necessary rigid-pair/frame conditions only, not proof that source measurements are wrong or actor geometry exceeds 5mm.'})
        rows.append({'member':row['member'],'role':row['role'],'result':ref})
    return {'actor_id':actor['actor_id'],'result':write_new(Path(output)/actor['actor_id'].replace('/','_')/'result.json',{
        'actor_id':actor['actor_id'],'records':rows,'source_admission_changed':False,'A_qualified':False,
        'cross_action':{body:{pair:cross_action_fixed_distance(records) for pair,records in pairs.items()} for body,pairs in cross.items()},
        'cross_action_scope':'Original reliable validation observations only. Per-endpoint masks and P95 failure budgets retained. No fixed distance is estimated or fitted.'})}


def run(config,output,root):
    from osim_alignment import environment
    cfg=json.loads(Path(config).read_text());index_ref=asset(root/cfg['actor_index']);index=read(index_ref)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    refs=[asset(config),asset(Path(__file__)),index_ref]
    refs.extend(asset(root/'utils/motiogen/evalkit/alignment'/n) for n in
        ['artifacts.py','optical_pipeline.py','optical_actor.py','marker_clusters.py','rigidity.py'])
    refs.extend([asset(root/'python/scripts/osim_alignment.py'),asset(root/'python/scripts/osim_optical_alignment.py')])
    for actor in index['actors']:
        refs.append(actor['result']);value=read(actor['result']);refs.append(value['mapping'])
        for row in value['records']:
            refs.append(row['result']);v=read(row['result']);refs.append(v['source']);s=read(v['source']);refs.extend([s['decoded'],s['quality']])
    for ref in refs:verify_asset(ref)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('utils','python','config'):
            q=output/'implementation'/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    write_new(output/'registration.json',{'config':cfg,'identity':refs,'environment':environment(),
        'source_only':True,'source_exclusion_allowed':False,'K_used':False})
    start=time.monotonic();rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(actor_run,row,cfg,output) for row in index['actors']]
        for f in futures:
            rows.append(f.result());progress(output/'progress.json',{'state':'running','actors':len(rows),'total':13,'elapsed_s':time.monotonic()-start})
    for ref in refs:verify_asset(ref)
    write_new(output/'index.json',{'actors':rows,'original_records':195,'A_qualified':False,'source_admission_changed':False})
    progress(output/'progress.json',{'state':'completed','actors':13,'total':13,'elapsed_s':time.monotonic()-start})
