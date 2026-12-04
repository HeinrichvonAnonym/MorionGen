#!/usr/bin/env python
"""Bind every original spine-load/video pair without inventing mocap references."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.load_sources import akf_channels


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());root=Path(cfg['source_root'])
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/'utils/motiogen/evalkit/alignment/artifacts.py',ROOT/'utils/motiogen/evalkit/alignment/load_sources.py',ROOT/'utils/motiogen/orthoload_download.py'}
    paths.update(root/n for n in ('index.json','motion/manifest.json','motion/summary.json','motion/verification.json','motion/README.txt','motion/alignment_metadata.csv','motion/trial_video_map.csv','motion/metadata/catalogue.json'))
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'identity':refs,'environment':environment(),'A_passed':False,'k2_0_allowed':False})


def audit(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text());cfg=r['config'];root=Path(cfg['source_root'])
    if environment()!=r['environment']:raise ValueError('Wrong source audit environment')
    for ref in r['identity']:verify_asset(ref)
    manifest=json.loads((root/'motion/manifest.json').read_text());prior=json.loads((root/'motion/verification.json').read_text())
    if asset(root/'motion/manifest.json')['sha256']!=prior['manifest_sha256']:raise ValueError('Original media verification is for a different manifest')
    trials=manifest['trials'];ids=[row['trial_id'] for row in trials]
    if len(ids)!=cfg['expected_records'] or len(set(ids))!=len(ids) or set(ids)!={p.stem for p in (root/'akf').glob('*.akf')}:
        raise ValueError('Original full load denominator differs')
    with (root/'motion/alignment_metadata.csv').open() as f:clocks={row['trial_id']:row for row in csv.DictReader(f)}
    if set(clocks)!=set(ids):raise ValueError('Original stream-identity denominator differs')
    rows=[];assets=set()
    for trial in trials:
        load_ref={'path':str(root/trial['akf_path']),'sha256':trial['akf_sha256']};verify_asset(load_ref)
        decoded=akf_channels(Path(load_ref['path']).read_bytes());videos=[]
        if sorted(a['official_type'] for a in trial['assets'])!=['PATIENT_VIDEO','SCREENVIDEO']:
            raise ValueError('Missing or altered original video-role pair')
        for video in trial['assets']:
            path=root/'motion'/video['local_path'];ref={'path':str(path),'sha256':video['sha256']};verify_asset(ref)
            if path.stat().st_size!=video['bytes'] or video['media']['full_video_decode']!='passed':
                raise ValueError('Original media receipt size/decode differs')
            assets.add(path.resolve());videos.append({'role':video['official_type'],'asset':ref,'media':video['media'],'source_url':video['url']})
        rows.append({'trial_id':trial['trial_id'],'implant':trial['implant'],'load':load_ref,'videos':videos,
            'load_frames':len(decoded['values']),'load_columns':decoded['names'],'load_units':decoded['units'],
            'original_cross_stream_metadata':clocks[trial['trial_id']],
            'coordinate_reporting_is_not_a_pose':True,'supplied_named_mocap_positions':[],
            'supplied_segment_rotations':[],'calibrated_camera_reference':False,
            'precise_load_video_time_alignment':False,'K_reference_qualified':False,'A_passed':False})
        if len(rows)%100==0:print(json.dumps({'records_verified':len(rows),'media_files':len(assets)}),flush=True)
    if assets!={p.resolve() for p in (root/'motion/videos').rglob('*.mp4')}:raise ValueError('Original media coverage differs')
    catalogue=json.loads((root/'motion/metadata/catalogue.json').read_text())
    if catalogue['additional'] or manifest['additional']:raise ValueError('Additional source measurements require independent audit')
    for ref in r['identity']:verify_asset(ref)
    write_new(output,{'registration':asset(registration),'rows':rows,'scope':cfg['scope'],
        'original_load_records':len(rows),'original_video_files':len(assets),
        'available_motion_evidence':'Original patient video and composited load/video; no supplied named coordinate/rotation trajectories or calibrated camera correspondence found',
        'source_media_integrity_passed':True,'A_passed':False,'K_reference_qualified':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','audit'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:audit(a.registration.resolve(),a.output.resolve())
