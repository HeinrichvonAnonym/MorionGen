#!/usr/bin/env python
"""Apply preregistered, literal source-correspondence quality rules to all Andy CSVs."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.optical_sources import andy_csv,coincident_named_markers
from motiogen.evalkit.alignment.admission import admit_quality_records
from osim_alignment import environment


def register(config,output):
    cfg=json.loads(config.read_text());archive=asset(cfg['archive']);rows=[]
    with zipfile.ZipFile(archive['path']) as z:
        for info in sorted(z.infolist(),key=lambda i:i.filename):
            if info.is_dir() or not info.filename.endswith('.csv'):continue
            match=re.fullmatch(r'Participant_(\d+)_Setup_([AB])_Seq_(\d+)_Trial_(\d+)\.qualisys\.csv',Path(info.filename).name)
            if not match:raise ValueError('Unresolved original CSV identity: '+info.filename)
            rows.append({'actor_id':'andy/'+match[1],'source_id':archive['path']+'#'+info.filename,
                         'member':info.filename,'archive_bytes':info.file_size,'archive_crc32':info.CRC})
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    refs=[asset(p) for p in sorted(paths)]+[archive]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'optical-source-quality-v1','config':cfg,'archive':archive,'records':rows,
        'identity':refs,'environment':environment(),'data_use':'52 records previously exposed; this frozen rule now scans the full original archive. No model or limit fitting.',
        'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(rows),'original recordings',flush=True)


def checked(path):
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def inspect(job):
    archive,row,groups=job
    with zipfile.ZipFile(archive) as z:payload=z.read(row['member'])
    if len(payload)!=row['archive_bytes']:raise ValueError('Original member size changed')
    source=andy_csv(payload);quality=coincident_named_markers(source['points'],source['names'],groups)
    result=dict(row,sha256=hashlib.sha256(payload).hexdigest(),frames=len(source['times']),quality=quality,
                source_quality_passed=quality['source_quality_passed'])
    print(json.dumps({'source':Path(row['member']).name,'frames':len(source['times']),'duplicate_marker_pairs':len(quality['faults'])}),flush=True)
    return result


def analyze(registration,output):
    r=checked(registration);cfg=r['config']
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        rows=list(pool.map(inspect,[(r['archive']['path'],row,cfg['distinct_attachment_groups']) for row in r['records']]))
    result=admit_quality_records(rows,cfg['maximum_tail_fraction']);checked(registration)
    result.update(registration=asset(registration),archive=r['archive'],policy=cfg,
        original_frames=sum(row['frames'] for row in rows),
        retained_frames=sum(row['frames'] for row in result['records'] if row['decision']=='admit'),
        rejected_frames=sum(row['frames'] for row in result['records'] if row['decision']=='exclude'))
    write_new(output,result);print(json.dumps(result['actors']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','analyze'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:analyze(a.registration.resolve(),a.output.resolve())
