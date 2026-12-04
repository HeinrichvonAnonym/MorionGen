#!/usr/bin/env python
"""Preserve original nested knee-challenge motion representations and identities."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import shutil
import sys
import tempfile
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());root=Path(cfg['source_root'])
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/'utils/motiogen/evalkit/alignment/artifacts.py'}
    paths.update(root/n for n in ('index.json','SHA256SUMS'));archives=[]
    for name in cfg['archives']:
        ref=asset(root/'files'/name);archives.append(ref);print(json.dumps({'registered':name}),flush=True)
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'identity':refs,'archives':archives,'environment':environment(),'A_passed':False,'k2_0_allowed':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen source/OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def prepare(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);rows=[];inventories=[]
    def extract(z,archive,chain,base):
        inventory=[]
        for item in z.infolist():
            if item.is_dir():continue
            name=PurePosixPath(item.filename.replace('\\','/'))
            if name.is_absolute() or '..' in name.parts:raise ValueError('Unregistered archive traversal')
            inventory.append({'member':str(name),'bytes':item.file_size,'crc32':item.CRC})
            suffix=name.suffix.lower();stem=name.stem
            category=('original_trc' if suffix=='.trc' else 'synchronized_trajectory_csv'
                if suffix=='.csv' and 'trajector' in stem.lower() else 'source_definition'
                if suffix in ('.txt','.pdf','.cal','.osim','.xml') else None)
            if category is None:continue
            if name.name.startswith('._') or '__MACOSX' in name.parts:category='source_metadata_sidecar'
            target=base/str(name);target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
            rows.append({'archive':archive,'nested_chain':chain,'member':str(name),'extracted':asset(target),
                'category':category,'source_bytes':item.file_size,
                'actor_code_hint_not_verified':re.split(r'[_\d]',name.name)[0].lower() if category.endswith(('trc','csv')) else None,
                'actor_identity_qualified':False,'original_source_modified':False})
        inventories.append({'archive':archive,'nested_chain':chain,'entries':inventory})
    for archive in r['archives']:
        verify_asset(archive);competition=Path(archive['path']).name.split('.')[0];base=output/('competition_'+competition)
        with zipfile.ZipFile(archive['path']) as outer:
            extract(outer,archive,[],base/'outer')
            for name in outer.namelist():
                if not name.lower().endswith('.zip') or not any(token in name.lower() for token in ('motion data','opensim model')):continue
                print(json.dumps({'archive':Path(archive['path']).name,'nested':name,'status':'reading_original_motion_members'}),flush=True)
                # Only the selected nested container is temporarily spooled;
                # raw images/CT/MR/videos are not copied into this A worktree.
                with tempfile.TemporaryFile(dir=output) as spool:
                    digest=hashlib.sha256()
                    with outer.open(name) as source:
                        for block in iter(lambda:source.read(1024*1024),b''):spool.write(block);digest.update(block)
                    spool.seek(0)
                    with zipfile.ZipFile(spool) as nested:
                        extract(nested,archive,[{'member':name,'sha256':digest.hexdigest()}],base/Path(name).stem)
        verify_asset(archive)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'rows':rows,'archive_inventories':inventories,
        'scope':r['config']['scope'],'A_passed':False,'k2_0_allowed':False})
    from collections import Counter
    print(json.dumps({'categories':dict(Counter(row['category'] for row in rows))}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','prepare'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:prepare(a.registration.resolve(),a.output.resolve())
