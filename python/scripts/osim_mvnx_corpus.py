#!/usr/bin/env python
"""Decode the complete original MVNX corpus while verified archive chunks arrive."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import sys
import time
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.completed_ranges import CompletedRanges,MissingSourceRange
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new,identity
from motiogen.evalkit.alignment.mvnx_source import read
from motiogen.evalkit.alignment.mvnx_identity import source_identity


def replace_progress(path, value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def view_for(source):
    return CompletedRanges(Path(source['config']['destination']+'.ranges'),
        expected_size=source['config']['expected_bytes'],expected_url=source['transfer_url'])


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text())
    apath,opath=ROOT/cfg['asset_registration'],ROOT/cfg['original_c3d_registration']
    source=json.loads(apath.read_text());original=json.loads(opath.read_text())
    expected={Path(s['member']).name.replace('.c3d','.mvnx'):s for s in original['sources']}
    if len(expected)!=len(original['sources']) or original['config'].get('source_scope')!='independent_xsens':
        raise ValueError('Original whole-source identity ledger is incomplete or conditional on optical exclusion')
    actor_ids=sorted({s['actor_id'].split('/')[1] for s in expected.values()})
    with view_for(source) as view:
        with zipfile.ZipFile(view) as archive:
            infos=[i for i in archive.infolist() if not i.is_dir()]
            members=[]
            for i in infos:
                match=re.fullmatch(r'xens_mnvx/Participant_(\d+)\.zip',i.filename)
                if not match:raise ValueError('Unexpected original outer archive member')
                members.append({'member':i.filename,'actor_id':'andy/'+match[1],
                    'crc32':i.CRC,'bytes':i.file_size,'compressed_bytes':i.compress_size,'header_offset':i.header_offset})
            if sorted(m['actor_id'].split('/')[1] for m in members)!=actor_ids:
                raise ValueError('Native actor denominator differs from the original source ledger')
        directory_chunks=[{'path':s['path'],'sha256':s['sha256']} for s in view.used_sources()]
    resumed=[]
    if cfg.get('reuse_decoded_directory'):
        prior_path=ROOT/cfg['reuse_corpus_registration'];prior=json.loads(prior_path.read_text())
        if prior['expected_records']!=expected or prior['asset_registration']!=asset(apath):
            raise ValueError('Reuse cannot change the original source roster or archive identity')
        for path in sorted((ROOT/cfg['reuse_decoded_directory']).glob('Participant_*.xsens.json')):
            record=json.loads(path.read_text());key=Path(record['member']).name
            if key not in expected or record['original_c3d_correspondence']!=expected[key]:
                raise ValueError('Prior decoded source is not in the identical frozen roster')
            if not record['inner_member_crc_passed'] or record['frames']!=expected[key]['frames']:
                raise ValueError('Prior source did not pass complete payload/clock checks')
            labels=cfg.get('source_subject_labels',{}).get(record['actor_id'],[record['actor_id'].split('/')[1]])
            source_identity(record['definition'],record['member'],record['actor_id'],key,labels)
            verify_asset(record['states'])
            resumed.append({'receipt':asset(path),'states':record['states']})
    paths=[config,Path(__file__),apath,opath,ROOT/'python/scripts/osim_alignment.py',
           ROOT/'utils/motiogen/completed_ranges.py',ROOT/'utils/motiogen/evalkit/alignment/mvnx_source.py',
           ROOT/'utils/motiogen/evalkit/alignment/mvnx_identity.py',
           ROOT/'utils/motiogen/evalkit/alignment/artifacts.py']
    if cfg.get('reuse_corpus_registration'):paths.append(ROOT/cfg['reuse_corpus_registration'])
    paths.extend(ROOT/p for p in cfg.get('subject_label_evidence',[]))
    refs=[asset(p) for p in paths]+directory_chunks
    refs.extend(ref for row in resumed for ref in (row['receipt'],row['states']))
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('python','utils','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'original-mvnx-corpus-registration-v1','config':cfg,'asset_registration':asset(apath),
        'original_c3d_registration':asset(opath),'expected_records':expected,'outer_members':members,
        'identity':refs,'reused_decoded_records':resumed,
        'environment':environment(),'A_qualified':False,'k_fit_used':False})


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong registered OpenSim source-decoding environment')
    for ref in r['identity']:verify_asset(ref)
    return r


class DigestReader:
    def __init__(self,stream):self.stream=stream;self.digest=hashlib.sha256();self.count=0
    def read(self,count=-1):
        data=self.stream.read(count);self.digest.update(data);self.count+=len(data);return data


def complete_member(view,member):
    offset=member['header_offset']
    if not view.available(offset,30):return False
    view.seek(offset);header=view.read(30)
    if header[:4]!=b'PK\x03\x04':raise ValueError('Wrong original archive header')
    n,x=struct.unpack_from('<HH',header,26)
    return view.available(offset,30+n+x+member['compressed_bytes'])


def extract_participant(archive,member,directory):
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/Path(member['member']).name
    receipt=destination.with_suffix('.source.json')
    if destination.exists():
        if not receipt.exists():raise ValueError('Existing participant asset lacks its original source receipt')
        old=json.loads(receipt.read_text());verify_asset(old['asset'])
        if old['original']!=member:raise ValueError('Existing participant belongs to another original archive')
        return old['asset']
    partial=destination.with_suffix('.part')
    if partial.exists():partial.rename(partial.with_name(partial.name+'.retained_'+str(time.time_ns())))
    digest=hashlib.sha256();size=0
    with archive.open(member['member']) as stream,partial.open('wb') as out:
        while block:=stream.read(8*1024**2):
            out.write(block);digest.update(block);size+=len(block)
    if size!=member['bytes']:raise ValueError('Original participant size differs')
    partial.replace(destination)
    ref={'path':str(destination),'sha256':digest.hexdigest()}
    write_new(receipt,{'original':member,'asset':ref,'outer_member_crc_passed':True,
        'whole_archive_MD5_qualification':'separate final receipt required'})
    return ref


def decode_participant(ref,member,r,output,rows,progress):
    with zipfile.ZipFile(ref['path']) as archive:
        infos=[i for i in archive.infolist() if not i.is_dir()]
        actor_expected={n:s for n,s in r['expected_records'].items() if s['actor_id']==member['actor_id']}
        names=[Path(i.filename).name for i in infos]
        if len(set(names))!=len(names) or set(names)!=set(actor_expected):
            raise ValueError('Original native motion roster differs; no failed motion may disappear')
        for info in infos:
            key=Path(info.filename).name;expected=actor_expected[key]
            stem=key.removesuffix('.mvnx');path=output/(stem+'.json')
            if any(row['member']==info.filename for row in rows):
                if not path.exists():raise ValueError('Frozen reused source receipt is missing')
                continue
            with archive.open(info) as stream:
                reader=DigestReader(stream)
                motion=read(reader)
                if reader.read():raise ValueError('Original XML reader did not consume all source bytes')
            if reader.count!=info.file_size:raise ValueError('Original XML size differs')
            d=motion.definition
            labels=r['config'].get('source_subject_labels',{}).get(expected['actor_id'],[expected['actor_id'].split('/')[1]])
            actor_identity=source_identity(d,info.filename,expected['actor_id'],key,labels)
            if len(motion.positions_m)!=expected['frames']:
                raise ValueError('Complete native frame count differs from original C3D correspondence: '+key)
            states=output/(stem+'.npz')
            np.savez_compressed(states,q_wxyz=motion.orientations_wxyz,p_m=motion.positions_m,
                indices=motion.indices,times_ms=motion.times_ms)
            geometry={'tree':d['tree'],'segments':d['segments']}
            result={'actor_id':member['actor_id'],'member':info.filename,'source_sha256':reader.digest.hexdigest(),
                'source_bytes':reader.count,'source_crc32':info.CRC,'inner_member_crc_passed':True,
                'participant_archive':ref,'original_c3d_correspondence':expected,'definition':d,
                'source_actor_identity':actor_identity,
                'declared_geometry_identity':identity(geometry),'states':asset(states),
                'frames':len(motion.positions_m),'available_source_fields':motion.available_fields,
                'decoded_fields':['orientation','position','index','time'],
                'role':expected['role'],'whole_archive_qualification':'pending separate final receipt',
                'A_qualified':False,'k_fit_used':False}
            write_new(path,result)
            row={'actor_id':member['actor_id'],'member':info.filename,'role':expected['role'],
                 'frames':result['frames'],'result':asset(path),'states':result['states'],'status':'decoded'}
            rows.append(row);progress()
            print(json.dumps({'actor':member['actor_id'],'record':key,'frames':result['frames'],
                              'decoded_records':len(rows)}),flush=True)


def run(registration,output):
    r=checked(registration);cfg=r['config'];output.mkdir(parents=True,exist_ok=False)
    source=json.loads(Path(r['asset_registration']['path']).read_text())
    pending=list(r['outer_members']);rows=[];actors=[];started=time.monotonic()
    for saved in r.get('reused_decoded_records',[]):
        old=Path(saved['receipt']['path']);record=json.loads(old.read_text());target=output/old.name
        shutil.copyfile(old,target)
        rows.append({'actor_id':record['actor_id'],'member':record['member'],'role':record['role'],
            'frames':record['frames'],'result':asset(target),'states':record['states'],'status':'decoded',
            'reused_from_immutable_receipt':saved['receipt']})
    progress_path=output/'progress.json';state=['decoding_available_originals']
    def progress():
        replace_progress(progress_path,{'title':'Andy 原生 MVNX 全量解码','state':state[0],
            'message':f'{len(rows)}/{len(r["expected_records"])} 条原始动作，{len(actors)}/{len(r["outer_members"])} 位演员；源记录与观测原值不变',
            'decoded_records':len(rows),'expected_records':len(r['expected_records']),
            'decoded_frames':sum(x['frames'] for x in rows),'complete_actors':len(actors),
            'elapsed_s':time.monotonic()-started,'A_qualified':False})
    with view_for(source) as view,zipfile.ZipFile(view) as archive:
        while pending:
            processed=False
            for member in list(pending):
                if not complete_member(view,member):continue
                state[0]='decoding_available_originals';progress()
                ref=extract_participant(archive,member,Path(cfg['participant_archive_directory']))
                decode_participant(ref,member,r,output,rows,progress)
                actors.append({'actor_id':member['actor_id'],'participant_archive':ref})
                pending.remove(member);processed=True;progress()
            if not processed:
                state[0]='waiting_for_original_source_bytes';progress()
                if time.monotonic()-started>cfg['maximum_source_wait_s']:
                    raise TimeoutError('Original archive bytes unavailable; retain all completed source evidence')
                time.sleep(5)
    verified_path=ROOT/cfg['verified_archive_receipt']
    while not verified_path.exists():
        state[0]='waiting_for_publisher_archive_checksum';progress()
        if time.monotonic()-started>cfg['maximum_source_wait_s']:raise TimeoutError('Publisher archive verification missing')
        time.sleep(5)
    verification=json.loads(verified_path.read_text())
    if (verification['status']!='official_content_verified'
            or verification['md5']!=source['config']['expected_md5']
            or verification['registration']!=r['asset_registration']):
        raise ValueError('Wrong whole-file publisher verification')
    verify_asset(verification['asset']);checked(registration)
    if len(rows)!=len(r['expected_records']):raise ValueError('Original source denominator changed')
    write_new(output/'index.json',{'registration':asset(registration),'publisher_archive_verification':asset(verified_path),
        'actors':actors,'records':rows,'complete_original_decode':True,
        'source_frames':sum(x['frames'] for x in rows),'elapsed_s':time.monotonic()-started,
        'A_qualified':False,'k2_0_allowed':False,'k_fit_used':False})
    state[0]='completed';progress()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:
        try:run(a.registration.resolve(),a.output.resolve())
        except Exception as error:
            progress_path=a.output.resolve()/'progress.json'
            if progress_path.exists():
                old=json.loads(progress_path.read_text())
                replace_progress(progress_path,old|{'state':'failed','error':str(error),
                    'message':'完整原生解码中止，已完成记录保留：'+str(error)})
            raise
