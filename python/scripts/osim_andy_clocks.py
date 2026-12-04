#!/usr/bin/env python
"""Freeze and recover all Andy export clocks without fitting a temporal offset."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.source_clocks import mvnx_clock,native_clock_arrays,c3d_export_clock,optical_csv_clock


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text()); index_path=ROOT/cfg['corpus_index']
    index=json.loads(index_path.read_text()); verify_asset(index['publisher_archive_verification'])
    c3d_path=ROOT/cfg['c3d_registration']; c3d=json.loads(c3d_path.read_text())
    verify_asset(c3d['archive']); optical=asset(cfg['optical_archive'])
    actors={}; archives={}; refs=[asset(config),asset(index_path),asset(c3d_path),index['publisher_archive_verification']]
    for row in index['records']:
        verify_asset(row['result']); d=json.loads(Path(row['result']['path']).read_text())
        archives[d['participant_archive']['path']]=d['participant_archive']
        actors.setdefault(row['actor_id'],[]).append(row);refs.append(row['result'])
    if cfg.get('reuse_clock_index'):
        prior_path=ROOT/cfg['reuse_clock_index'];prior=json.loads(prior_path.read_text());refs.append(asset(prior_path))
        cached={}
        for actor in prior['actors']:
            verify_asset(actor['result']);refs.append(actor['result'])
            for row in json.loads(Path(actor['result']['path']).read_text())['records']:
                verify_asset(row['result']);cache=json.loads(Path(row['result']['path']).read_text())
                if 'clock_arrays' not in cache:raise ValueError('Incomplete raw-clock cache cannot be reused')
                verify_asset(cache['clock_arrays']);cached[cache['member']]=row['result']
                refs.extend([row['result'],cache['clock_arrays']])
        if set(cached)!={row['member'] for rows in actors.values() for row in rows}:
            raise ValueError('Cached raw-clock roster differs from complete original records')
        for rows in actors.values():
            for row in rows:row['clock_cache']=cached[row['member']]
    for ref in archives.values():verify_asset(ref)
    if sum(map(len,actors.values()))!=195 or len(actors)!=13:
        raise ValueError('Full original Andy denominator required')
    paths=[Path(__file__),ROOT/'python/scripts/osim_alignment.py']
    paths.extend(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('source_clocks.py','c3d_points.py','artifacts.py'))
    refs.extend(asset(p) for p in paths)
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config','python','utils'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'config':cfg,'actors':actors,'identity':refs,'archives':list(archives.values()),
        'c3d_archive':c3d['archive'],'optical_archive':optical,'environment':environment(),
        'frames':index['source_frames'],'original_records':195,'A_qualified':False,'K_used':False})


def actor_run(actor,rows,r,directory):
    output=Path(directory)/actor.replace('/','_');output.mkdir(exist_ok=False);results=[]
    first=json.loads(Path(rows[0]['result']['path']).read_text())
    with zipfile.ZipFile(first['participant_archive']['path']) as native,zipfile.ZipFile(r['c3d_archive']['path']) as c3d,zipfile.ZipFile(r['optical_archive']['path']) as optical:
        for row in rows:
            started=time.monotonic();verify_asset(row['result']);d=json.loads(Path(row['result']['path']).read_text())
            result={'actor_id':actor,'member':row['member'],'source':row['result'],'role':row['role'],
                'previously_exposed':True,'A_qualified':False,'K_allowed':False,'motion_time_search_used':False}
            try:
                if row.get('clock_cache'):
                    cache=json.loads(Path(row['clock_cache']['path']).read_text())
                    if cache['source']!=row['result'] or cache['source_sha256']!=d['source_sha256']:
                        raise ValueError('Cached clocks belong to another XML identity')
                    with np.load(cache['clock_arrays']['path']) as z:attrs=[json.loads(v) for v in z['original_attributes_json']]
                    digest=cache['source_sha256'];size=d['source_bytes'];result['reused_clock_evidence']=row['clock_cache']
                else:
                    with native.open(row['member']) as stream:attrs,digest,size=mvnx_clock(stream)
                if digest!=d['source_sha256'] or size!=d['source_bytes']:raise ValueError('Original XML identity changed')
                verify_asset(row['states'])
                with np.load(row['states']['path']) as z:
                    arrays,report=native_clock_arrays(attrs,z['indices'],z['times_ms'],float(d['definition']['subject']['frameRate']))
                native_path=output/(Path(row['member']).stem+'.clocks.npz');np.savez_compressed(native_path,**arrays)
                result.update(native_clock=report,clock_arrays=asset(native_path),source_sha256=digest)
                paired=d['original_c3d_correspondence']; raw=c3d.read(paired['member'])
                if hashlib.sha256(raw).hexdigest()!=paired['sha256']:raise ValueError('Original C3D identity changed')
                result['c3d_clock']=c3d_export_clock(raw,d['definition'],report)
                optical_record=paired['source_admission_record'];csv_raw=optical.read(optical_record['member'])
                if hashlib.sha256(csv_raw).hexdigest()!=optical_record['sha256']:raise ValueError('Original optical CSV identity changed')
                times,tokens,rate=optical_csv_clock(csv_raw)
                csv_path=output/(Path(row['member']).stem+'.optical_clocks.npz')
                np.savez_compressed(csv_path,absolute_seconds=times,source_tokens=tokens)
                native_start=report['first_absolute_ms']/1000.;native_end=report['last_absolute_ms']/1000.
                result['optical_clock']={'source':optical_record,'arrays':asset(csv_path),'frames':len(times),'rate_hz':rate,
                    'first_absolute_s':float(times[0]),'last_absolute_s':float(times[-1]),
                    'start_difference_to_native_s':float(times[0]-native_start),
                    'end_difference_to_native_s':float(times[-1]-native_end),
                    'timestamp_interval_overlap_s':float(max(0.,min(times[-1],native_end)-max(times[0],native_start))),
                    'physical_synchronization_qualified':False,'clock_repaired':False}
                result['status']='clock_evidence_preserved'
            except (ValueError,KeyError,OSError) as exc:
                result.update(status='failed',error=str(exc))
            result['elapsed_s']=time.monotonic()-started
            path=output/(Path(row['member']).stem+'.json');write_new(path,result)
            results.append({'member':row['member'],'result':asset(path),'status':result['status'],'frames':row['frames']})
            print(json.dumps({'actor':actor,'record':row['member'],'status':result['status'],'elapsed_s':result['elapsed_s']}),flush=True)
    value={'actor_id':actor,'records':results,'frames':sum(row['frames'] for row in results),'A_qualified':False}
    return write_new(output/'index.json',value)


def run(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();completed=[]
    def update(state,error=None):
        tmp=output/'progress.tmp';tmp.write_text(json.dumps({'state':state,'title':'Andy 原始时钟与跨格式身份核验',
            'message':f'{len(completed)}/13 位演员；全部 195 条记录；没有搜索时间偏移',
            'completed_actors':len(completed),'original_records':195,'elapsed_s':time.monotonic()-started,
            'error':error,'A_qualified':False},ensure_ascii=False,indent=2)+'\n');tmp.replace(output/'progress.json')
    update('running')
    try:
        with ProcessPoolExecutor(max_workers=r['config']['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs={pool.submit(actor_run,a,rows,r,str(output)):a for a,rows in r['actors'].items()}
            for future in as_completed(jobs):
                completed.append({'actor_id':jobs[future],'result':future.result()});update('running')
        for ref in r['identity']+r['archives']+[r['c3d_archive'],r['optical_archive']]:verify_asset(ref)
        failed=[]
        for a in completed:
            d=json.loads(Path(a['result']['path']).read_text());failed.extend(row for row in d['records'] if row['status']=='failed')
        write_new(output/'index.json',{'registration':asset(registration),'actors':completed,'failed_records':failed,
            'original_records':195,'original_frames':r['frames'],'elapsed_s':time.monotonic()-started,'A_qualified':False,'K_allowed':False})
        update('completed_with_failures' if failed else 'completed')
    except BaseException as exc:
        update('failed',str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run','bind-protocol','audit-timecodes'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='bind-protocol':
        from motiogen.evalkit.alignment.source_clocks import bind_acquisition_protocol
        bind_acquisition_protocol(a.config.resolve(),a.output.resolve())
    elif a.phase=='audit-timecodes':
        from motiogen.evalkit.alignment.source_clocks import audit_timecodes
        audit_timecodes(a.config.resolve(),a.output.resolve(),ROOT)
    else:run(a.registration.resolve(),a.output.resolve())
