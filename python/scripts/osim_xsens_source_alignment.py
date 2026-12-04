#!/usr/bin/env python
"""Decode every admitted original Andy MVN record and freeze shared clusters."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.c3d_points import IntelIntegerPoints
from motiogen.evalkit.alignment.marker_clusters import calibrate,track,distance_profile
from motiogen.evalkit.alignment.optical_catalog import OpticalSourceAdmission


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());admission=OpticalSourceAdmission(ROOT/cfg['source_admission'])
    optical_path=ROOT/cfg['optical_registration'];optical=json.loads(optical_path.read_text())
    calibration={a['actor_id']:{Path(x['member']).name.replace('.qualisys.c3d','.xsens.c3d')
                               for x in a['calibration']} for a in optical['actors']}
    if set(calibration)!={a for a,d in admission.actor_decisions.items() if d=='admit'}:
        raise ValueError('Frozen actor source admission/calibration differs')
    source_archive=asset(cfg['archive']);rows=[];seen=set()
    with zipfile.ZipFile(cfg['archive']) as z:
        members=sorted(n for n in z.namelist() if n.endswith('.c3d'))
        if cfg.get('source_scope')=='independent_xsens':
            grouped={}
            for member in members:
                match=re.fullmatch(r'Participant_(\d+)_Setup_([AB])_Seq_(\d+)_Trial_(\d+)\.xsens\.c3d',Path(member).name)
                if not match:raise ValueError('Unknown original MVN source name')
                grouped.setdefault('andy/'+match[1],{}).setdefault(int(match[3]),[]).append(Path(member).name)
            for actor,sequences in grouped.items():
                if actor not in calibration:
                    if len(sequences)<2:raise ValueError('Independent source requires two calibration actions')
                    calibration[actor]={sorted(sequences[s])[0] for s in sorted(sequences)[:2]}
        for member in members:
            name=Path(member).name;match=re.fullmatch(r'Participant_(\d+)_Setup_([AB])_Seq_(\d+)_Trial_(\d+)\.xsens\.c3d',name)
            if not match:raise ValueError('Unknown original MVN source name')
            actor='andy/'+match[1]
            companion='qualisys_csv/Participant_'+match[1]+'/'+name.replace('.xsens.c3d','.qualisys.csv')
            decision=admission.rows.get(companion)
            if decision is None or decision['actor_id']!=actor:raise ValueError('Unregistered actor/record pairing')
            seen.add(companion);raw=z.read(member);decoded=IntelIntegerPoints(raw)
            excluded=decision['decision']!='admit' and cfg.get('source_scope')!='independent_xsens'
            role='excluded' if excluded else ('calibration' if name in calibration[actor] else 'validation')
            rows.append({'member':member,'sha256':hashlib.sha256(raw).hexdigest(),'actor_id':actor,
                         'role':role,'frames':decoded.frames,'names':decoded.names,'rate_hz':decoded.rate,
                         'scale_m':decoded.quantization_step_m,'source_admission_record':decision,
                         'action':'sequence_'+match[3]})
    if seen!=set(admission.rows):raise ValueError('Incomplete original source correspondence')
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',optical_path,
           Path(cfg['decoder_python']),Path(cfg['manual'])}
    paths.update(Path(ref['path']) for ref in admission.references)
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py','c3d_points.py','marker_clusters.py','optical_catalog.py','source_catalog.py'))
    for site in Path(cfg['decoder_python']).parent.parent.glob('lib/python*/site-packages'):
        paths.update(p for p in (site/'ezc3d').rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    refs=[asset(p) for p in sorted(paths)]+[source_archive]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    native_environment=json.loads(subprocess.run([cfg['decoder_python'],'-B','-c',
        'import json,sys; sys.path.insert(0,sys.argv[1]); from osim_alignment import environment; print(json.dumps(environment()))',
        str(ROOT/'python/scripts')],text=True,capture_output=True,check=True).stdout)
    write_new(output,{'schema':'andy-mvn-source-registration-v1','config':cfg,'sources':rows,
        'identity':refs,'archive':source_archive,'environment':environment(),
        'decoder_environment':native_environment,
        'source_admission':admission.references,'calibration_reference':asset(optical_path),
        'data_use':'All original records registered, prior calibration identities preserved; all remaining admitted records validate. No blind-unexposed claim.',
        'k_fit_used':False,'k2_0_allowed':False})
    print(json.dumps({'original_records':len(rows),'included_for_independent_check':sum(s['role']!='excluded' for s in rows),
                      'frames':sum(s['frames'] for s in rows),'calibration':sum(s['role']=='calibration' for s in rows)}),flush=True)


def checked(path):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if Path(sys.executable).resolve()!=Path(r['config']['decoder_python']).resolve():raise ValueError('Wrong registered source decoder environment')
    if environment()!=r['decoder_environment']:raise ValueError('Source decoder environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def read_source(z,row):
    raw=z.read(row['member'])
    if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Original source changed')
    decoded=IntelIntegerPoints(raw)
    if decoded.frames!=row['frames'] or decoded.names!=row['names'] or decoded.rate!=row['rate_hz']:
        raise ValueError('Original point correspondence/clock changed')
    p=decoded.parameters
    if (p['MANUFACTURER:COMPANY'].strings()!=['Xsens Technologies B.V.']
            or p['MANUFACTURER:SOFTWARE'].strings()!=['Xsens MVN C3D Exporter']
            or p['POINT:X_SCREEN'].strings()!=['-Y'] or p['POINT:Y_SCREEN'].strings()!=['+Z']):
        raise ValueError('Unverified exporter/world-axis convention')
    return decoded


def cluster_record(decoded,row,cluster):
    points=decoded.points.copy();points[~decoded.valid]=np.nan
    return {'points':points[:,[decoded.names.index(n) for n in cluster['markers']]],
            'recording_id':row['member']}


def run(registration,output):
    import ezc3d
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    templates={};results=[];calibration_paths={};cfg=r['config']
    with zipfile.ZipFile(r['archive']['path']) as z:
        for actor in sorted({s['actor_id'] for s in r['sources'] if s['role']!='excluded'}):
            rows=[s for s in r['sources'] if s['actor_id']==actor and s['role']=='calibration']
            if len(rows)!=2 or len({s['action'] for s in rows})!=2:raise ValueError('Two predeclared distinct calibration actions required')
            decoded=[read_source(z,row) for row in rows];model={}
            for name,cluster in cfg['clusters'].items():
                records=[cluster_record(d,row,cluster) for d,row in zip(decoded,rows)]
                model[name]=calibrate(records,cluster['support'])
            path=output/(actor.replace('/','_')+'_calibration.json')
            write_new(path,{'actor_id':actor,'registration':asset(registration),'templates':model,
                'scope':'Frozen geometry of declared exported virtual landmark clusters; anatomical joint centres, full actor and measurement accuracy unqualified',
                'k_fit_used':False,'A_qualified':False})
            templates[actor]=model;calibration_paths[actor]=asset(path)
        for row in r['sources']:
            if row['role']=='excluded':
                results.append(dict(row,status='excluded_by_original_source_admission'));continue
            d=read_source(z,row);copy,edits=d.sdk_compatible_metadata_copy()
            oracle_path=output/'oracle_input.c3d';oracle_path.write_bytes(copy)
            # A source metadata compatibility copy is sufficient: no point bytes,
            # offsets, units, scale, timestamps or point names have changed.
            oracle=ezc3d.c3d(str(oracle_path));oracle_path.unlink()
            xyz=oracle['data']['points'][:3].transpose(2,1,0)*.001
            labels=list(oracle['parameters']['POINT']['LABELS']['value'])
            if labels!=d.names or xyz.shape!=d.points.shape:raise ValueError('Independent SDK dropped source fields/frames')
            # Integer and float32 input promotion to double is exact. Two
            # independent scale/unit multiplications give this forward bound;
            # no model or source quantization error is added to decoder equality.
            gamma=4*np.finfo(float).eps/(1-4*np.finfo(float).eps)
            bound=gamma*np.maximum(np.abs(d.points),np.finfo(float).tiny)
            difference=np.abs(xyz-d.points)
            decode_passed=bool(np.all(difference<=bound))
            clusters={}
            for name,cluster in cfg['clusters'].items():
                record=cluster_record(d,row,cluster);_,result=track(record['points'],templates[row['actor_id']][name],row['member'])
                result['source_shape']=distance_profile(record['points'],cluster['markers'])
                clusters[name]=result
            result=dict(row,status='decoded' if decode_passed else 'decoder_disagreement',
                source_point_count=d.count,missing_source_points=int((~d.valid).sum()),
                source_to_sdk_max_m=float(difference.max()),decoder_numeric_passed=decode_passed,
                oracle_metadata_edits=edits,original_point_payload_changed=False,
                frozen_calibration=calibration_paths[row['actor_id']],clusters=clusters,
                world_convention='Source right-handed Z-up; +Z screen-up confirmed. No fitted world alignment.',
                observation_scope='All 64 exported virtual landmark positions retained. No unprovided joint orientations or centres invented.',
                A_qualified=False,k_fit_used=False)
            path=output/(Path(row['member']).stem+'.json');write_new(path,result)
            results.append({'member':row['member'],'actor_id':row['actor_id'],'role':row['role'],'frames':row['frames'],
                            'status':result['status'],'result':asset(path)})
            print(json.dumps({'source':Path(row['member']).name,'status':result['status'],'frames':d.frames,
                              'elapsed_s':time.monotonic()-started}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'sources':results,
        'calibrations':calibration_paths,'elapsed_s':time.monotonic()-started,'decoder_environment':r['decoder_environment'],
        'complete_admitted_decode_passed':all(s['status']=='decoded' for s in results if s['role']!='excluded'),
        'measurement_uncertainty':'No independent measurement bound supplied; encoding resolution is not sensor accuracy.',
        'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
