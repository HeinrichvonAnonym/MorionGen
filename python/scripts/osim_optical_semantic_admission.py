#!/usr/bin/env python
"""Add original-source semantic defect evidence without modifying observations."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.admission import admit_quality_records
from motiogen.evalkit.alignment.bilateral import bilateral_direction
from motiogen.evalkit.alignment.optical_sources import andy_csv
from motiogen.evalkit.alignment.optical_catalog import OpticalSourceAdmission
from motiogen.evalkit.alignment.source_catalog import ExcludedSource
from osim_alignment import environment


def read(path):return json.loads(Path(path).read_text())


def register(config,output):
    cfg=read(config);previous=OpticalSourceAdmission(ROOT/cfg['previous_admission'])
    dpath=ROOT/cfg['diagnostic'];diagnostic=read(dpath);verify_asset(diagnostic['registration'])
    definition=read(diagnostic['registration']['path'])
    if definition['config']['bilateral_pairs']['pelvis_front_rear']['markers']!=cfg['markers']:
        raise ValueError('Different raw bilateral semantics')
    rows=diagnostic['rows']
    actual={(r['source']['companion_csv']['member'],r['source']['companion_csv']['sha256'],r['actor_id']) for r in rows}
    expected={(r['member'],r['sha256'],r['actor_id']) for r in previous.document['records'] if r['decision']=='admit'}
    if actual!=expected or len(actual)!=len(rows):raise ValueError('Previous retained source denominator changed')
    if any(r['bilateral']['pelvis_front_rear']['opposed_direction_frames'] for r in rows if r['role']=='calibration'):
        raise ValueError('Calibration has the same semantic defect; cannot retain it silently')
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',dpath,Path(diagnostic['registration']['path'])}
    paths.update(Path(ref['path']) for ref in previous.references)
    paths.add(Path(previous.document['archive']['path']))
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('__init__.py','artifacts.py','admission.py','bilateral.py','optical_sources.py','optical_catalog.py','source_catalog.py'))
    refs=[asset(p) for p in sorted(paths)];snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix in ('.py','.json'):
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'config':cfg,'identity':refs,'environment':environment(),'archive':previous.document['archive'],
        'previous_admission':previous.reference,'diagnostic':asset(dpath),'k_fit_used':False,'k2_0_allowed':False})


def checked(path):
    r=read(path)
    if environment()!=r['environment']:raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def analyze(registration,output,pointer):
    r=checked(registration);previous=OpticalSourceAdmission(r['previous_admission']['path'])
    rows=deepcopy(previous.document['records']);by_member={row['member']:row for row in rows}
    diagnostic=read(r['diagnostic']['path']);confirmations=[]
    with zipfile.ZipFile(r['archive']['path']) as archive:
        for record in diagnostic['rows']:
            evidence=record['bilateral']['pelvis_front_rear']
            if not evidence['opposed_direction_frames']:continue
            ref=record['source']['companion_csv'];row=by_member[ref['member']]
            raw=archive.read(ref['member'])
            if hashlib.sha256(raw).hexdigest()!=ref['sha256'] or row['sha256']!=ref['sha256']:
                raise ValueError('Original source CSV identity changed')
            source=andy_csv(raw)
            points=source['points'][:,[source['names'].index(n) for n in r['config']['markers']]]
            confirmed=bilateral_direction(points)
            for key in ('frames','complete_nonzero_frames','opposed_direction_frames','opposed_frame_ranges'):
                if confirmed[key]!=evidence[key]:raise ValueError('Independent original CSV direction evidence differs')
            row.setdefault('semantic_defects',[]).append({'defect':'opposed_anterior_posterior_pelvic_left_right_labels',
                'diagnostic_source':record['source'],'original_csv_confirmation':confirmed,
                'source_repaired':False,'measurement_uncertainty_claimed':False})
            row['source_quality_passed']=False
            confirmations.append({'member':ref['member'],'actor_id':row['actor_id'],'frames':confirmed['opposed_direction_frames']})
    result=admit_quality_records(rows,r['config']['maximum_tail_fraction'])
    result.update(registration=asset(registration),archive=r['archive'],previous_admission=r['previous_admission'],
        diagnostic=r['diagnostic'],policy=r['config'],original_frames=sum(row['frames'] for row in rows),
        retained_frames=sum(row['frames'] for row in result['records'] if row['decision']=='admit'),
        rejected_frames=sum(row['frames'] for row in result['records'] if row['decision']=='exclude'),
        original_csv_confirmations=confirmations,original_recordings=len(rows),source_repaired=False,
        other_source_admission_changed=False,anatomical_bone_length_claimed=False)
    if len(rows)!=len(previous.document['records']):raise ValueError('Original denominator changed')
    checked(registration);write_new(output,result)
    write_new(pointer,{'schema':'active-optical-source-admission-v1','registration':asset(registration),
        'admission':asset(output),'A_passed':False,'k2_0_allowed':False})
    gate=OpticalSourceAdmission(pointer);accepted=excluded=0
    for row in result['records']:
        try:gate.resolve_for_alignment(row['member'],row['sha256'],actor_id=row['actor_id'])
        except ExcludedSource:
            if row['decision']!='exclude':raise
            excluded+=1
        else:
            if row['decision']!='admit':raise ValueError('Excluded recording entered mapping')
            accepted+=1
    write_new(output.with_name(output.stem+'_routing.json'),{'pointer':asset(pointer),'all_original_records':len(rows),
        'retained_resolved':accepted,'excluded_rejected':excluded,'new_original_csv_defects':confirmations,
        'A_passed':False,'k2_0_allowed':False})
    print(json.dumps({'original':len(rows),'retained':accepted,'excluded':excluded,'new_defects':len(confirmations),'actors':result['actors']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','analyze','register-raw','diagnose-raw','summarize-raw']);p.add_argument('--config',type=Path)
    p.add_argument('--index',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--pointer',type=Path)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='register-raw':
        from motiogen.evalkit.alignment.bilateral import register_raw
        register_raw(a.config.resolve(),a.output.resolve(),ROOT)
    elif a.phase=='diagnose-raw':
        from motiogen.evalkit.alignment.bilateral import run_raw
        run_raw(a.registration.resolve(),a.output.resolve())
    elif a.phase=='summarize-raw':
        from motiogen.evalkit.alignment.bilateral import summarize_raw
        summarize_raw(a.index.resolve(),a.output.resolve())
    else:analyze(a.registration.resolve(),a.output.resolve(),a.pointer.resolve())
