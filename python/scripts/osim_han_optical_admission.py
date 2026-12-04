#!/usr/bin/env python
"""Quarantine independently diagnosed original optical defects; never repair."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.admission import admit_quality_records
from motiogen.evalkit.alignment.c3d_points import parameters
from motiogen.evalkit.alignment.optical_catalog import FileOpticalSourceAdmission
from motiogen.evalkit.alignment.source_catalog import ExcludedSource
from osim_alignment import environment


def read(path):return json.loads(Path(path).read_text())


def register(config,output):
    cfg=read(config);diagnostic=read(ROOT/cfg['diagnostic']);r=read(diagnostic['registration']['path'])
    if r['config']['registration']!=cfg['original_registration']:raise ValueError('Different source diagnosis registration')
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/cfg['original_registration'],
           ROOT/cfg['diagnostic'],Path(diagnostic['registration']['path'])}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('artifacts.py','admission.py','c3d_points.py','optical_catalog.py','source_catalog.py'))
    refs=[asset(p) for p in sorted(paths)];snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'config':cfg,'identity':refs,'original_registration':asset(ROOT/cfg['original_registration']),
        'diagnostic':asset(ROOT/cfg['diagnostic']),'environment':environment(),'source':'han_optical',
        'A_qualified':False,'k2_0_allowed':False})


def checked(path):
    r=read(path)
    if environment()!=r['environment']:raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def analyze(registration,output,pointer):
    r=checked(registration);original=read(r['original_registration']['path']);d=read(r['diagnostic']['path'])
    expected={(a['actor_id'],s['path'],s['sha256']) for a in original['actors'] for role in ('calibration','validation') for s in a[role]}
    actual={(a['actor_id'],a['source']['path'],a['source']['sha256']) for a in d['rows']}
    if expected!=actual or len(actual)!=len(d['rows']):raise ValueError('Original denominator differs')
    rows=[];swapped=[2,1,0,3,4]
    for source in d['rows']:
        ref={k:source['source'][k] for k in ('path','sha256')};verify_asset(ref)
        evidence=[];geometry=source['geometry']
        # Original empty point declarations are independently observable bytes,
        # not an inference from a failed parser or an optimizer.
        raw=Path(ref['path']).read_bytes();count=parameters(raw,allow_empty=True)['POINT:USED'].number(unsigned=True)
        if count==0:evidence.append({'defect':'original_source_has_no_3D_points','point_used':0})
        elif source['independent_original_bytes']['status']!='passed':
            raise ValueError('Unresolved original decoder issue cannot become an admission decision')
        if geometry.get('opposite_sign_frames',0):
            hypotheses=source.get('label_correspondence',{}).get('hypotheses_observed',[])
            opposite=geometry['opposite_sign_frame_ranges']
            matches=[h for h in hypotheses if h['observed_slot_to_frozen_marker']==swapped]
            if len(matches)!=1 or matches[0]['frame_ranges']!=opposite:
                raise ValueError('Source chirality conflict has not been independently localized')
            evidence.append({'defect':'inconsistent_left_head_anterior_posterior_correspondence',
                'reversed_frames':geometry['opposite_sign_frames'],'source_frame_ranges':opposite,
                'suggested_interchange_diagnostic_only':swapped,'source_repaired':False})
        if evidence and source['role']=='calibration':raise ValueError('Frozen calibration is defective; cannot silently substitute another action')
        rows.append({'source_id':ref['path'],'sha256':ref['sha256'],'actor_id':source['actor_id'],
            'role':source['role'],'frames':source['frames'],'defects':evidence,'source_quality_passed':not evidence,
            'mapping_unqualified':geometry.get('status')=='missing_named_markers',
            'unresolved_mapping_reason':geometry.get('missing',[])})
    result=admit_quality_records(rows,r['config']['maximum_tail_fraction'])
    result.update(registration=asset(registration),original_registration=r['original_registration'],diagnostic=r['diagnostic'],
        source='han_optical',original_frames=sum(v['frames'] for v in rows),
        retained_frames=sum(v['frames'] for v in result['records'] if v['decision']=='admit'),
        original_recordings=len(rows),retained_recordings=sum(v['decision']=='admit' for v in result['records']),
        previously_exposed_development_only=True,measurement_uncertainty_unchanged=True,
        source_data_repaired=False,original_calibration_unchanged=True)
    checked(registration);write_new(output,result)
    write_new(pointer,{'schema':'active-file-optical-source-admission-v1','source':'han_optical',
        'registration':asset(registration),'admission':asset(output),'A_passed':False,'k2_0_allowed':False})
    admission=FileOpticalSourceAdmission(pointer);accepted=excluded=0
    for row in result['records']:
        try:admission.resolve_for_alignment(row['source_id'],row['sha256'],actor_id=row['actor_id'])
        except ExcludedSource:
            if row['decision']!='exclude':raise
            excluded+=1
        else:
            if row['decision']!='admit':raise AssertionError('Excluded motion entered alignment')
            accepted+=1
    write_new(output.with_name(output.stem+'_routing.json'),{'admission':asset(output),'pointer':asset(pointer),
        'original_recordings':len(rows),'retained_resolved':accepted,'excluded_rejected':excluded,
        'all_source_decisions_enforced':accepted+excluded==len(rows),'A_passed':False,'k2_0_allowed':False})
    print(json.dumps({'original':len(rows),'retained':accepted,'excluded':excluded,'actors':result['actors']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','analyze']);p.add_argument('--config',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--pointer',type=Path)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:analyze(a.registration.resolve(),a.output.resolve(),a.pointer.resolve())
