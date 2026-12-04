#!/usr/bin/env python
"""Freeze original knee-challenge mapping calibrations and test every source trial."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.grand_challenge import (
    marker_key, trajectory_csv, trajectory_trc, source_trial, calibration_sources)
from motiogen.evalkit.alignment.marker_clusters import calibrate, track


def register(config, output):
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    prepared_path = ROOT/cfg['prepared_index']
    prepared = json.loads(prepared_path.read_text())
    paths = {config, Path(__file__), prepared_path, ROOT/'python/scripts/osim_alignment.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in (
        '__init__.py','artifacts.py','grand_challenge.py','optical_sources.py','marker_clusters.py'))
    paths.update(Path(p) for p in cfg['source_definition_files'])
    sources = []
    for original in prepared['rows']:
        if original['category'] not in ('original_trc','synchronized_trajectory_csv'):
            continue
        comp = Path(original['archive']['path']).name.split('.')[0]
        binding = cfg['source_bindings'][comp]
        code = original['actor_code_hint_not_verified']
        if code.upper() != binding['source_actor_code']:
            raise ValueError('Source actor code differs from frozen registry')
        preprocessing = 'raw' if original['nested_chain'] and original['nested_chain'][0]['member'].startswith('Raw ') else 'synchronized'
        row = {'competition': comp, 'actor_id': binding['actor_id'],
               'mapping_id': f"grand_challenge/{code}/collection_{comp}",
               'actor_binding': binding, 'source': original['extracted'],
               'original_archive_binding': original,
               'trial': source_trial(original['member']),
               'format': 'trc' if original['category']=='original_trc' else 'csv',
               'preprocessing': preprocessing}
        paths.add(Path(row['source']['path']))
        sources.append(row)
    calibrations = {}
    for comp in cfg['source_bindings']:
        selected = calibration_sources([r for r in sources if r['competition']==comp], cfg['calibration_actions'])
        calibrations[comp] = [r['source'] for r in selected]
        chosen_trials = {r['trial'] for r in selected}
        for row in sources:
            if row['competition']==comp:
                row['role'] = 'calibration' if row['trial'] in chosen_trials else 'validation'
    counts = dict(Counter(r['competition'] for r in sources))
    if counts != cfg['expected_source_members']:
        raise ValueError('Original source representation denominator changed')
    refs = [asset(p) for p in sorted(paths)]
    snapshot = output.with_name(output.stem+'_implementation')
    snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snapshot/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output, {'config':cfg,'sources':sources,'calibrations':calibrations,
        'identity':refs,'environment':environment(),'A_passed':False,'k2_0_allowed':False,
        'data_use':'Complete corpus development; source representations of calibration trials cannot provide independent validation',
        'actor_geometry_refit_per_collection':False,
        'calibration_scope':'Collection-specific surface marker mappings only, not separate natural actor body geometries'})


def checked(registration):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:
        raise ValueError('Frozen OpenSim environment differs')
    for ref in r['identity']:
        verify_asset(ref)
    return r


def decode(registration, output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False)
    rows=[];by_hash={}
    for source in r['sources']:
        ref=source['source'];digest=ref['sha256'];row=dict(source)
        if digest in by_hash:
            row.update(by_hash[digest]);row['exact_content_alias']=True
        else:
            try:
                payload=Path(ref['path']).read_bytes()
                d=trajectory_trc(payload) if source['format']=='trc' else trajectory_csv(payload,units='mm')
                names=[marker_key(n,source['actor_binding']['source_actor_code']) for n in d['names']]
                if len(set(names))!=len(names):raise ValueError('Source spelling aliases collide')
                target=output/(digest+'.npz')
                np.savez_compressed(target,points=d['points'],source_values=d['source_values'],
                    times=d['times'],source_times=d['times'],names=np.asarray(names),
                    source_names=np.asarray(d['names']),valid=d['valid'],source_frame_ids=d['frames'],
                    unlabelled_source_values=d.get('unlabelled_source_values',np.empty((len(d['times']),0))))
                with np.load(target) as back:
                    if not np.array_equal(back['source_values'],d['source_values'],equal_nan=True):
                        raise ValueError('Original numeric fields changed during serialization')
                zero=np.all(d['source_values']==0,axis=-1)
                result={'status':'decoded','decoded':asset(target),'frames':len(d['times']),
                    'marker_names':names,'original_marker_names':d['names'],'time_start_s':float(d['times'][0]),
                    'time_end_s':float(d['times'][-1]),'missing_point_frames':int((~d['valid']).sum()),
                    'all_zero_point_frames_preserved':int(zero.sum()),
                    'entirely_zero_channels':[names[j] for j in range(len(names)) if zero[:,j].all()],
                    'auxiliary_observed_objects':[n for n in names if n.startswith('auxiliary/')],
                    'unlabelled_scalar_columns_preserved':d.get('unlabelled_source_values',np.empty((0,0))).shape[1],
                    'all_fields_exact_against_independent_parser':True,
                    'zero_values_are_not_automatically_missing_or_certified_measurements':True}
            except (ValueError,IndexError,KeyError,csv.Error) as exc:
                result={'status':'source_decode_failed','error':str(exc),'A_passed':False}
            by_hash[digest]=result;row.update(result);row['exact_content_alias']=False
        rows.append(row)
        if len(rows)%100==0:print(json.dumps({'source_members':len(rows),'distinct_contents':len(by_hash)}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'rows':rows,
        'source_members':len(rows),'distinct_contents':len(by_hash),
        'all_sources_decoded':all(row['status']=='decoded' for row in rows),
        'A_passed':False,'k2_0_allowed':False})


def load_cluster(row, names):
    if row['status']!='decoded':raise ValueError(row['error'])
    verify_asset(row['decoded'])
    with np.load(row['decoded']['path']) as z:
        labels=z['names'].tolist()
        missing=set(names)-set(labels)
        if missing:raise ValueError('Missing source fields: '+','.join(sorted(missing)))
        return {'points':z['points'][:,[labels.index(n) for n in names]],
                'recording_id':row['competition']+'/'+row['trial']}


def clusters(cfg, comp):
    return cfg['early_clusters'] if comp in ('1','2') else cfg['later_clusters']


def build(registration, decoded, output):
    r=checked(registration);data=json.loads((decoded/'index.json').read_text())
    if data['registration']!=asset(registration):raise ValueError('Wrong decoded input identity')
    output.mkdir(parents=True,exist_ok=False);models=[]
    for comp,selected in r['calibrations'].items():
        rows=[next(x for x in data['rows'] if x['source']==ref) for ref in selected]
        templates={};failures={}
        for key,spec in clusters(r['config'],comp).items():
            try:
                records=[load_cluster(row,spec['markers']) for row in rows]
                templates[key]=calibrate(records,spec['support'])
            except ValueError as exc:failures[key]=str(exc)
        model={'competition':comp,'actor_binding':r['config']['source_bindings'][comp],
            'templates':templates,'failures':failures,'calibration_sources':selected,
            'full_actor_OSIM_built':False,'scope':'Frozen source surface mapping; no per-action body/joint-centre fit',
            'A_passed':False}
        target=output/('collection_'+comp+'.json');write_new(target,model);models.append(asset(target))
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'decoded':asset(decoded/'index.json'),'models':models})


def validate(registration, decoded, calibration, output):
    r=checked(registration);data=json.loads((decoded/'index.json').read_text())
    frozen=json.loads((calibration/'index.json').read_text())
    if any(d['registration']!=asset(registration) for d in (data,frozen)) or frozen['decoded']!=asset(decoded/'index.json'):
        raise ValueError('Calibration/source identity differs')
    output.mkdir(parents=True,exist_ok=False);models=[]
    for ref in frozen['models']:
        verify_asset(ref);model=json.loads(Path(ref['path']).read_text());comp=model['competition'];results=[]
        # Exact duplicate files remain listed in decode ledger but never count
        # as a new independent validation observation.
        seen=set()
        for row in data['rows']:
            if row['competition']!=comp or row['role']!='validation' or row['source']['sha256'] in seen:continue
            seen.add(row['source']['sha256']);result={'source':row['source'],'trial':row['trial'],
                'format':row['format'],'preprocessing':row['preprocessing'],'frames':row.get('frames',0),'clusters':{}}
            for name,template in model['templates'].items():
                try:
                    record=load_cluster(row,clusters(r['config'],comp)[name]['markers'])
                    _,result['clusters'][name]=track(record['points'],template,record['recording_id'])
                except ValueError as exc:result['clusters'][name]={'status':'unqualified','error':str(exc)}
            results.append(result)
        summary={'competition':comp,'model':ref,'actor_binding':model['actor_binding'],
            'validation':results,'calibration_failures':model['failures'],
            'distinct_validation_trial_ids':len({row['trial'] for row in results}),
            'validation_representation_count':len(results),'A_passed':False,'k2_0_allowed':False,
            'independence':'Only support markers place frozen surface clusters. No K, no test-time body/centre/limit fit. Raw/synchronized variants of one trial are dependent observations.',
            'missing_qualifications':['independent measurement bounds','surface-to-anatomy mapping','shared complete actor OSIM','physical ROM binding']}
        target=output/('collection_'+comp+'.json');write_new(target,summary);models.append(asset(target))
        print(json.dumps({'competition':comp,'validation_representations':len(results),'distinct_trials':summary['distinct_validation_trial_ids'],'calibration_failures':model['failures']}),flush=True)
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'results':models,
        'A_passed':False,'k2_0_allowed':False,'source_head_fields_supplied':False,
        'source_neck_marker_semantics':'C7 trunk surface marker; not head/neck segment rotation'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','decode','build','validate'])
    for name in ('config','registration','decoded','calibration'):p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='decode':decode(a.registration.resolve(),a.output.resolve())
    elif a.phase=='build':build(a.registration.resolve(),a.decoded.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.decoded.resolve(),a.calibration.resolve(),a.output.resolve())
