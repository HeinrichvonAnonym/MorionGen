#!/usr/bin/env python
"""Separate source shape variation from pose fitting and marker-name permutation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.marker_clusters import distance_profile,track
from osim_alignment import environment


def register(config,output):
    cfg=json.loads(config.read_text());sources=[];paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    for source in cfg['sources']:
        reg,decoded,cal=(ROOT/source[k] for k in ('registration','decoded','calibration'))
        r=json.loads(reg.read_text());d=json.loads(decoded.read_text());c=json.loads(cal.read_text())
        if d['registration']!=asset(reg) or c['registration']!=asset(reg):raise ValueError('Source and calibration identities differ')
        paths.update((reg,decoded,cal))
        for row in d['rows']:verify_asset(row['decoded']);paths.add(Path(row['decoded']['path']))
        for row in c['actors']:verify_asset(row['calibration']);paths.add(Path(row['calibration']['path']))
        sources.append({'name':source['name'],'clusters':r['config']['clusters'],'records':d['rows'],'actors':c['actors']})
    refs=[asset(p) for p in sorted(paths)];snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'raw-optical-rigidity-diagnostic-v1','sources':sources,'identity':refs,'environment':environment(),
        'hypothesis':'Fixed rigid marker geometry implies constant pair distances, including their sorted multiset under any relabeling.',
        'interpretation':'Quantiles diagnose bulk versus tail variation. No residual-derived uncertainty, actor removal, label correction or acceptance threshold.',
        'data_use':'Already exposed raw recordings; diagnosis only','k_fit_used':False,'k2_0_allowed':False})
    print('registered',sum(len(s['records']) for s in sources),'records',flush=True)


def checked(path):
    r=json.loads(path.read_text())
    if environment()!=r['environment']:raise ValueError('Environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def analyze(registration,output):
    r=checked(registration);output.mkdir(parents=True,exist_ok=False);results=[]
    for source in r['sources']:
        for actor in source['actors']:
            model=json.loads(Path(actor['calibration']['path']).read_text());records=[]
            for row in [r for r in source['records'] if r['actor_id']==actor['actor_id']]:
                with np.load(row['decoded']['path']) as z:points,names,times=z['points'],z['names'].tolist(),z['times']
                clusters={}
                for name,spec in source['clusters'].items():
                    missing=sorted(set(spec['markers'])-set(names))
                    if missing:clusters[name]={'missing_markers':missing};continue
                    p=points[:,[names.index(n) for n in spec['markers']]];profile=distance_profile(p,spec['markers'])
                    template=model['templates'].get(name)
                    if template is not None:
                        frames,_=track(p,template,row['source'].get('recording_id',row['source'].get('path')))
                        pred=np.einsum('tij,mj->tmi',frames[:,:3,:3],np.asarray(template['template_m']))+frames[:,None,:3,3]
                        err=np.linalg.norm(pred-p,axis=-1);held=[]
                        for i,marker in enumerate(spec['markers']):
                            if i in spec['support']:continue
                            valid=np.isfinite(err[:,i]);ids=np.flatnonzero(valid);values=err[valid,i]
                            held.append({'marker':marker,'valid':len(values),'error_quantiles_m':np.quantile(values,[0,.5,.95,.99,1]).tolist() if len(values) else None,
                                'max_error_frame':int(ids[np.argmax(values)]) if len(values) else None,
                                'max_error_time_s':float(times[ids[np.argmax(values)]]) if len(values) else None})
                        profile['frozen_template_withheld_errors']=held
                    else:profile['calibration_unavailable']=model['failures'].get(name)
                    clusters[name]=profile
                records.append({'source':row['source'],'role':row['role'],'frames':len(points),'clusters':clusters})
            result={'actor_id':actor['actor_id'],'records':records,'calibration':actor['calibration'],
                    'interpretation':r['interpretation'],'A_passed':False,'k2_0_allowed':False}
            path=output/(actor['actor_id'].replace('/','__')+'.json');write_new(path,result)
            heads=[row['clusters'].get('head',{}) for row in records]
            pairmax=[max((x.get('any_fixed_shape_endpoint_error_lower_bound_m',0) for x in h.get('pairs',[])),default=0) for h in heads]
            bulk=[max((x.get('central_98_percent_endpoint_lower_bound_m',0) for x in h.get('pairs',[])),default=0) for h in heads]
            rankmax=[h['permutation_invariant']['endpoint_error_lower_bound_m'] for h in heads if h.get('permutation_invariant')]
            summary={'actor_id':actor['actor_id'],'records':len(records),'head_pair_endpoint_floor_max_m':max(pairmax),
                     'head_pair_central98_floor_max_m':max(bulk),'head_unlabeled_shape_floor_max_m':max(rankmax,default=None),'result':asset(path)}
            results.append(summary);print(json.dumps(summary),flush=True)
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'actors':results,'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','analyze'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:analyze(a.registration.resolve(),a.output.resolve())
