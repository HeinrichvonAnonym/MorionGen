#!/usr/bin/env python
"""Inventory declared observation availability, without residual-based selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.marker_clusters import direct_frames
from osim_alignment import environment


def read(path):return json.loads(Path(path).read_text())


def register(source_registration,decoded,output):
    r=read(source_registration);data=read(decoded)
    if data['registration']!=asset(source_registration):raise ValueError('Original decoder identity differs')
    paths={Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/'utils/motiogen/evalkit/alignment/artifacts.py',
           ROOT/'utils/motiogen/evalkit/alignment/marker_clusters.py',source_registration,decoded}
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix=='.py':
            dest=snap/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'identity':refs,'environment':environment(),'source_registration':asset(source_registration),
        'decoded':asset(decoded),'clusters':r['config']['clusters'],
        'scope':'All retained original decoded records; count explicit finite observations on valid support frames. No body fit, no residual inspection, no qualification or automatic calibration selection.',
        'data_use':'Previously exposed A development. Any newly selected calibration records must be explicitly re-registered and lose their earlier validation role.'})


def run(registration,output):
    r=read(registration)
    if environment()!=r['environment']:raise ValueError('Wrong registered environment')
    for ref in r['identity']:verify_asset(ref)
    data=read(r['decoded']['path']);rows=[]
    for row in data['rows']:
        verify_asset(row['decoded'])
        with np.load(row['decoded']['path']) as z:points=z['points'];names=z['names'].tolist()
        clusters={}
        for key,spec in r['clusters'].items():
            missing=sorted(set(spec['markers'])-set(names))
            if missing:clusters[key]={'missing_labels':missing,'all_required_observed':False};continue
            p=points[:,[names.index(n) for n in spec['markers']]];_,valid=direct_frames(p,spec['support'])
            counts=(np.isfinite(p).all(-1)&valid[:,None]).sum(0)
            clusters[key]={'valid_support_frames':int(valid.sum()),'point_counts':dict(zip(spec['markers'],map(int,counts))),
                'complete_frames':int((np.isfinite(p).all((1,2))&valid).sum()),'all_required_observed':bool(np.all(counts>0))}
        rows.append({'actor_id':row['actor_id'],'original_role':row['role'],'action':row['action'],'source':row['source'],
                     'decoded':row['decoded'],'frames':row['frames'],'clusters':clusters,
                     'all_clusters_have_required_fields':all(c['all_required_observed'] for c in clusters.values())})
    for ref in r['identity']:verify_asset(ref)
    write_new(output,{'registration':asset(registration),'rows':rows,'original_recordings':len(rows),
        'original_frames':sum(v['frames'] for v in rows),'A_qualified':False,'calibration_changed':False,'k_fit_used':False})
    print(json.dumps({'records':len(rows),'field_incomplete_records':sum(not v['all_clusters_have_required_fields'] for v in rows)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','run']);p.add_argument('--source-registration',type=Path)
    p.add_argument('--decoded',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.source_registration.resolve(),a.decoded.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
