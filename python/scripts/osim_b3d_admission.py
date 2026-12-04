#!/usr/bin/env python
"""Apply the user 5 mm source-only actor exclusion to complete Han B3D evidence."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.actor_shape import joint_attachment_distances
from motiogen.evalkit.alignment.declared_geometry_admission import admit_fixed_geometry


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());inventory=ROOT/cfg['inventory'];inv=json.loads(inventory.read_text())
    paths={config,inventory,Path(inv['registration']['path']),Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
        ('__init__.py','artifacts.py','actor_shape.py','native.py','transforms.py','declared_geometry_admission.py','source_catalog.py'))
    for row in inv['sources']:
        paths.add(Path(row['source']['path']))
        if row['model'] is not None:paths.add(Path(row['model']['path']))
    refs=[asset(p) for p in sorted(paths)];snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'han-b3d-source-admission-registration-v1','config':cfg,
        'inventory':asset(inventory),'identity':refs,'environment':environment(),'k_fit_used':False})


def run(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if r['environment']!=environment():raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    inv=json.loads(Path(r['inventory']['path']).read_text());rows=[]
    for row in inv['sources']:
        shape=None
        if row['model'] is not None:
            verify_asset(row['model']);shape=joint_attachment_distances(row['model']['path'])
            if shape!=row['attachment_distances']:raise ValueError('Source geometry changed since full replay')
        rows.append({'source_id':row['source']['path'],'source':row['source'],'actor_id':row['actor_id'],
                     'geometry':shape,'motion_families':sorted({t['original_name'].removesuffix('_full') for t in row['trials']})})
    cfg=r['config'];result=admit_fixed_geometry(rows,cfg['fixed_geometry_difference_limit_m'],cfg['maximum_tail_fraction'])
    for ref in r['identity']:verify_asset(ref)
    result.update(schema='han-b3d-source-admission-v1',registration=asset(registration),inventory=r['inventory'],
                  scope=cfg['scope'],source_models_rebuilt=False,optical_source_excluded=False,
                  original_files=len(rows),known_original_motion_families=len(result['motions']),
                  empty_source_unknown_motion_denominator=sum(s['geometry'] is None for s in rows))
    write_new(output,result)
    for row in result['actors']:
        print(json.dumps({k:row[k] for k in ('actor_id','decision','known_original_motion_families','largest_compatible_motion_core','inconsistent_motion_fraction')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
