#!/usr/bin/env python
"""Apply the frozen 5 mm source-quality rule to original MVN virtual geometry."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.declared_geometry_admission import admit_fixed_geometry,native_local_lengths


def fixed_lengths(result,clusters):
    """Declared same-segment virtual points only; retain complete frame ranges."""
    geometry={};bounds={}
    if not result['decoder_numeric_passed']:raise ValueError('Original source decoder is unverified')
    for name,spec in clusters.items():
        profile=result['clusters'][name]['source_shape']
        if profile['quantile_probabilities']!=[0.,.01,.05,.5,.95,.99,1.]:raise ValueError('Unregistered profile statistics')
        pairs={tuple(p['markers']):p for p in profile['pairs']}
        expected=set(itertools.combinations(spec['markers'],2))
        if set(pairs)!=expected or len(pairs)!=len(profile['pairs']):raise ValueError('Incomplete virtual cluster geometry')
        for markers,pair in pairs.items():
            if pair['valid_frames']!=result['frames'] or pair['total_frames']!=result['frames']:
                raise ValueError('Missing fixed geometry is unqualified; do not hide it in a median')
            q=pair['distance_quantiles_m'];key=name+'/'+':'.join(markers)
            geometry[key]=q[3];bounds[key]=[q[0],q[-1]]
    return geometry,bounds


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());index_path=ROOT/cfg['source_validation'];index=json.loads(index_path.read_text())
    if cfg.get('source_kind')=='mvnx_native_declarations':
        if not index['complete_original_decode']:raise ValueError('Complete original MVNX decoding required')
        refs=[asset(config),asset(index_path),index['publisher_archive_verification'],asset(__file__),asset(ROOT/'python/scripts/osim_alignment.py')]
        refs.extend(asset(ROOT/'utils/motiogen/evalkit/alignment'/name) for name in ('artifacts.py','declared_geometry_admission.py','source_catalog.py'))
        for row in index['records']:verify_asset(row['result']);refs.append(row['result'])
        snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
        for ref in refs:
            p=Path(ref['path'])
            if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('config','utils','python'):
                target=snapshot/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        write_new(output,{'schema':'mvnx-declared-geometry-admission-registration-v1','config':cfg,
            'source_validation':asset(index_path),'records':index['records'],'identity':refs,'environment':environment(),'K_used':False})
        return
    verify_asset(index['registration']);source_registration=json.loads(Path(index['registration']['path']).read_text())
    if source_registration['config'].get('source_scope')!='independent_xsens':raise ValueError('Source scope inherited another representation\'s exclusions')
    if not index['complete_admitted_decode_passed']:raise ValueError('Source decoding failed')
    expected={s['member']:s for s in source_registration['sources']};records=[]
    if set(expected)!={s['member'] for s in index['sources']} or len(expected)!=len(index['sources']):
        raise ValueError('Original source roster changed')
    refs=[asset(config),asset(index_path),index['registration'],asset(__file__),asset(ROOT/'python/scripts/osim_alignment.py')]
    refs.extend(asset(ROOT/'utils/motiogen/evalkit/alignment'/name) for name in
                ('__init__.py','artifacts.py','declared_geometry_admission.py','source_catalog.py'))
    for row in index['sources']:
        verify_asset(row['result']);evidence=json.loads(Path(row['result']['path']).read_text())
        source=asset(Path(cfg['extracted_originals'])/row['member'])
        if (source['sha256']!=evidence['sha256'] or source['sha256']!=expected[row['member']]['sha256']
                or row['actor_id']!=evidence['actor_id'] or row['frames']!=evidence['frames']):
            raise ValueError('Extracted file differs from the verified original archive member')
        fixed_lengths(evidence,source_registration['config']['clusters'])
        records.append({'source':source,'evidence':row['result'],'actor_id':row['actor_id'],
                        'frames':row['frames'],'motion_family':Path(row['member']).name})
        refs.extend([row['result'],source])
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'xsens-fixed-geometry-admission-registration-v1','config':cfg,
        'source_validation':asset(index_path),'records':records,'clusters':source_registration['config']['clusters'],
        'identity':refs,'environment':environment(),'K_used':False})


def run(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:raise ValueError('Wrong frozen OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    rows=[]
    for row in r['records']:
        if r['config'].get('source_kind')=='mvnx_native_declarations':
            source=json.loads(Path(row['result']['path']).read_text())
            rows.append({'source_id':source['participant_archive']['path']+'#'+source['member'],
                'source':row['result'],'actor_id':row['actor_id'],'motion_families':[row['member']],
                'geometry':native_local_lengths(source['definition'])})
            continue
        evidence=json.loads(Path(row['evidence']['path']).read_text());geometry,bounds=fixed_lengths(evidence,r['clusters'])
        rows.append({'source_id':row['source']['path'],'source':row['source'],'actor_id':row['actor_id'],
                     'motion_families':[row['motion_family']],'geometry':geometry,'geometry_bounds':bounds})
    cfg=r['config'];result=admit_fixed_geometry(rows,cfg['fixed_geometry_difference_limit_m'],cfg['maximum_tail_fraction'])
    for ref in r['identity']:verify_asset(ref)
    source_decisions={s['source_id']:s['decision'] for s in result['sources']}
    result.update(schema='xsens-fixed-geometry-admission-v1',registration=asset(registration),
        source_validation=r['source_validation'],scope=cfg['scope'],
        original_records=len(rows),original_frames=sum(s['frames'] for s in r['records']),
        admitted_frames=sum(s['frames'] for s,source in zip(r['records'],rows) if source_decisions[source['source_id']]=='admit'),
        source_geometry_changed=False,other_source_exclusions_inherited=False,optical_source_excluded=False)
    if cfg.get('source_kind')=='mvnx_native_declarations':
        result.update(schema='mvnx-declared-geometry-admission-v1',definition_origin='publisher_original_MVNX_pos_b',
            body_frame_gauge_invariant=True,source_poses_repaired=False,C3D_source_admission_changed=False)
    write_new(output,result)
    for actor in result['actors']:
        print(json.dumps({k:actor[k] for k in ('actor_id','decision','known_original_motion_families','largest_compatible_motion_core','inconsistent_motion_fraction')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())
