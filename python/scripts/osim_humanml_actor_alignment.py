#!/usr/bin/env python
"""Bind HumanML's virtual body to publisher features, not a substituted SMPL rig."""
from __future__ import annotations
import argparse
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim,NativeOSIM
from motiogen.evalkit.alignment.humanml_actor import calibrate_publisher_geometry,source_lengths,coordinates,bone_fk,geometry_roundoff_bound
from motiogen.evalkit.alignment.humanml_observations import position_parents
from motiogen.evalkit.alignment.humanml_rotations import native_roundoff_bound,orientation_parents
from motiogen.evalkit.alignment.point_sources import decode_humanml_ric,ric_roundoff_bound


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/cfg['publisher_archive'],ROOT/cfg['download_receipt']}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in ('__init__.py','artifacts.py','articulated.py','transforms.py',
        'humanml_actor.py','humanml_observations.py','humanml_rotations.py','point_sources.py'))
    methods=json.loads((ROOT/cfg['native_config']).read_text())['methods'];paths.add(ROOT/cfg['native_config'])
    environments={};inputs={}
    for method,spec in methods.items():
        paths.update((Path(spec['repository'])/spec['source_directory']).rglob('*.py'))
        paths.update(Path(spec[k]) for k in ('mean','std','python'))
        reference=spec['rotation_reference'];paths.update((Path(reference['repository'])/reference['source_directory']).rglob('*.py'))
        index_path=ROOT/cfg['actual_native_indexes'][method];paths.add(index_path)
        index=json.loads(index_path.read_text());rows=index['rows'][1:]
        paths.update(Path(row['fixture']['path']) for row in rows);inputs[method]=rows
        environments[method]=json.loads(subprocess.run([spec['python'],'-B','-c',
            'import json,sys;sys.path.insert(0,sys.argv[1]);from osim_alignment import environment;print(json.dumps(environment()))',str(ROOT/'python/scripts')],
            check=True,text=True,capture_output=True).stdout)
    paths.add(Path(methods['motionlcm']['repository'])/'prepare/prepare_tiny_humanml3d.sh')
    with zipfile.ZipFile(ROOT/cfg['publisher_archive']) as z:
        members=sorted(n for n in z.namelist() if '/new_joint_vecs/' in n and n.endswith('.npy'))
        if members!=cfg['all_publisher_members'] or not set(cfg['calibration_members'])<set(members):raise ValueError('Publisher source roster differs')
        # Bind the actual normalization assets used by both native adapters to
        # the author release, not merely their filenames.
        normalization={}
        for method,spec in methods.items():
            normalization[method]={}
            for key,title in (('mean','Mean'),('std','Std')):
                left=np.load(io.BytesIO(z.read('humanml3d/'+title+'.npy')),allow_pickle=False)
                right=np.load(spec[key],allow_pickle=False)
                normalization[method][key]={'exact_values':bool(np.array_equal(left,right)),'native':asset(spec[key])}
                if not np.array_equal(left,right):raise ValueError('Author dataset and actual baseline normalization differ')
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation');snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'config':cfg,'methods':methods,'actual_inputs':inputs,'normalization':normalization,
        'identity':refs,'environment':environment(),'native_environments':environments,
        'data_use':'All five publisher records previously exposed to shape diagnosis. Two fixed calibration records; no pose/geometry tuning on the other three. No untouched acceptance claim.',
        'actor_id':'virtual/humanml_author_uniform_body','natural_actor_identity':False,'k2_0_allowed':False})


def checked(path,method=None):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=(r['environment'] if method is None else r['native_environments'][method]):raise ValueError('Frozen numerical environment changed')
    for ref in r['identity']:verify_asset(ref)
    return r


def source_records(r):
    rows=[]
    with zipfile.ZipFile(ROOT/r['config']['publisher_archive']) as z:
        for member in r['config']['all_publisher_members']:
            rows.append({'id':Path(member).stem,'member':member,'features':np.load(io.BytesIO(z.read(member)),allow_pickle=False),
                'role':'calibration' if member in r['config']['calibration_members'] else 'validation'})
    return rows


def build(registration,output):
    r=checked(registration);cfg=r['config'];output.mkdir(parents=True,exist_ok=False)
    parents=position_parents(cfg['chains']);rows=source_records(r);cal=[row for row in rows if row['role']=='calibration']
    offsets=calibrate_publisher_geometry(cal,parents,cfg['raw_offsets']);lengths=np.linalg.norm(offsets[1:],axis=-1)
    checks=[];cal_bound=np.max(np.concatenate([geometry_roundoff_bound(row['features'],parents) for row in cal]),axis=0)
    for row in cal:
        err=abs(source_lengths(row['features'],parents)-lengths);bound=geometry_roundoff_bound(row['features'],parents)+cal_bound
        checks.append({'id':row['id'],'frames':len(err),'maximum_length_error_m':float(err.max()),'passed':bool(np.all(err<=bound))})
    if not all(row['passed'] for row in checks):raise ValueError('Publisher motions do not establish a common calibrated geometry')
    evidence={'status':'passed','reference_origin':'calibrated_original_publisher_features','calibration':checks,
        'assets':[asset(ROOT/cfg['publisher_archive'])],'shape_axes':'Actual HumanML native incoming-bone axes; calibrated lengths shared across every motion',
        'calibration_length_bound_m':cal_bound.tolist(),'anatomical_body_or_ROM_claim':False}
    skeleton=FixedSkeleton(tuple(cfg['names']),tuple(parents),offsets,('XYZ',)*22)
    actor=compile_osim(skeleton,output/'actor.osim',actor_id=r['actor_id'],geometry_evidence=evidence,world_up='Y',offset_frame='child')
    mapping={'actor':asset(output/'actor.actor.json'),'source':'MotionLCM author HumanML release; actual methods have value-identical Mean/Std',
        'source_position_parents':parents,'source_orientation_parents':orientation_parents(cfg['chains']),
        'frame_semantics':'Incoming-bone gauge, not anatomical segment orientation',
        'offset_convention':'p_child=p_parent+R_child*offset_child; OSIM parent location zero, child location negative frozen offset',
        'coordinate_mapping':'R_local=transpose(R_world_parent)*R_world_child on the source position tree; root heading unchanged',
        'observations':['RIC points','encoded incoming bone directions'],
        'unqualified':['anatomical axial rotations','natural actor identity','physical ROM','full A'],
        'source_000021_original_recovered':False,'substituted_custom_SMPL_asset':False,'per_motion_shape_fit':False,'K_used':False}
    write_new(output/'mapping.json',mapping);checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'actor':asset(output/'actor.actor.json'),
        'model':actor['model'],'mapping':asset(output/'mapping.json'),'A_passed':False,'k2_0_allowed':False})


def native(registration,model_dir,method,output):
    import torch
    r=checked(registration,method);cfg=r['config'];spec=r['methods'][method]
    index=json.loads((model_dir/'index.json').read_text());verify_asset(index['actor'])
    if index['registration']!=asset(registration):raise ValueError('Wrong frozen actor')
    actor=json.loads(Path(index['actor']['path']).read_text());offsets=np.asarray(actor['geometry']['offsets_m'])
    sys.path.insert(0,spec['repository']);process=importlib.import_module(spec['decoder']);torch.set_num_threads(1)
    prefix=spec['decoder'].rsplit('.scripts.',1)[0];param=importlib.import_module(prefix+'.utils.paramUtil')
    if param.t2m_kinematic_chain!=cfg['chains'] or not np.array_equal(param.t2m_raw_offsets,cfg['raw_offsets']):raise ValueError('Native topology/axes differ')
    ref=spec['rotation_reference'];sys.path.insert(0,ref['repository'])
    reference_process=importlib.import_module(ref['module_prefix']+'.scripts.motion_process')
    Skeleton=importlib.import_module(ref['module_prefix']+'.common.skeleton').Skeleton
    skel=Skeleton(torch.tensor(param.t2m_raw_offsets,dtype=torch.float32),cfg['chains'],'cpu')
    skel.set_offset(torch.tensor(offsets,dtype=torch.float32))
    output.mkdir(parents=True,exist_ok=False);records=source_records(r)
    for row in r['actual_inputs'][method]:
        verify_asset(row['fixture'])
        with np.load(row['fixture']['path']) as z:f=z['features'].copy()
        records.append({'id':'actual_'+row['id'],'features':f,'role':'actual_generated','source':row['fixture']})
    rows=[]
    for row in records:
        f=torch.tensor(row['features'],dtype=torch.float32)
        points=process.recover_from_ric(f,22).numpy()
        rotations_to_points=reference_process.recover_from_rot(f,22,skel).numpy()
        path=output/(row['id']+'.npz');np.savez_compressed(path,features=f.numpy(),native_ric=points,native_rotation_fk=rotations_to_points)
        rows.append({k:v for k,v in row.items() if k!='features'}|{'fixture':asset(path),'frames':len(f)})
    checked(registration,method)
    write_new(output/'index.json',{'registration':asset(registration),'model':asset(model_dir/'index.json'),
        'method':method,'rotation_reference':ref,'rows':rows,'K_used':False})


def validate(registration,model_dir,native_dirs,output):
    import opensim as osim
    r=checked(registration);cfg=r['config'];output.mkdir(parents=True,exist_ok=False);osim.Logger.setLevelString('error')
    model=json.loads((model_dir/'index.json').read_text());verify_asset(model['actor'])
    if model['registration']!=asset(registration):raise ValueError('Model binding changed')
    actor=json.loads(Path(model['actor']['path']).read_text());engine=NativeOSIM(actor)
    offsets=np.asarray(actor['geometry']['offsets_m']);parents=actor['geometry']['parents'];results=[]
    cal_bound=np.asarray(actor['geometry_evidence']['calibration_length_bound_m'])
    for directory in native_dirs:
        native_index=json.loads((directory/'index.json').read_text());method=native_index['method']
        if native_index['registration']!=asset(registration) or native_index['model']!=asset(model_dir/'index.json'):raise ValueError('Native fixture identity changed')
        rows=[]
        for row in native_index['rows']:
            verify_asset(row['fixture'])
            with np.load(row['fixture']['path']) as z:
                f=z['features'];native_ric=z['native_ric'];native_fk=z['native_rotation_fk']
            angles,root,world=coordinates(f,cfg['chains']);expected=bone_fk(world,root,offsets,parents)
            predicted=engine.evaluate(angles,root)[...,:3,3];ric=decode_humanml_ric(f)
            # Double path: only fixed tree operations, coordinate chart transfer
            # and OSIM FK. Derivation from chain depth and actual source extent;
            # no measured biological or generated sample error allowance.
            u=np.finfo(float).eps/2;n=22*128;gamma=n*u/(1-n*u)
            bound64=4*gamma*(1+np.linalg.norm(root,axis=-1)+np.linalg.norm(offsets,axis=-1).sum())
            _,rb=native_roundoff_bound(f,orientation_parents(cfg['chains']))
            bound32=ric_roundoff_bound(f)+np.sum(rb*np.linalg.norm(offsets,axis=-1),axis=-1)+32*np.finfo('float32').eps*np.linalg.norm(offsets,axis=-1).sum()
            numeric=np.linalg.norm(predicted-expected,axis=-1);sdk=np.linalg.norm(predicted-native_fk,axis=-1);ric_error=np.linalg.norm(ric-native_ric,axis=-1)
            lengths=source_lengths(f,parents);shape_error=abs(lengths-np.linalg.norm(offsets[1:],axis=-1))
            shape_bound=geometry_roundoff_bound(f,parents)+cal_bound
            discrepancy=np.linalg.norm(ric-predicted,axis=-1)
            rows.append({'id':row['id'],'role':row['role'],'frames':len(f),'source':row['fixture'],
                'OSIM_vs_analytic_passed':bool(np.all(numeric<=bound64[:,None])),
                'OSIM_vs_native_HumanML_FK_passed':bool(np.all(sdk<=bound32[:,None])),
                'RIC_vs_actual_method_decoder_passed':bool(np.all(ric_error<=ric_roundoff_bound(f)[:,None])),
                'OSIM_vs_analytic_max_m':float(numeric.max()),'OSIM_vs_native_HumanML_FK_max_m':float(sdk.max()),
                'RIC_decoder_max_m':float(ric_error.max()),
                'source_fixed_shape_numerically_consistent':bool(np.all(shape_error<=shape_bound)),
                'source_shape_error_max_m':float(shape_error.max()),
                'RIC_vs_encoded_rotation_FK_max_m':float(discrepancy.max()),
                'RIC_vs_encoded_rotation_FK_median_m':float(np.median(discrepancy)),
                'body_refit':False,'anatomical_or_ROM_qualified':False})
        result={'method':method,'rows':rows,'operator_mapping_passed':all(a['OSIM_vs_analytic_passed'] and a['OSIM_vs_native_HumanML_FK_passed'] and a['RIC_vs_actual_method_decoder_passed'] for a in rows),
            'publisher_shared_shape_passed':all(a['source_fixed_shape_numerically_consistent'] for a in rows if a['role']!='actual_generated'),
            'actual_generated_discrepancies_are_not_hidden_by_body_refitting':True,
            'A_passed':False,'k2_0_allowed':False}
        path=output/(method+'.json');write_new(path,result);results.append({'method':method,'result':asset(path),
            'operator_mapping_passed':result['operator_mapping_passed'],'publisher_shared_shape_passed':result['publisher_shared_shape_passed']})
        print(json.dumps(results[-1]),flush=True)
    if {r['method'] for r in results}!=set(cfg['actual_native_indexes']):raise ValueError('Mandatory method missing')
    checked(registration)
    write_new(output/'index.json',{'registration':asset(registration),'model':asset(model_dir/'index.json'),'methods':results,
        'A_passed':False,'k2_0_allowed':False,'scope':'Author-source shared virtual geometry and deterministic native mapping; no anatomical head twist or ROM grant'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','build','native','validate'])
    for name in ('config','registration','model'):p.add_argument('--'+name,type=Path)
    p.add_argument('--method');p.add_argument('--native',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='build':build(a.registration.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.model.resolve(),a.method,a.output.resolve())
    else:validate(a.registration.resolve(),a.model.resolve(),[p.resolve() for p in a.native],a.output.resolve())
