#!/usr/bin/env python
"""Repair local rig axes without changing common geometry or using K poses."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import shared_geometry, compile_osim, FixedSkeleton, NativeOSIM, assess_transfer
from motiogen.evalkit.alignment.bvh_source import read
from motiogen.evalkit.alignment.rig_frames import frame_rotations,map_local_rotations
from motiogen.evalkit.alignment.transforms import numerical_precision,errors


def register(config,output):
    cfg=json.loads(config.read_text());prior=json.loads(Path(cfg['selection_registration']).read_text())
    actor=next(a for a in prior['actors'] if a['actor_id']==cfg['actor_id'])
    archive=Path(prior['config']['archive_root'])/cfg['archive_name']
    precision=numerical_precision(**cfg['arithmetic_budget']);calibration=[];sources=[]
    with zipfile.ZipFile(archive) as z:
        for row in actor['calibration']+actor['validation']:
            payload=z.read(row['member']);source=read(payload,row['member'])
            if source['payload_sha256']!=row['sha256']:raise ValueError('Source identity changed')
            source['source_row']=row;sources.append(source)
            if row in actor['calibration']:
                calibration.append(dict(source,local_positions_m=source['header_offsets_m'][None]))
    skeleton,evidence=shared_geometry(calibration,precision.translation_m)
    # Keep a failed header-consistency result as failed. A diagnostic candidate
    # allows us to test whether fixed source frames repair the conflict; it is
    # never an accepted common actor and cannot be used by K.
    evidence['reference_origin']='shared_serialized_header_declarations'
    evidence['identifiability']='Matching declared header offsets across calibration actions; not independently measured anatomy'
    evidence['weighting']='Equal calibration action headers; motion frames did not estimate geometry'
    mappings=[]
    for s in sources:
        if (tuple(s['names'])!=skeleton.names or tuple(s['parents'])!=skeleton.parents
                or tuple(s['orders'])!=skeleton.orders):raise ValueError('Topology or coordinate order needs a separately qualified semantic map')
        offsets=s['local_positions_m'].mean(0);offsets[0]=0
        deviation=np.linalg.norm(s['local_positions_m'][:,1:]-offsets[None,1:],axis=-1).max()
        if deviation>precision.translation_m:raise ValueError('Source local geometry is time varying; no per-pose recalibration')
        bases,proof=frame_rotations(skeleton.offsets_m,offsets,skeleton.parents)
        mappings.append({'source':s['source_row'],'bases':bases.tolist(),'offsets_m':offsets.tolist(),
                         'frame_calibration':proof,'within_source_offset_drift_m':float(deviation)})
    paths={config,Path(__file__),Path(cfg['selection_registration']),archive}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update(ROOT/p for p in ('utils/motion_retarget/bvh.py','utils/motiogen/degradation/reference.py','utils/motiogen/evalkit/k/motion.py','utils/motiogen/evalkit/k/geometry.py'))
    refs=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix=='.py':
            target=snapshot/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    from osim_alignment import environment
    write_new(output,{'schema':'fixed-rig-frame-experiment-v1','config':cfg,'identity':refs,'environment':environment(),
                     'actor_id':actor['actor_id'],'geometry':skeleton.as_dict(),'geometry_evidence':evidence,
                     'mappings':mappings,'archive':asset(archive),'k_fit_used':False,
                     'calibration_policy':'Freeze geometry from two action headers; freeze source frame gauges from fixed local offsets only. Pose angles never fit these parameters.',
                     'data_use':'Previously exposed development segments; source metadata for each mapping read before pose validation. Not independent capture acceptance.'})
    print('registered',output,flush=True)


def decimal_step_m(values,digits):
    # Conditional codec bound only. The original exporter precision still needs
    # verification; matching this bound cannot by itself grant an A certificate.
    a=np.abs(values);step=np.zeros_like(a);nonzero=a>0
    step[nonzero]=10.**(np.floor(np.log10(a[nonzero]))-digits+1)
    return step


def run(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:raise ValueError('Environment changed')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);sk=FixedSkeleton.from_dict(r['geometry'])
    receipt=compile_osim(sk,output/'actor.osim',actor_id=r['actor_id'],geometry_evidence=r['geometry_evidence'],diagnostic_candidate=True)
    evaluator=NativeOSIM(receipt);precision=numerical_precision(**r['config']['arithmetic_budget']);rows=[]
    with zipfile.ZipFile(r['archive']['path']) as z:
        for mapping in r['mappings']:
            raw=read(z.read(mapping['source']['member']),mapping['source']['member']);bases=np.asarray(mapping['bases'])
            local=np.stack([Rotation.from_euler(order,raw['angles_rad'][:,i]).as_matrix() for i,order in enumerate(raw['orders'])],axis=1)
            mapped=map_local_rotations(local,bases,sk.parents)
            angles=np.stack([Rotation.from_matrix(mapped[:,i]).as_euler(order) for i,order in enumerate(sk.orders)],axis=1)
            pred=evaluator.evaluate(angles,raw['root_translation_m'])
            ref=raw['reference'].copy();ref[:,:,:3,:3]=ref[:,:,:3,:3]@bases
            p,rot=errors(pred,ref,precision)
            digits=r['config']['conditional_significant_digits']
            source_quant=np.linalg.norm(decimal_step_m(np.asarray(mapping['offsets_m']),digits),axis=-1)/2
            target_quant=np.linalg.norm(decimal_step_m(sk.offsets_m,digits),axis=-1)/2
            bounds=np.full(len(sk.names),precision.translation_m)
            for i,parent in enumerate(sk.parents):
                if parent>=0:bounds[i]=bounds[parent]+source_quant[i]+target_quant[i]
            strict=assess_transfer(pred,ref,sk.names,precision)
            rows.append({'recording':mapping['source']['member'],'frames':len(p),'strict_arithmetic':strict,
                         'conditional_decimal_codec':{'passed':bool(np.all(p<=bounds) and np.all(rot<=precision.rotation_rad)),
                            'bound_per_part_m':dict(zip(sk.names,bounds.tolist())),
                            'assumption':'round to nearest, six significant decimal digits. Original writer provenance NOT verified.'},
                         'maximum_position_error_m':float(p.max()),'maximum_rotation_error_rad':float(rot.max()),
                         'axial_gauges_unidentified':[sk.names[x['body_index']] for x in mapping['frame_calibration'] if x['unidentified_axial_frame']]})
            print(json.dumps({'recording':rows[-1]['recording'],'position_max_m':float(p.max()),'conditional_pass':rows[-1]['conditional_decimal_codec']['passed']}),flush=True)
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'result.json',{'actor_id':r['actor_id'],'model':receipt['model'],'registration':asset(registration),
             'rows':rows,'actor_A_qualified':False,'k2_0_allowed':False,
             'scope':'Fixed native frame rotation repair; unknown source decimal codec, anatomical axes and ROM remain unqualified. No change to bone lengths, no per-frame parameter fitting.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','run']);p.add_argument('--config',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    else:run(a.registration.resolve(),a.output.resolve())


if __name__=='__main__':main()
