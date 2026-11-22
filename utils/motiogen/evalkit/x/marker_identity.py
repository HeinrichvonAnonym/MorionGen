"""Static/source optical evidence for whole-record marker identity, never forces."""
import itertools
import json
from pathlib import Path

import numpy as np

from .common import ROOT,save_json,sha256,stamp
from .reference_ik import read_point_measurements,CONFIG as OPTICAL_CONFIG
from .temporal_optics import rigid_rotations

CONFIG=ROOT/'config/evalkit_x_20261122/marker_identity_v1.json'


def apply_mapping(names,positions,valid,mapping):
    allowed=set(json.loads(CONFIG.read_text())['permutable_markers'])
    if set(mapping)!=allowed or set(mapping.values())!=allowed:
        raise ValueError('Only a bijective whole-record permutation of the registered four head points is allowed')
    order=[names.index(mapping.get(name,name))for name in names]
    return np.asarray(positions)[:,order].copy(),np.asarray(valid)[:,order].copy()


def compare(static,dynamic,valid,config):
    complete=np.asarray(valid,bool).all(axis=1)&np.isfinite(dynamic).all(axis=(1,2))
    if complete.sum()<config['minimum_complete_head_frames'] or complete.mean()<config['minimum_complete_head_fraction']:
        raise ValueError('Insufficient common head-point observations; do not infer a label correction')
    rows=[]
    for permutation in itertools.permutations(range(1,5)):
        order=[0,*permutation]
        _,usable,error=rigid_rotations(static,dynamic[complete][:,order],.001)
        if not usable.all():raise ValueError('Unobservable head geometry; identity remains unresolved')
        rows.append(dict(order=order,rigid_rms_m=float(np.sqrt(np.mean(error**2)))))
    rows.sort(key=lambda r:r['rigid_rms_m']);best=rows[0];second=rows[1]
    if best['rigid_rms_m']>config['maximum_best_rigid_rms_m'] or second['rigid_rms_m']/max(best['rigid_rms_m'],1e-12)<config['minimum_second_to_best_ratio']:
        raise ValueError('Static head identity match is not accurate and unique enough')
    return rows,dict(complete_source_frames=int(complete.sum()),complete_source_fraction=float(complete.mean()),
                     second_to_best_ratio=second['rigid_rms_m']/max(best['rigid_rms_m'],1e-12))


def audit(source,calibration,output):
    source,calibration,output=map(Path,(source,calibration,output))
    if output.exists():raise FileExistsError('Preserve source identity evidence and original failures')
    cfg=json.loads(CONFIG.read_text());base=json.loads(OPTICAL_CONFIG.read_text());raw=read_point_measurements(source)
    heads=[cfg['fixed_head_marker'],*cfg['permutable_markers']];ids=[raw['names'].index(n)for n in heads]
    with np.load(calibration/'static_calibration.npz')as z:static=z['average'][[z['names'].tolist().index(n)for n in heads]]
    rows,coverage=compare(static,raw['positions'][:,ids],raw['valid'][:,ids],cfg)
    mapping={name:heads[rows[0]['order'][i]]for i,name in enumerate(heads)if i>0}
    corrected,valid=apply_mapping(raw['names'],raw['positions'],raw['valid'],mapping)
    virtual=[]
    for name,parents in base['derived_midpoint_markers'].items():
        i=raw['names'].index(name);j=[raw['names'].index(n)for n in parents];usable=valid[:,i]&valid[:,j].all(axis=1)
        if not usable.any():raise ValueError('No shared virtual-marker evidence after identity correction')
        error=np.linalg.norm(corrected[usable,i]-corrected[usable][:,j].mean(axis=1),axis=1)
        if error.max()>base['midpoint_identity_tolerance_m']:raise ValueError('Best static permutation does not restore virtual head identity')
        virtual.append(dict(name=name,parents=parents,valid_frames=int(usable.sum()),maximum_arithmetic_error_m=float(error.max())))
    identity=next(r for r in rows if r['order']==list(range(5)))
    result=dict(status='constant_head_permutation_verified'if rows[0]['order']!=list(range(5))else'identity_confirmed',
                time=stamp(),source=str(source),source_sha256=sha256(source),calibration=str(calibration),
                calibration_sha256=sha256(calibration/'calibration.json'),config_sha256=sha256(CONFIG),
                source_name_for_reference_name=mapping,head_names=heads,identity_rigid_rms_m=identity['rigid_rms_m'],
                best_rigid_rms_m=rows[0]['rigid_rms_m'],all_hypotheses=rows,virtual_marker_verification=virtual,
                coverage=coverage,no_force_or_prediction_read=True,no_framewise_mapping=True,primary_marker_count_unchanged=True,
                model_and_inertia_unchanged=True,formal_reference_qualification=False)
    output.mkdir(parents=True);save_json(output/'identity.json',result);return result
