#!/usr/bin/env python
"""Han/OpenCap source-only review. No skeleton fitting, IK or certification.

Only this file, the dedicated run directory and the review note are new.
Source adapters below supply native field identity, grouping and chirality
evidence; all quality masks and pair-distance scans use the frozen core.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'develop_logs/test_runs/20261127_han_opencap_prescreen'
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.c3d_points import IntelFloatPoints, parameters
from motiogen.evalkit.alignment.optical_sources import trc_points

CFG = ROOT / 'config/evalkit_osim_alignment_v1'
RUNS = ROOT / 'develop_logs/test_runs'
DENIALS = dict(A_qualified=False, k2_0_allowed=False, optimizer_called=False,
              automatic_disposition=False, repaired_points_used=0)
DERIVED = {'R_HJC', 'L_HJC', 'R_HJC_reg', 'L_HJC_reg'}
HAN_AUX = {'head_l', 'head_r', 'head_front'}
LONG_CONFIG = json.loads((CFG/'andy_optical_long_anomalies_v1.json').read_text())['detector']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def asset(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def verify(ref):
    if sha(ref['path']) != ref['sha256']:
        raise ValueError('Input hash changed: '+ref['path'])


def json_value(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False,
                  default=json_value, separators=(',', ':'))
    return asset(path)


def native_id(row):
    s = row['source']
    return s.get('path', s.get('member'))


def key(row):
    return row['actor_id'], Path(native_id(row)).stem, row['role']


def roster_check(rows, expected_count, expected_frames):
    keys = [key(r) for r in rows]
    if len(set(keys)) != len(rows) or len(rows) != expected_count:
        raise ValueError('Incomplete or duplicate original roster')
    if sum(r['frames'] for r in rows) != expected_frames:
        raise ValueError('Original frame denominator changed')


def dependency_audit():
    architecture = read(CFG/'active_architecture_v1.json')
    classes = {e['path']: e['class'] for e in architecture['entries']}
    pending = [Path(__file__).resolve()]
    seen = set()
    while pending:
        p = pending.pop()
        if p in seen:
            continue
        seen.add(p)
        rel = str(p.relative_to(ROOT))
        if classes.get(rel) == 'frozen_historical':
            raise ValueError('Historical dependency: '+rel)
        if p == Path(__file__).resolve():
            package = ''
        else:
            mod = '.'.join(p.relative_to(ROOT/'utils').with_suffix('').parts)
            package = mod.rsplit('.', 1)[0]
        for node in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom):
                name = importlib.util.resolve_name('.'*node.level+(node.module or ''), package) if node.level else node.module
                names = [name]+[name+'.'+n.name for n in node.names] if name else []
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            for name in names:
                if name.startswith('motiogen.'):
                    path = (ROOT/'utils').joinpath(*name.split('.'))
                    candidates = [path.with_suffix('.py'), path/'__init__.py']
                    for candidate in candidates:
                        if candidate.exists():
                            pending.append(candidate)
    loaded = []
    for name, module in list(sys.modules.items()):
        f = getattr(module, '__file__', None)
        if name.startswith('motiogen.') and f:
            rel = str(Path(f).resolve().relative_to(ROOT))
            if classes.get(rel) == 'frozen_historical':
                raise ValueError('Loaded historical module: '+rel)
            loaded.append(rel)
    direct = [n.module for n in ast.walk(ast.parse(Path(__file__).read_text()))
              if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('motiogen.')]
    assert direct == ['motiogen.evalkit.alignment.core',
                      'motiogen.evalkit.alignment.c3d_points',
                      'motiogen.evalkit.alignment.optical_sources']
    return {'static_graph': [asset(p) for p in sorted(seen)], 'loaded_modules': sorted(loaded),
            'historical_imports': [], 'direct_imports': direct}


def source_rows():
    han = read(RUNS/'20261125_osim_han_optical_retained/decoded_v1/receipt.json')['rows']
    full = read(RUNS/'20261125_osim_han_optical_full/decoded_v2/receipt.json')['rows']
    oc = read(RUNS/'20261125_osim_opencap_optical/decoded_v2/receipt.json')['rows']
    admission = read(RUNS/'20261125_osim_han_optical_admission/admission_v1.json')
    pointer = read(CFG/'active_han_optical_admission_v1.json')
    verify(pointer['registration']); verify(pointer['admission'])
    roster_check(full, 415, 1625112); roster_check(han, 408, 1597235); roster_check(oc, 170, 86582)
    admitted = {r['source_id']:r for r in admission['records'] if r['decision']=='admit'}
    assert {native_id(r) for r in han} == set(admitted)
    for row in han:
        a = admitted[native_id(row)]
        assert row['actor_id'] == a['actor_id'] and row['source']['sha256'] == a['sha256']
        assert row['role'] == a['role'] and row['frames'] == a['frames']
    excluded = [r for r in full if native_id(r) not in admitted]
    assert len(excluded) == 7
    for rows, file in [(han,'20261125_osim_han_optical_retained/registration_v1.json'),
                       (oc,'20261125_osim_opencap_optical/registration_v2.json')]:
        reg = read(RUNS/file)
        declared = {(a['actor_id'], role, s.get('path',s.get('member')),s['sha256'])
                    for a in reg['actors'] for role in ('calibration','validation') for s in a[role]}
        actual = {(r['actor_id'],r['role'],native_id(r),r['source']['sha256']) for r in rows}
        assert actual == declared
    return han, oc, excluded, admission


def group_definitions(source):
    g = {}
    def put(body, names):
        g[body] = names.split() if isinstance(names, str) else names
    if source == 'han':
        put('Head', 'head_top head_l_ant head_r_ant head_l_post head_r_post')
        put('Thorax', 'trunk_c7 trunk_manu trunk_xyph trunk_t8 trunk_t12')
        put('Pelvis', 'pelvis_l_asis pelvis_r_asis pelvis_r pelvis_r_ilcr pelvis_r_psis pelvis_sac pelvis_l_psis pelvis_l_ilcr pelvis_l')
        for s, upper in [('l','L'),('r','R')]:
            put(upper+'ShoulderGirdle', [f'trunk_{s}_acro'])
            put(upper+'UpperArm', [s+'_'+n for n in ('sho_ant','sho_post','bicep','tricep','elb_lat','elb_med')])
            put(upper+'Forearm', [s+'_'+n for n in ('farm_ant','farm_post','wri_lat','wri_med')])
            put(upper+'Hand', [s+'_hand',s+'_thmb'])
            put(upper+'Thigh', [s+'_'+n for n in ('hip_grtr','thigh_antprox','thigh_postprox','thigh_postdist','thigh_antdist','thigh_ant','thigh_med','thigh_pos','knee_lat','knee_med')])
            put(upper+'Shank', [s+'_'+n for n in ('shank_antprox','shank_postprox','shank_postdist','shank_antdist','shank_med','ank_lat','ank_med')])
            put(upper+'Foot', [s+'_foot_'+n for n in ('heel','lat','m5','m2','toe','m1','med','navi')])
        put('AbdominalSurfaceAuxiliary', ['trunk_abdl'])
        put('Static41_Head', 's006_HeadL s006_HeadR s006_HeadFront')
        put('Static41_Thorax', 's006_Chest s006_SpineThoracic2 s006_SpineThoracic12')
        put('Static41_Pelvis', 's006_WaistLFront s006_WaistL s006_WaistBack s006_WaistR s006_WaistRFront')
        for s in 'LR':
            for body, suffixes in [('ShoulderGirdle',['ShoulderTop']),('UpperArm',['Arm','ElbowOut','ElbowIn']),
                                   ('Forearm',['WristIn','WristOut']),('Hand',['Hand2']),
                                   ('Thigh',['ThighFrontLow','KneeOut','KneeIn']),('Shank',['ShinFrontHigh','AnkleOut']),
                                   ('Foot',['HeelBack','Forefoot2','Forefoot5'])]:
                put('Static41_'+s+body, ['s006_'+s+n for n in suffixes])
    else:
        put('Head', [])
        put('Thorax', 'C7 R_Sternum L_Sternum')
        put('Pelvis', 'r.ASIS L.ASIS r.PSIS L.PSIS')
        for s, low in [('L','L'),('R','r')]:
            put(s+'ShoulderGirdle', [s+'_Shoulder'])
            put(s+'UpperArm', [s+'_'+n for n in ('humerus','elbow_med','elbow_lat')])
            put(s+'Forearm', [s+'_'+n for n in ('forearm','wrist_radius','wrist_ulna')])
            put(s+'Thigh', [low+'_thigh'+str(i) for i in range(1,5+(s=='R'))]+[low+'_knee',low+'_mknee'])
            put(s+'Shank', [low+'_shank_antsup']+[low+'_sh'+str(i) for i in range(2,4+(s=='R'))]+[low+'_ankle',low+'_mankle'])
            put(s+'Foot', [low+'_'+n for n in ('calc','5meta','toe')])
    assigned = [n for v in g.values() for n in v]
    assert len(assigned)==len(set(assigned)), 'Exclusive proposed marker ownership required'
    return g


def bilateral_definitions(source):
    if source == 'han':
        b = {'head_anterior_vs_posterior':[['head_r_ant','head_l_ant'],['head_r_post','head_l_post']],
             'pelvis_anterior_vs_posterior':[['pelvis_r_asis','pelvis_l_asis'],['pelvis_r_psis','pelvis_l_psis']],
             'pelvis_crest_vs_sides':[['pelvis_r_ilcr','pelvis_l_ilcr'],['pelvis_r','pelvis_l']],
             'upper_arm_sides_vs_shoulder':[['r_sho_ant','l_sho_ant'],['trunk_r_acro','trunk_l_acro']],
             'Static41_pelvis_sides':[['s006_WaistRFront','s006_WaistLFront'],['s006_WaistR','s006_WaistL']]}
        for side in 'lr':
            b[side+'_arm_medial_lateral'] = [[side+'_elb_lat',side+'_elb_med'],[side+'_wri_lat',side+'_wri_med']]
            b[side+'_leg_medial_lateral'] = [[side+'_knee_lat',side+'_knee_med'],[side+'_ank_lat',side+'_ank_med']]
        return b
    return {'pelvis_anterior_vs_posterior':[['r.ASIS','L.ASIS'],['r.PSIS','L.PSIS']],
            'shoulder_vs_sternum':[['R_Shoulder','L_Shoulder'],['R_Sternum','L_Sternum']],
            'right_arm_medial_lateral':[['R_elbow_lat','R_elbow_med'],['R_wrist_radius','R_wrist_ulna']],
            'left_arm_medial_lateral':[['L_elbow_lat','L_elbow_med'],['L_wrist_radius','L_wrist_ulna']],
            'static_right_leg_medial_lateral':[['r_knee','r_mknee'],['r_ankle','r_mankle']],
            'static_left_leg_medial_lateral':[['L_knee','L_mknee'],['L_ankle','L_mankle']]}


def decode(row, archive=None):
    source = row['source']
    verify(row['decoded'])
    if 'path' in source:
        raw_bytes = Path(source['path']).read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == source['sha256']
        params = parameters(raw_bytes, allow_empty=True)
        if params['POINT:USED'].number(unsigned=True)==0:
            assert row['frames']==7729
            return None, {'POINT:USED':0, 'frames':row['frames'], 'source_hash_verified':True,
                          'status':'excluded_no_original_point_fields'}
        d = IntelFloatPoints(raw_bytes)
        literal = d.names
        names = [n.removeprefix('QTMMod_') for n in literal]
        points, times, valid = d.points.copy(), d.times, d.valid
        points[~valid] = np.nan
        clock = {k:v.strings() for k,v in params.items() if k in (
            'PROCESSING:Creation date','PROCESSING:Creation time','PROCESSING:Date_yyyymmdd',
            'POINT:X_SCREEN','POINT:Y_SCREEN')}
        units = d.units
    else:
        raw_bytes = archive.read(source['member'])
        assert hashlib.sha256(raw_bytes).hexdigest() == source['sha256']
        d = trc_points(raw_bytes)
        points, times, valid, names = d['points'],d['times'],d['valid'],d['names']
        literal = names.copy(); units = d['units']; clock = {}
    assert names == row['marker_names'] and len(points) == row['frames']
    with np.load(row['decoded']['path'],allow_pickle=False) as z:
        assert np.array_equal(valid,z['valid']) and np.array_equal(times,z['times'])
        assert np.array_equal(times,z['source_times'])
        # C3D is bit-exact; the prior TRC SDK decoder can differ only by its
        # already registered float64 multiplication/serialization rounding.
        both = valid
        delta = abs(points[both]-z['points'][both])
        bound = 4*np.finfo(float).eps*np.maximum(1.,abs(points[both]))
        assert np.all(delta<=bound)
        error = float(delta.max()) if delta.size else 0.
        if 'path' in source:
            assert error == 0.
    return dict(points=points, times=times, names=names, literal_names=literal, valid=valid), {
        'source':source, 'decoded':row['decoded'], 'original_units':units,
        'native_fields':len(names), 'native_slots':int(valid.size), 'native_valid_points':int(valid.sum()),
        'literal_to_registered_names':list(zip(literal,names)),
        'native_clock_s':[float(times[0]),float(times[-1])], 'source_metadata':clock,
        'absolute_acquisition_clock_verified':False, 'acquisition_order_available':False,
        'clock_interpretation':'Original within-record clock. Creation fields are metadata only; no timezone or acquisition-clock qualification.',
        'original_coordinate_comparison_max_m':error,'labels_validity_times_match':True}


def align_raw(row, decoded, metadata, names):
    p = np.full((len(decoded['times']),len(names),3),np.nan)
    indices = {name:i for i,name in enumerate(names)}
    present = np.zeros(len(names), bool)
    for j,name in enumerate(decoded['names']):
        if name in indices:
            p[:,indices[name]] = decoded['points'][:,j]; present[indices[name]]=True
    reasons = np.where(np.isfinite(p).all(-1),0,1).astype(np.uint8)
    actor, motion, role = key(row)
    meta = dict(metadata, native_present_surface_fields=[n for n,v in zip(names,present) if v],
                structural_absence_fields=[n for n,v in zip(names,present) if not v],
                core_raw_slots_are_padded_analysis_slots=True)
    return pre.RawMotion(actor,motion,role,tuple(names),p,decoded['times'],reasons,meta),present


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [(int(a),int(b-1)) for a,b in edges.reshape(-1,2)]


def missing_stats(raw, present):
    short = long = edge = 0
    episodes = []; whole = []
    for j in np.flatnonzero(present):
        bad = raw.reasons[:,j]!=0
        if bad.all():
            whole.append(raw.names[j])
        for a,b in runs(bad):
            bounded = a>0 and b+1<len(bad)
            span = float(raw.times[b+1]-raw.times[a-1]) if bounded else None
            tolerance = 8*np.finfo(float).eps*max(1.,abs(float(raw.times[max(0,a-1)])),abs(float(raw.times[min(len(bad)-1,b+1)])))
            kind = 'short_bounded_le_100ms' if bounded and span<=.1+tolerance else 'long_bounded' if bounded else 'unbounded_edge'
            count=b-a+1
            if kind.startswith('short'): short+=count
            elif bounded: long+=count
            else: edge+=count
            episodes.append(dict(marker=raw.names[j],frames_zero_based=[a,b],points=count,kind=kind,endpoint_span_s=span))
    return dict(short_gap_points=short,long_bounded_gap_points=long,unbounded_edge_gap_points=edge,
                whole_motion_missing_markers=whole,episodes=episodes)


def signed_height(raw, labels):
    p=raw.original_only()[:,[raw.names.index(n) for n in labels]]
    cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);norm=np.linalg.norm(cross,axis=1)
    scale=np.nan_to_num(np.linalg.norm(p[:,1]-p[:,0],axis=1)*np.linalg.norm(p[:,2]-p[:,0],axis=1))
    good=np.isfinite(p).all((1,2)) & (norm>64*np.finfo(float).eps*np.maximum(1.,scale))
    h=np.full(len(p),np.nan)
    h[good]=np.sum(cross[good]*(p[good,3]-p[good,0]),axis=1)/norm[good]
    h[abs(h)<=64*np.finfo(float).eps]=np.nan
    return h


def oriented_definitions(source):
    if source=='han':
        head=['head_l_ant','head_r_ant','head_l_post','head_r_post']
        result={'head_plane_'+str(i):list(c)+['head_top'] for i,c in enumerate(combinations(head,3))}
        result['pelvis_surface']= ['pelvis_l_asis','pelvis_r_asis','pelvis_sac','pelvis_l_ilcr']
        return result
    return {'pelvis_surface':['L.ASIS','r.ASIS','L.PSIS','r.PSIS']}


def chirality(raw, definitions, calibration_signs):
    result={}
    for name,labels in definitions.items():
        h=signed_height(raw,labels);valid=np.isfinite(h);reference=calibration_signs[name]
        opposite=valid&(np.sign(h)!=reference) if reference is not None else np.zeros(len(h),bool)
        result[name]={'labels':labels,'reference_sign':reference,'valid_frames':int(valid.sum()),
                      'opposite_frames':int(opposite.sum()),'opposite_frame_ranges':runs(opposite),
                      'median_signed_height_m':float(np.median(h[valid])) if valid.any() else None,
                      'status':'checked' if reference is not None and valid.any() else 'unobservable_not_checked',
                      'interpretation':'Raw oriented surface geometry only; sign changes alone do not establish relabeling.'}
    return result


def head_swap_evidence(raw, calibration_pairs):
    labels=['head_l_ant','head_r_ant','head_l_post','head_r_post','head_top']
    if not set(labels)<=set(raw.names): return None
    p=raw.original_only()[:,[raw.names.index(n) for n in labels]]
    complete=np.isfinite(p).all((1,2));pairs=list(combinations(range(5),2));swapped=p[:,[2,1,0,3,4]]
    original=np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=1) for i,j in pairs],axis=1)
    alternate=np.stack([np.linalg.norm(swapped[:,i]-swapped[:,j],axis=1) for i,j in pairs],axis=1)
    a=np.sqrt(np.mean((original-calibration_pairs)**2,axis=1));b=np.sqrt(np.mean((alternate-calibration_pairs)**2,axis=1))
    return {'complete_frames':int(complete.sum()),'original_pair_distance_RMS_median_m':float(np.median(a[complete])) if complete.any() else None,
            'left_anterior_posterior_swap_hypothesis_RMS_median_m':float(np.median(b[complete])) if complete.any() else None,
            'swap_lower_RMS_frames':int((complete&(b<a)).sum()),'diagnostic_only':True,'labels_changed':False}


def tree_design(source, groups, rows):
    bodies=['Pelvis','Thorax']+(['Head'] if source=='han' else [])
    parents=[-1,0]+([1] if source=='han' else [])
    for side in 'LR':
        for name,parent in [('ShoulderGirdle','Thorax'),('UpperArm',side+'ShoulderGirdle'),
                            ('Forearm',side+'UpperArm')]+([('Hand',side+'Forearm')] if source=='han' else []):
            bodies.append(side+name);parents.append(bodies.index(parent))
    for side in 'LR':
        for name,parent in [('Thigh','Pelvis'),('Shank',side+'Thigh'),('Foot',side+'Shank')]:
            bodies.append(side+name);parents.append(bodies.index(parent))
    assert all(p<i for i,p in enumerate(parents)) and len(bodies)==(17 if source=='han' else 14)
    body_specs=[]
    for body in bodies:
        names=groups[body]
        typical=[n for n in names if n not in {'r_mknee','L_mknee','r_mankle','L_mankle'}]
        body_specs.append({'body':body,'parent':None if body=='Pelvis' else bodies[parents[bodies.index(body)]],
                           'markers':names,'typical_dynamic_marker_count':len(typical),
                           'static_only_additions':sorted(set(names)-set(typical)),
                           'local_surface_rotation_observability':'not established; one point cannot identify segment rotation' if len(typical)==1 else
                           'axial twist unobservable from two points alone' if len(typical)==2 else
                           'potential only: requires noncollinear valid markers; anatomical frame and tree observability not proven'})
    variants={}
    for row in rows:
        names=tuple(row['marker_names']);signature=hashlib.sha256(json.dumps(names).encode()).hexdigest()[:16]
        entry=variants.setdefault(signature,{'native_names':list(names),'records':[], 'native_fields':len(names)})
        entry['records'].append('/'.join(key(row)[:2]))
    owner={n:b for b,names in groups.items() for n in names}
    features=[]
    for kind in ['shoulder','hip','knee','ankle']:
        for side in 'LR':
            features.append({'feature':kind+'_'+side.lower(),'approved_contract':'rajagopal_gold_v1',
              'reference_frame':'Thorax' if kind=='shoulder' else 'Pelvis' if kind=='hip' else side+'Thigh' if kind=='knee' else side+'Shank',
              'definition':{'shoulder':'upper-arm and forearm long axes in fixed thorax anatomical basis; mirror left per approved public chart',
                            'hip':'thigh and shank long axes in fixed pelvis anatomical basis; mirror left per approved public chart',
                            'knee':'signed posterior flexion of thigh/shank; zero collinear long axes',
                            'ankle':'single-foot heel-to-forefoot pitch in fixed shank sagittal frame; positive dorsiflexion; zero perpendicular to shank long axis'}[kind],
              'binding_status':'proposed_only; axes, joint anchors, chart probes and observability remain unvalidated'})
    return {'source':source,'status':'review_proposal_only','bodies':body_specs,'names':bodies,'parents':parents,
            'intrinsic_orders':['ZXY']*len(bodies),'couplers':0,'offset_frame':'parent','child_frame_offset':[0,0,0],
            'numeric_offsets_fitted':False,'model_generated':False,'source_world_up':'Z' if source=='han' else 'Y',
            'target_world_up':'Y','target_gravity_direction':[0,-1,0],
            'source_to_target_basis':[[1,0,0],[0,0,1],[0,-1,0]] if source=='han' else np.eye(3,dtype=int).tolist(),
            'variants':variants,'field_inventory':[{'name':n,'proposed_body':owner.get(n),
                'classification':'provider_derived_not_surface' if n in DERIVED else 'auxiliary_provenance_unqualified' if n in HAN_AUX else
                'static41_native_field_no_dynamic_alias' if n.startswith('s006_') else 'surface_marker',
                'binding_status':'proposal_only' if n in owner else 'not_bound'} for n in sorted({n for r in rows for n in r['marker_names']})],
            'features':features,'approved_policy':asset(CFG/'fixed_skeleton_public_features_v1.json'),
            'ROM_contract':asset(ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json'),
            'family_registration_gap':'Existing public builder only accepts pig17/bvh65 and requires hand anchors. Source-specific generic feature binding needs future review; no family spoofing.',
            'unobservable':['independent subtalar','independent first MTP','individual cervical and spinal levels','independent scapula/clavicle anatomical frames']+
                           (['sparse hand axial twist','static41 to dynamic frame correspondence'] if source=='han' else ['head relative thorax: no head cluster','wrist/hand rotation: no hand cluster']),
            'elbow_binding_review':'Han epicondyle descriptions anatomically refer to humerus, while supplement segment column says forearm. Proposed upper-arm ownership is explicit and awaits review.' if source=='han' else None,
            **DENIALS}


def scan_source(source, rows, folder, excluded=(), admission=None):
    groups=group_definitions(source);names=tuple(sorted({n for values in groups.values() for n in values}))
    scanned_groups={b:{'markers':v,'interpretation':'native surface layout evidence; proposed grouping, not a proven rigid body'} for b,v in groups.items()}
    bilateral=bilateral_definitions(source);orient=oriented_definitions(source)
    archive=zipfile.ZipFile(rows[0]['source']['archive']['path']) if source=='opencap' else None
    if archive:
        verify(rows[0]['source']['archive'])
        assert {r['source']['member'] for r in rows}=={n for n in archive.namelist() if '/MarkerData/Mocap/' in n and n.endswith('.trc')}
    else:
        rawroot=Path(read(RUNS/'20261125_osim_han_optical_retained/registration_v1.json')['config']['raw_root'])
        assert {str(p) for p in rawroot.rglob('*.c3d')}=={native_id(r) for r in list(rows)+list(excluded)}
    calibrations={};detectors={};signs={};headpairs={};input_refs=[]
    for actor in sorted({r['actor_id'] for r in rows}):
        selected=[r for r in rows if r['actor_id']==actor and r['role']=='calibration'];assert len(selected)==2
        cal=[]
        for row in selected:
            decoded,meta=decode(row,archive);raw,_=align_raw(row,decoded,meta,names);cal.append(raw)
        calibrations[actor]=cal;detectors[actor]=pre.freeze_detectors(cal,groups,LONG_CONFIG)
        signs[actor]={}
        for name,labels in orient.items():
            values=[signed_height(raw,labels) for raw in cal]
            med=[float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None for v in values]
            signs[actor][name]=float(np.sign(med[0])) if all(v is not None for v in med) and np.sign(med[0])==np.sign(med[1]) else None
        if source=='han':
            labels=['head_l_ant','head_r_ant','head_l_post','head_r_post','head_top']
            headpairs[actor]=np.mean([[np.nanmedian(np.linalg.norm(raw.original_only()[:,names.index(a)]-raw.original_only()[:,names.index(b)],axis=1)) for a,b in combinations(labels,2)] for raw in cal],axis=0)
        write(folder/'detectors'/f'{actor.split("/")[-1]}.json',detectors[actor])
    write(folder/'tree_design.json',tree_design(source,groups,rows))
    summaries=[];raw_rows=[];screened_rows=[];started=time.monotonic()
    def stream():
        for index,row in enumerate(rows):
            decoded,meta=decode(row,archive);raw,present=align_raw(row,decoded,meta,names)
            before=pre.inspect_motion(raw,scanned_groups,bilateral)
            screened,long=pre.mask_motion(raw,detectors[raw.actor]);after=pre.inspect_motion(screened,scanned_groups,bilateral)
            native_missing=missing_stats(raw,present);screened_missing=missing_stats(screened,present)
            repair=long['repair'];assert not np.any(repair['imputed']&long['long_protected'])
            assert np.array_equal(repair['points'][screened.reasons==0],raw.points[screened.reasons==0])
            assert not np.any(long['added'] & (raw.reasons!=0))
            coverage={n:int(np.isfinite(decoded['points'][:,j]).all(-1).sum()) for j,n in enumerate(decoded['names'])}
            supported=np.asarray(detectors[raw.actor]['short']['available_calibration_actions_per_marker'])>0
            counts={'native_slots':meta['native_slots'],'native_valid_points':meta['native_valid_points'],
                    'surface_slots':int(len(raw.times)*present.sum()),'source_valid_surface_points':int((raw.reasons[:,present]==0).sum()),
                    'reliable_surface_points':int((screened.reasons[:,present]==0).sum()),
                    'reliable_surface_points_without_temporal_calibration':int((screened.reasons[:,present&~supported]==0).sum()),
                    'long_detector_added_points':int(long['added'][:,present].sum()),
                    'long_protected_points':int(long['long_protected'][:,present].sum()),
                    'continuity_only_imputed_points':int(repair['imputed'][:,present].sum()),
                    'remaining_unresolved_surface_points':int(repair['unresolved'][:,present].sum()),
                    'missing_reason_points':int(((screened.reasons[:,present]&1)!=0).sum()),
                    'coincident_reason_points':int(((screened.reasons[:,present]&2)!=0).sum()),
                    'short_jump_reason_points':int(((screened.reasons[:,present]&4)!=0).sum())}
            masks=folder/'masks'/f'{raw.actor.split("/")[-1]}__{raw.motion}.npz';masks.parent.mkdir(parents=True,exist_ok=True)
            with masks.open('xb') as stream_file:
                np.savez_compressed(stream_file,names=np.asarray(raw.names),native_present=present,times=raw.times,
                    original_reasons=raw.reasons,reasons=screened.reasons,added=long['added'],long_protected=long['long_protected'],
                    continuity_only_imputed=repair['imputed'])
            evidence={'actor':raw.actor,'motion':raw.motion,'role':raw.role,'frames':len(raw.times),'counts':counts,
                      'source_metadata':meta,'coverage':coverage,'raw_gaps':native_missing,'screened_gaps':screened_missing,
                      'long_episodes':long['episodes'],'long_ambiguous_points':int(long['ambiguous'][:,present].sum()),
                      'unidentified_native_markers':[n for n,v,s in zip(names,present,supported) if v and not s],
                      'raw_oriented_geometry':chirality(raw,orient,signs[raw.actor]),
                      'screened_oriented_geometry':chirality(screened,orient,signs[raw.actor]),
                      'head_swap_hypothesis':head_swap_evidence(raw,headpairs[raw.actor]) if source=='han' else None,
                      'raw_layout':before,'screened_layout':after,'masks':asset(masks),**DENIALS}
            ref=write(folder/'records'/f'{raw.actor.split("/")[-1]}__{raw.motion}.json',evidence)
            summaries.append({k:evidence[k] for k in ('actor','motion','role','frames','counts','unidentified_native_markers') } | {'evidence':ref})
            raw_rows.append(before);screened_rows.append(after)
            input_refs.extend([row['decoded']]+([{'path':row['source']['path'],'sha256':row['source']['sha256']}] if 'path' in row['source'] else []))
            if index%10==0 or index+1==len(rows):
                print(json.dumps({'source':source,'completed':index+1,'total':len(rows),'elapsed_s':round(time.monotonic()-started,1)}),flush=True)
            yield screened
    expected=[key(r) for r in rows]
    core=pre.scan_dataset(stream(),expected=expected,groups=scanned_groups,bilateral=bilateral,output=folder/'screened_core_receipt.json')
    # Run the actual core for the unmasked source view as well. Re-decode via
    # a generator; do not retain the full corpus or change core implementation.
    def raw_stream():
        for row in rows:
            decoded,meta=decode(row,archive)
            yield align_raw(row,decoded,meta,names)[0]
    raw_core=pre.scan_dataset(raw_stream(),expected=expected,groups=scanned_groups,bilateral=bilateral,output=folder/'original_core_receipt.json')
    conflicts=[];calibration_conflicts=[];bilateral_flags=[]
    for before,after in zip(raw_rows,screened_rows):
        for state,row in [('source_valid',before),('screened',after)]:
            det=detectors[row['actor']]['long']
            for pair in det['pairs']:
                if not pair['qualified']:continue
                k='/'.join(pair['markers']);stats=row['groups'][pair['body']]['pairs'][k];med=stats['median_m']
                if med is None:continue
                deviation=abs(med-pair['median_m'])
                if deviation>pair['absolute_deviation_bound_m']:
                    conflicts.append({'actor':row['actor'],'motion':row['motion'],'role':row['role'],'view':state,'body':pair['body'],
                                      'pair':k,**stats,'reference_m':pair['median_m'],'deviation_m':deviation,
                                      'frozen_bound_m':pair['absolute_deviation_bound_m'],
                                      'interpretation':'candidate, not confirmed reattachment or automatic mask'})
        for name,v in before['bilateral'].items():
            if v['negative_frames']:
                bilateral_flags.append({'actor':before['actor'],'motion':before['motion'],'role':before['role'],'check':name,**v})
    for actor in detectors:
        cal=[r for r in raw_rows if r['actor']==actor and r['role']=='calibration']
        for body in groups:
            for pair, first in cal[0]['groups'][body]['pairs'].items():
                second=cal[1]['groups'][body]['pairs'][pair]
                a,b=first['median_m'],second['median_m']
                calibration_conflicts.append({'actor':actor,'body':body,'pair':pair,'motions':[r['motion'] for r in cal],
                    'medians_m':[a,b],'absolute_difference_m':abs(a-b) if a is not None and b is not None else None,
                    'within_action_P95_m':[first['absolute_deviation_P95_m'],second['absolute_deviation_P95_m']],
                    'central_distance_bands_disjoint':bool(abs(a-b)>first['absolute_deviation_P95_m']+second['absolute_deviation_P95_m']) if a is not None and b is not None else None,
                    'interpretation':'continuous contrast; disjoint 95% distance bands are a review clue, not a calibrated pass/fail test'})
    excluded_rows=[]
    for row in excluded:
        decoded,meta=decode(row)
        known=next(r for r in admission['records'] if r['source_id']==native_id(row))
        if decoded is None:
            evidence={'source':row['source'],'actor':row['actor_id'],'frames':row['frames'],'native_decode':meta,'existing_disposition':known}
        else:
            raw,_=align_raw(row,decoded,meta,names)
            evidence={'source':row['source'],'actor':row['actor_id'],'frames':row['frames'],'native_decode':meta,'existing_disposition':known,
                      'layout':pre.inspect_motion(raw,scanned_groups,bilateral),'oriented_geometry':chirality(raw,orient,signs[raw.actor]),
                      'swap_hypothesis':head_swap_evidence(raw,headpairs[raw.actor])}
            old_count=sum(d.get('reversed_frames',0) for d in known['defects'])
            # First support plane is the same original head triplet used in
            # the registered diagnostic; its top-point sign is pose invariant.
            assert evidence['oriented_geometry']['head_plane_0']['opposite_frames']==old_count
        excluded_rows.append(evidence)
    totals={k:sum(r['counts'][k] for r in summaries) for k in summaries[0]['counts']}
    actor_summary=[]
    for actor in detectors:
        rs=[r for r in summaries if r['actor']==actor]
        flagged={r['motion'] for r in conflicts if r['actor']==actor and r['view']=='source_valid'}
        old_excluded=[r for r in excluded if r['actor_id']==actor]
        actor_summary.append({'actor':actor,'retained_records':len(rs),'original_records':len(rs)+len(old_excluded),
            'retained_layout_candidate_records':len(flagged),'candidate_motions':sorted(flagged),
            'candidate_fraction_retained':len(flagged)/len(rs),'candidate_fraction_original':len(flagged)/(len(rs)+len(old_excluded)),
            'candidate_fraction_retained_exceeds_10pct':len(flagged)/len(rs)>.1,
            'existing_confirmed_excluded_records':len(old_excluded),'new_confirmed_reattachments':0,
            'confirmation_status':'No independent acquisition evidence establishes new reattachments; candidates remain unresolved.',
            'records_with_unidentified_markers':[r['motion'] for r in rs if r['unidentified_native_markers']]})
    summary={'source':source,'actors':actor_summary,'records':len(rows),'frames':sum(r['frames'] for r in rows),
        'layout_field_count_histogram':dict(sorted(Counter(len(r['marker_names']) for r in rows).items())),
        'totals':totals,'core_receipts':{'source_valid':raw_core,'screened':core},
        'native_denominator_is_separate_from_core_padded_slots':True,
        'core_chronological_transitions_authoritative':False,'absolute_acquisition_clock_verified':False,
        'ten_percent_policy':'affected-record fraction only; no 10% pair-distance amplitude threshold',
        'candidate_basis':'Per-motion pair median exceeds existing two-calibration long-detector bound. No new mask or disposition from whole-motion shift.',
        'head_check_status':'source head cluster checked, static41 lacks dynamic correspondence' if source=='han' else 'unobservable_not_checked',
        'calibration_records':sum(r['role']=='calibration' for r in rows),**DENIALS}
    write(folder/'records_index.json',summaries);write(folder/'layout_candidates.json',conflicts)
    write(folder/'calibration_pair_contrasts.json',calibration_conflicts);write(folder/'bilateral_flags.json',bilateral_flags)
    write(folder/'excluded_original_records.json',excluded_rows);write(folder/'summary.json',summary)
    for ref in input_refs:verify(ref)
    if archive:verify(rows[0]['source']['archive']);archive.close()
    return summary


def self_check(folder):
    folder.mkdir(parents=True,exist_ok=False)
    checks=[]
    def ok(name):checks.append(name)
    def raw(motion,role='validation',points=None,times=None):
        if times is None:times=np.arange(30)*.01
        if points is None:points=np.broadcast_to(np.array([[0,0,0],[.2,0,0],[0,.2,0],[0,0,.2]]),(len(times),4,3)).copy()
        reasons=np.where(np.isfinite(points).all(-1),0,1).astype(np.uint8)
        return pre.RawMotion('synthetic',motion,role,tuple('abcd'),points,times,reasons,{'absolute_acquisition_clock_verified':False})
    a,b=raw('a','calibration'),raw('b','calibration');groups={'segment':list('abcd')}
    d=pre.freeze_detectors([a,b],groups,LONG_CONFIG);normal=raw('normal');screen,long=pre.mask_motion(normal,d)
    assert not screen.reasons.any();ok('normal rigid source remains reliable')
    p=normal.points.copy();p[6:15,0]=np.nan
    gap=raw('gap',points=p);fixed=pre.continuity_positions(gap)
    assert fixed['imputed'][:,0].sum()==9;ok('100ms inclusive endpoint gap')
    p=normal.points.copy();p[6:16,0]=np.nan
    assert not pre.continuity_positions(raw('longgap',points=p))['imputed'].any();ok('110ms gap not filled')
    p=normal.points.copy();p[5:22,0]+=[.7,.6,.5]
    screened,detail=pre.mask_motion(raw('episode',points=p),d)
    assert detail['long_protected'].any() and not (detail['repair']['imputed']&detail['long_protected']).any()
    assert np.array_equal(detail['repair']['points'][screened.reasons==0],p[screened.reasons==0]);ok('long anomaly protects original-only observations')
    h=signed_height(normal,list('abcd'));swapped=raw('swap',points=normal.points[:,[0,2,1,3]])
    assert np.allclose(h,-signed_height(swapped,list('abcd')));ok('known label interchange reverses signed geometry')
    g={'segment':{'markers':list('abcd'),'interpretation':'synthetic'}}
    for tag,records,expected in [('missing',[a,b],[key_ for key_ in [('synthetic','a','calibration'),('synthetic','b','calibration'),('synthetic','normal','validation')]]),
                                 ('duplicate',[a,b,b],[('synthetic','a','calibration'),('synthetic','b','calibration')])]:
        try:pre.scan_dataset(records,expected=expected,groups=g,bilateral={},output=folder/(tag+'.json'))
        except ValueError:ok(tag+' roster rejected')
        else:raise AssertionError('Bad roster accepted')
    row={'actor_id':'synthetic','role':'validation','source':{'path':'variant.c3d'}}
    decoded={'times':normal.times,'points':normal.points[:,:2],'names':['a','b']}
    view,present=align_raw(row,decoded,{'native_slots':60},tuple('abcd'))
    assert present.sum()*len(view.times)==60 and view.points.shape[1]==4
    assert not np.isfinite(view.points[:,2:]).any();ok('structural padding never enters native denominator')
    assert not normal.metadata['absolute_acquisition_clock_verified'];ok('unknown clock remains unqualified')
    audit=dependency_audit();ok('static and loaded historical import guards')
    write(folder/'result.json',{'passed':True,'checks':checks,'dependency_audit':audit,**DENIALS})


def execute(folder):
    folder.mkdir(parents=True,exist_ok=False)
    env_expected=read(RUNS/'20261127_k5_core_consolidation/environment.json')
    assert sys.version==env_expected['python_version'] and np.__version__==env_expected['numpy'] and scipy.__version__==env_expected['scipy']
    assert Path(sys.executable).resolve()==Path(env_expected['python']).resolve()
    threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}
    assert set(threads.values())=={'1'}
    opensim_version=subprocess.check_output([sys.executable,'-B','-c','import opensim; print(opensim.GetVersionAndDate())'],cwd=folder,text=True).strip()
    assert opensim_version==env_expected['opensim']
    dependency=dependency_audit()
    snapshot=folder/'implementation';snapshot.mkdir()
    for ref in dependency['static_graph']:
        p=Path(ref['path']);target=snapshot/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    inputs=[CFG/'active_architecture_v1.json',CFG/'active_han_optical_admission_v1.json',CFG/'andy_optical_long_anomalies_v1.json',
            RUNS/'20261125_osim_han_optical_retained/registration_v1.json',RUNS/'20261125_osim_opencap_optical/registration_v2.json',
            RUNS/'20261125_osim_han_optical_retained/decoded_v1/receipt.json',RUNS/'20261125_osim_han_optical_full/decoded_v2/receipt.json',
            RUNS/'20261125_osim_opencap_optical/decoded_v2/receipt.json',RUNS/'20261125_osim_han_optical_admission/admission_v1.json']
    registration={'environment':dict(env_expected,actual_executable=sys.executable,threads=threads),
                  'inputs':[asset(p) for p in inputs],'implementation':dependency,'detector_config':LONG_CONFIG,
                  'baseline':read(OUT/'baseline.json'),'raw_source_roles_unchanged':True,**DENIALS}
    write(folder/'registration.json',registration)
    han,oc,excluded,admission=source_rows()
    results=[scan_source('han',han,folder/'han',excluded,admission),scan_source('opencap',oc,folder/'opencap')]
    for ref in registration['inputs']+dependency['static_graph']:verify(ref)
    write(folder/'summary.json',{'sources':results,'implementation_unchanged':True,'dependency_audit':dependency_audit(),**DENIALS})


def preservation(label):
    frozen=read(RUNS/'20261127_k5_core_consolidation/frozen_inputs.json');errors=[]
    for r in frozen['assets']:
        if sha(r['path'])!=r['sha256']:errors.append(r['path'])
    with gzip.open(OUT/'worktree_before.json.gz','rt') as f:work=json.load(f)
    work_changed=[p for p,h in work.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    with gzip.open(OUT/'main_before.json.gz','rt') as f:before=json.load(f)
    main=Path('/home/heinrich/MorionGen');after={};started=time.monotonic()
    for base,dirs,files in os.walk(main,followlinks=False):
        if Path(base)==main:dirs[:]=[d for d in dirs if d!='.git']
        for n in dirs+files:
            p=Path(base)/n;k=str(p.relative_to(main))
            if p.is_symlink():after[k]={'link':os.readlink(p)}
            elif p.is_file():after[k]={'sha256':sha(p)}
            else:continue
            if len(after)%50000==0:print('preservation main',len(after),'seconds',round(time.monotonic()-started),flush=True)
    main_changed=[p for p in set(before)|set(after) if before.get(p)!=after.get(p)]
    baseline=read(OUT/'baseline.json');master=subprocess.check_output(['git','rev-parse','master'],cwd=ROOT,text=True).strip()
    result={'frozen_assets':len(frozen['assets']),'frozen_mismatches':errors,'existing_tracked_files':len(work),
            'existing_tracked_changes':work_changed,'main_files_and_symlinks_before':len(before),'main_files_and_symlinks_after':len(after),
            'main_changed_paths':sorted(main_changed),'master_ref_unchanged':master==baseline['master_commit'],
            'target_plans_still_absent':not (ROOT/'plans').exists(),'all_passed':not errors and not work_changed and not main_changed and master==baseline['master_commit']}
    write(OUT/(label+'.json'),result)
    assert result['all_passed'],result
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['self-check','run','verify'])
    parser.add_argument('--name',required=True);args=parser.parse_args()
    if not args.name.replace('_','').replace('-','').isalnum():raise ValueError('Simple new attempt name required')
    if args.command=='self-check':self_check(OUT/args.name)
    elif args.command=='verify':preservation(args.name)
    else:execute(OUT/args.name)


if __name__=='__main__':
    main()
