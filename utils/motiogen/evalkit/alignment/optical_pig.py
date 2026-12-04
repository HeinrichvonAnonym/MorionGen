"""Optical PiG tracking calibration and complete-actor, frozen-tree evaluation."""
import csv
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read, progress
from .optical_sources import load_reliable_original
from .optical_articulated import distribution, calibration_indices
from .articulated import FixedSkeleton, compile_osim, NativeOSIM
from .fixed_tree_ik import FixedTreeIK, forward, euler, calibrate_geometry
from .pig_tracking import tracking_frames, initial_states, seed_geometry, observability, initialize_axial_anchors
from ..rom.geometry import articulated_ball_features
from ..rom.sets import BallSet


def bindings():
    result = {}
    for s in 'LR':
        result['shoulder_'+s.lower()] = {'centres':[s+'UpperArm',s+'Forearm',s+'Hand'],
            'proximal_frame':'Thorax','side':s.lower(),'feature':'shoulder'}
        result['hip_'+s.lower()] = {'centres':[s+'Thigh',s+'Shank',s+'Foot'],
            'proximal_frame':'Pelvis','side':s.lower(),'feature':'hip'}
    return result


def rom_report(skeleton, transforms, contract):
    """Inspect approved feature sets without importing their source model laws."""
    rom = contract['rom']
    ref = {'path':rom['npz'],'sha256':rom['npz_sha256']};verify_asset(ref)
    features = articulated_ball_features(transforms[...,:3,3],transforms[...,:3,:3],skeleton.names,bindings())
    rows = {}
    with np.load(ref['path']) as z:
        for name, values in features.items():
            feature = name.split('_')[0]
            ball = BallSet.from_arrays({k:z[feature+'/set/'+k] for k in ('reachable','twist_start','twist_width','counts')})
            swing,twist = ball.excess(*values.T)
            bad = (swing>0)|(twist>rom['twist_tolerance_deg'])
            rows[name] = {'frames':len(values),'outside_set_frames':int(bad.sum()),
                'twist_undefined_frames':int(np.isnan(values[:,2]).sum()),
                'outside_frame_indices':np.flatnonzero(bad).tolist(),
                'maximum_swing_excess_deg':float(swing.max()),
                'maximum_twist_excess_deg':float(np.nanmax(twist)) if np.isfinite(twist).any() else None}
    return features, {'sets':ref,'bindings':bindings(),'features':rows,'limits_changed':False,
        'status':'diagnostic_only_not_full_ROM_qualified',
        'source_limit_violation_proved':False,
        'interpretation':'IK-inferred tracking states evaluated in approved public sets; this is not independent proof of a source violation. No out-of-set frame is silently removed.',
        'unqualified':['signed knee/elbow anatomical zero and axes','head/neck','wrist','single-foot ankle interpretation'],
        'not_applicable':['independent subtalar joint','independent MTP joint'],
        'K_allowed':False}


def original(row, cfg):
    record,p,t,names,raw,reasons = load_reliable_original(row)
    order = [names.index(n) for n in cfg['markers']]
    if set(names) != set(cfg['markers'])|set(cfg['auxiliary_markers']):
        raise ValueError('The original 43-field schema changed')
    return record,p[:,order]@np.asarray(cfg['source_to_OSIM_world']).T,t,names,raw,reasons,order


def calibrate(actor, cfg, anthro, folder):
    folder.mkdir(parents=True,exist_ok=False)
    records = []
    names = list(cfg['markers'])
    for row in actor['records']:
        if row['role'] != 'calibration':continue
        _,p,t,_,_,_,_ = original(row,cfg)
        ids = calibration_indices(t,cfg['calibration_interval_s'])
        records.append((row,p[ids],ids))
    if len(records)!=2:raise ValueError('The two original calibration actions must be retained')
    inter = float(np.mean([np.nanmean(np.linalg.norm(p[:,names.index('LASI')]-p[:,names.index('RASI')],axis=-1)) for _,p,_ in records]))
    analytic = [tracking_frames(p,names,anthro,inter,cfg) for _,p,_ in records]
    functional = {}
    if cfg.get('functional_anchor_initialization'):
        analytic,functional = initialize_axial_anchors(analytic,cfg)
    sk,owners,sites,coverage = seed_geometry([(p,a[0],a[1]) for (_,p,_),a in zip(records,analytic)],cfg)
    prior_offsets,prior_sites = sk.offsets_m.copy(),sites.copy()
    initial = [initial_states(sk,a[0],a[1]) for a in analytic]
    local = np.concatenate([v[0] for v in initial]);root=np.concatenate([v[1] for v in initial])
    points=np.concatenate([p for _,p,_ in records])
    weights=np.concatenate([np.full(len(p),1/(len(records)*len(p))) for _,p,_ in records])
    history=[];stable=False
    for iteration in range(cfg['calibration_max_iterations']):
        local,root,pred,status,_ = FixedTreeIK(sk,owners,sites).solve(points,local,root,cfg['ik'])
        offsets,newsites=calibrate_geometry(sk,owners,local,root,points,weights,prior_offsets,prior_sites,cfg['calibration_objective'])
        offsetstep=float(np.max(np.linalg.norm(offsets-sk.offsets_m,axis=-1)))
        sitestep=float(np.max(np.linalg.norm(newsites-sites,axis=-1)))
        history.append({'iteration':iteration+1,'offset_step_max_m':offsetstep,'site_step_max_m':sitestep,
            'pose_numerical_failure_frames':int(np.sum(status<=0)),
            'before_geometry_update':distribution(np.linalg.norm(pred-points,axis=-1))})
        sk=FixedSkeleton(sk.names,sk.parents,offsets,sk.orders);sites=newsites
        stable=max(offsetstep,sitestep)<=cfg['geometry_stop_m']
        progress(folder/'progress.json',{'state':'calibrating','iteration':iteration+1,
            'total_iterations':cfg['calibration_max_iterations'],'last':history[-1],'geometry_stable':stable})
        if stable:break
    landmarks={b:{n:sites[j].tolist() for j,n in enumerate(names) if cfg['markers'][n]['body']==b} for b in sk.names}
    receipt=compile_osim(sk,folder/'actor.osim',actor_id=actor['natural_actor_id']+':optical',
        geometry_evidence={'status':'pending_engineering_review','reference_origin':'optical_PiG_measurement_calibration',
            'calibration_sources':[r['result'] for r,_,_ in records],'equal_action_weighting':True,
            'geometry_stable':stable,'anatomical_truth':False},diagnostic_candidate=True,world_up=cfg['world_up'],landmarks=landmarks)
    source_displacements={}
    for j,b in enumerate(sk.names):
        means=[]
        for R,O,S in analytic:
            value=np.einsum('tji,tj->ti',R[:,j],S[:,j]-O[:,j]);means.append(np.nanmean(value,axis=0))
        source_displacements[b]=np.mean(means,axis=0).tolist()
    result={'schema':'andy-PiG-tracking-calibration-v1','natural_actor_id':actor['natural_actor_id'],
        'modality':'optical','model_family':cfg['model_family'],'pose_solver':'global_articulated_OSIM_IK',
        'model':receipt['model'],'actor_receipt':asset(folder/'actor.actor.json'),'geometry':sk.as_dict(),
        'local_sites_m':dict(zip(names,sites.tolist())),'attachments':cfg['markers'],
        'anthropometry':anthro,'inter_ASIS_calibrated_m':inter,'marker_radius_m':cfg['marker_radius_m'],
        'initial_offsets_m':prior_offsets.tolist(),'initial_sites_m':dict(zip(names,prior_sites.tolist())),
        'source_frame_origin_minus_anchor_local_seed_m':source_displacements,
        'source_frame_displacement_scope':'Explicit initialization convention, not an independently observed invariant transform. The frozen model tree and marker sites define the runtime transform.',
        'calibration_sources':[r['result'] for r,_,_ in records],'calibration_frame_indices':[i.tolist() for _,_,i in records],
        'functional_anchor_initialization':functional,
        'original_reliable_seed_counts':coverage,'calibration_history':history,'geometry_stable':stable,
        'calibration_sampling':'Original two full actions on the pre-existing 0.5 s grid, equal action weights; no new motion window',
        'body_observability':observability(cfg),'public_ROM_bindings':bindings(),
        'parameter_provenance':{'dimensions':'source participant table; shared bilateral sizes explicitly assumed',
            'hip_centres':'Davis regression, leg length and measured inter-ASIS from calibration; not hip_width',
            'shoulder_elbow_knee_ankle_wrist_hand':'PiG chord/offset initialization with actual marker radius',
            'waist':'Functional fixed connection of raw pelvis/thorax surface frames in calibration; PiG waist convention only initializes unidentifiable components' if functional else '0.828 times inter-hip distance above hip midpoint; declared PiG waist prior',
            'neck_anchor':'Functional fixed connection of raw thorax/head surface frames in calibration; C7 remains a thorax marker, not a neck centre' if functional else 'C7 skin landmark anchor convention; not a cervical bone centre measurement',
            'offsets_and_sites':'joint regularized whole-tree optical calibration, non-identifiable gauges tied to measurement seed',
            'zero':'identity rotations in registered tracking coordinates, not a clinical anatomical neutral-pose claim',
            'inertial_properties':'shared compiler placeholders; no load validity'},
        'clinical_PiG_angles_implemented':False,'uses_IMU':False,'repaired_samples_used':False,
        'fit_uses_validation':False,'A_qualified':False,'K_allowed':False}
    return write_new(folder/'calibration.json',result)


def evaluate_record(row, calibration, cfg, folder, rom_contract):
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=False)
    cal=read(calibration);sk=FixedSkeleton.from_dict(cal['geometry']);names=list(cfg['markers'])
    owners=np.array([sk.names.index(cfg['markers'][n]['body']) for n in names]);sites=np.array([cal['local_sites_m'][n] for n in names])
    record,p,t,raw_names,raw,reasons,order=original(row,cfg)
    R,O,_=tracking_frames(p,names,cal['anthropometry'],cal['inter_ASIS_calibrated_m'],cfg)
    init,root,missing=initial_states(sk,R,O)
    local,root,pred,status,iterations=FixedTreeIK(sk,owners,sites).solve(p,init,root,cfg['ik'],
        lambda n:progress(folder/'progress.json',{'state':'solving','frames_completed':n,'frames':len(p),'elapsed_s':time.monotonic()-started}))
    angles=euler(sk,local)
    progress(folder/'progress.json',{'state':'OSIM_export_readback','frames':len(p),'elapsed_s':time.monotonic()-started})
    native=NativeOSIM(read(cal['actor_receipt']));transforms=native.evaluate(angles,root)
    native_points=transforms[...,:3,3][:,owners]+np.einsum('tmij,mj->tmi',transforms[...,:3,:3][:,owners],sites)
    world,origins=forward(sk,local,root)
    p_gap=float(np.max(np.linalg.norm(native_points-pred,axis=-1)))
    r_gap=float(np.max(np.abs(transforms[...,:3,:3]-world)))
    if p_gap>cfg['numerical_FK_bound_m'] or r_gap>cfg['numerical_rotation_matrix_bound']:
        raise ValueError('Shared fixed-tree solver and serialized native OSIM FK disagree')
    error=np.linalg.norm(native_points-p,axis=-1)
    features,rom=rom_report(sk,transforms,rom_contract)
    rom_ref=write_new(folder/'ROM.json',rom)
    np.savez_compressed(folder/'states.npz',time=t,marker_names=names,marker_residual_m=error,
        native_FK_positions_m=native_points,rotations_rad=angles,root_translation_m=root,
        solver_status=status,solver_iterations=iterations,initial_missing_frame_mask=missing,
        feature_names=list(features),anatomical_features_deg=np.stack(list(features.values()),1))
    solver=write_new(folder/'solver.json',{'algorithm':'whole-tree CPU SO(3) damped Gauss-Newton',
        'frozen_geometry':cal['model'],'configuration':cfg['ik'],
        'status_codes':{'1':'gradient','2':'relative_cost','3':'step','0':'budget_exhausted','-1':'no_observations'},
        'converged_is_accuracy_or_ROM_pass':False,
        'frames':[{'status':'converged' if s>0 else 'numerical_budget_exhausted' if s==0 else 'no_observations',
                   'code':int(s),'iterations':int(i)} for s,i in zip(status,iterations)]})
    groups={b:[j for j,n in enumerate(names) if cfg['markers'][n]['body']==b] for b in sk.names}
    pairs={}
    for js in groups.values():
        for a,j in enumerate(js):
            for k in js[a+1:]:
                v=np.linalg.norm(p[:,j]-p[:,k],axis=-1);v=v[np.isfinite(v)]
                pairs[names[j]+'/'+names[k]]={'n':len(v),'median_m':float(np.median(v)) if len(v) else None,
                    'within_motion_absolute_deviation':distribution(np.abs(v-np.median(v))) if len(v) else distribution([])}
    aux=[raw_names.index(n) for n in cfg['auxiliary_markers']]
    legal={'numeric_finite':bool(np.isfinite(angles).all()),'numerical_failure_frames':int(np.sum(status<=0)),
        'native_OSIM_marker_FK_max_m':p_gap,'native_OSIM_rotation_matrix_max':r_gap,
        'nonroot_translations':0,'couplers':0,'physiological_ROM':rom_ref,'full_ROM_qualified':False}
    result={'member':row['member'],'role':row['role'],'frames':len(p),'raw_source':row['result'],'model':cal['model'],
        'solver':'global_articulated_OSIM_IK','solver_receipt':solver,'model_family':cfg['model_family'],
        'all_frame_original_reliable_reconstruction':distribution(error),
        'regions':{b:distribution(error[:,js]) for b,js in groups.items()},
        'markers':{n:distribution(error[:,j]) for j,n in enumerate(names)},'point_distance_variation':pairs,
        'counts':{'raw_43_samples':int(reasons.size),'raw_43_reliable_samples':int((reasons==0).sum()),
            'original_samples':int(reasons[:,order].size),'original_reliable_samples':int((reasons[:,order]==0).sum()),
            'original_bad_or_missing_samples':int((reasons[:,order]!=0).sum()),'repaired_samples_used':0,
            'auxiliary_samples':int(reasons[:,aux].size),'auxiliary_reliable_samples':int((reasons[:,aux]==0).sum()),
            'finite_reconstruction_samples':int(np.isfinite(error).sum())},'original_quality_counts':record['counts'],
        'coordinate_checks':legal,'states':asset(folder/'states.npz'),'elapsed_s':time.monotonic()-started,
        'engineering_acceptance':'pending_user_confirmation_after_distributions','A_qualified':False,
        'cross_action_reference':'Raw reliable noncalibration markers; IK reconstruction, not independent joint pose truth'}
    if result['counts']['finite_reconstruction_samples']!=result['counts']['original_reliable_samples']:
        raise ValueError('Original reliable observations were lost during reconstruction')
    verify_asset(cal['model']);verify_asset(calibration)
    return write_new(folder/'result.json',result)


def run(config, output, root):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());output.mkdir(parents=True,exist_ok=False)
    if cfg['actor_scope']!=['andy/2274'] or cfg['model_family']!='andy_PiG_tracking_17':
        raise ValueError('This review authorizes only the original complete 2274 actor')
    paths=[config,root/'python/scripts/osim_optical_pig.py',root/'python/scripts/osim_alignment.py']
    paths += [root/'utils/motiogen/evalkit/alignment'/n for n in
        ('optical_pig.py','pig_tracking.py','fixed_tree_ik.py','articulated.py','optical_articulated.py',
         'optical_articulated_model.py','optical_sources.py','optical_pipeline.py','object_registry.py','artifacts.py','transforms.py')]
    paths += [root/'utils/motiogen/evalkit/rom'/n for n in ('geometry.py','sets.py')]
    identities=[asset(p) for p in paths]
    identities += [asset(root/cfg[k]) for k in ('policy','quality_index','participant_table','ROM_contract')]
    rom=read(asset(root/cfg['ROM_contract']));identities.append({'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']})
    quality=read(asset(root/cfg['quality_index']));actor_refs=[r['result'] for r in quality['actors'] if r['actor_id'] in cfg['actor_scope']]
    if len(actor_refs)!=1:raise ValueError('Missing original actor')
    actor=read(actor_refs[0]);identities+=actor_refs
    if len(actor['records'])!=15:raise ValueError('Complete original actor records required')
    for row in actor['records']:
        r=read(row['result']);identities += [row['result'],r['decoded'],r['quality']]
    for ref in identities:verify_asset(ref)
    for path in paths:
        target=output/'implementation'/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    env=environment();registration=write_new(output/'registration.json',{'config':cfg,'identities':identities,
        'environment':env,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'actor_ids':cfg['actor_scope'],'original_roster_actors':13,'original_roster_motions':195,
        'input_scope':'Only complete original 2274: two calibration and thirteen noncalibration records',
        'historical_exposure':'Development-exposed motions, held out from this calibration only; not blind',
        'uses_IMU':False,'K_used':False,'A_qualified':False})
    with open(cfg['participant_table']) as f:table={r['ID']:r for r in csv.DictReader(f)}
    started=time.monotonic();folder=output/'andy_2274';folder.mkdir()
    try:
        calibration=calibrate(actor,cfg,table['2274'],folder/'calibration')
        records=[]
        with ProcessPoolExecutor(max_workers=cfg['validation_workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(evaluate_record,row,calibration,cfg,folder/f'record_{i:02d}',rom):row for i,row in enumerate(actor['records'])}
            while pending:
                ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in ready:
                    row=pending.pop(future)
                    try:ref=future.result()
                    except BaseException:
                        for f in pending:f.cancel()
                        for worker in list(pool._processes.values()):worker.terminate()
                        raise
                    records.append({'member':row['member'],'role':row['role'],'result':ref})
                progress(output/'progress.json',{'state':'running','actor':'andy/2274','completed_records':len(records),
                    'actor_records':15,'elapsed_s':time.monotonic()-started,'actor_model':read(calibration)['model']})
        result=write_new(folder/'result.json',{'natural_actor_id':'andy/2274','modality':'optical',
            'pose_solver':'global_articulated_OSIM_IK','model_family':cfg['model_family'],'calibration':calibration,
            'model':read(calibration)['model'],'records':sorted(records,key=lambda r:r['member']),
            'uses_IMU':False,'A_qualified':False})
        for ref in identities:verify_asset(ref)
        if environment()!=env:raise ValueError('Registered environment changed during run')
        write_new(output/'index.json',{'registration':registration,'actors':[{'actor_id':'andy/2274','result':result}],
            'A_qualified':False,'K_allowed':False})
        progress(output/'progress.json',{'state':'completed','actors':1,'elapsed_s':time.monotonic()-started})
    except BaseException as exc:
        progress(output/'progress.json',{'state':'failed','error':repr(exc),'elapsed_s':time.monotonic()-started})
        raise
