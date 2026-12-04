"""Fixed optical-only OSIM candidates and independent withheld-point checks.

The articulated model is a source-derived representation candidate. Auxiliary
optical frames identify calibration coordinates only; they are neither physical
joint truth nor independent validation. Empirical checks use original withheld
optical points, separately from native OpenSim implementation probes.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import json
import multiprocessing
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .artifacts import asset,verify_asset,write_new
from .articulated import compile_osim,NativeOSIM
from .joint_calibration import joint_centres
from .marker_clusters import direct_frames
from .observation_mapping import rebase_joint_tree,observe_points
from .optical_pipeline import progress,read
from .transforms import inverse,numerical_precision


def load(row):
    from .optical_sources import load_reliable_original
    return load_reliable_original(row)


def auxiliary_frames(points,names,cfg):
    frames={}
    for body,support in cfg['auxiliary_calibration_frames'].items():
        frames[body]=direct_frames(points,[names.index(n) for n in support])[0]
    update_gauges(frames,points,names,cfg['unobserved_frame_gauges'])
    return frames


def update_gauges(frames,points,names,gauges):
    for body,spec in gauges.items():
        parent=spec if isinstance(spec,str) else spec['orientation_from']
        frames[body]=frames[parent].copy()
        if isinstance(spec,dict):frames[body][:,:3,3]=points[:,names.index(spec['origin_marker'])]


def part_status(checks,rotations):
    required=[v for v in rotations.values() if v.get('acceptance_reference',True)]
    if any(v['status']=='failed' for v in checks.values()) or any(v['status']=='failed' for v in required):return 'failed'
    independent=any(not v['used_for_placement'] for v in checks.values())
    if independent and all(v['status']=='passed' for v in checks.values()) and all(v['status']=='passed' for v in required):
        return 'passed_on_observed_pose_groups'
    return 'insufficient_independent_validation'


def equal_action_local(records,body,markers):
    means=[];counts=[]
    for record,p,t,names,raw,reasons,frames in records:
        f=frames[body];columns=[names.index(n) for n in markers]
        local=np.einsum('tji,tkj->tki',f[:,:3,:3],p[:,columns]-f[:,None,:3,3])
        count=np.isfinite(local).all(-1).sum(0);mean=np.full((len(markers),3),np.nan)
        for i in range(len(markers)):
            good=np.isfinite(local[:,i]).all(-1)
            if good.any():mean[i]=local[good,i].mean(0)
        means.append(mean);counts.append(count.tolist())
    means=np.asarray(means);available=np.isfinite(means).all(-1).sum(0)
    local=np.nansum(means,axis=0)/np.maximum(available,1)[:,None];local[available==0]=np.nan
    return local,{'original_reliable_samples_per_action':counts,'available_calibration_actions_per_marker':available.tolist(),
        'weighting':'Equal contributing action means for each marker; unavailable actions remain explicit',
        'unidentified_markers':[n for n,c in zip(markers,available) if c==0]}


def freeze_actor(actor,cfg,output):
    calibrations=[r for r in actor['records'] if r['role']=='calibration']
    if len(calibrations)<2:raise ValueError('Multiple registered optical calibration actions required')
    records=[]
    for row in calibrations:
        value=load(row)
        if value[0]['actor_id']!=actor['natural_actor_id']:raise ValueError('Calibration belongs to another natural actor')
        records.append((*value,auxiliary_frames(value[1],value[3],cfg)))
    refinements={};refined_local={}
    if cfg.get('calibration_algorithm')=='generalized_procrustes':
        from .optical_rigid import shared_shape,calibration_placements
        for body,support_names in cfg['frame_supports'].items():
            markers=cfg['groups'][body];initial,evidence=equal_action_local(records,body,markers)
            if not np.isfinite(initial).all():continue
            support=[markers.index(n) for n in support_names]
            points=[p[:,[names.index(n) for n in markers]] for record,p,t,names,raw,reasons,frames in records]
            local,evidence=shared_shape(points,initial,support,**cfg['shape_optimization'])
            refined_local[body]=local;refinements[body]=evidence
            for value,record in zip(points,records):record[-1][body]=calibration_placements(value,local)
        for record in records:
            update_gauges(record[-1],record[1],record[3],cfg['unobserved_frame_gauges'])
    body_names=list(cfg['parents']);parents=[-1 if p is None else body_names.index(p) for p in cfg['parents'].values()]
    definition={'tree':{'root':0,'names':body_names,'parents':parents},'segments':[]};shapes={};failures={}
    for body in body_names:
        markers=cfg['groups'].get(body,[])
        if markers:
            local,evidence=equal_action_local(records,body,markers)
            if body in refined_local:local=refined_local[body]
            if not np.isfinite(local).all():failures[body]=evidence
            shapes[body]={'names':markers,'local_m':[v.tolist() if np.isfinite(v).all() else None for v in local],
                          'calibration_evidence':evidence}
        else:local=np.empty((0,3))
        definition['segments'].append({'name':body,'points':{n:{'pos_b_m':v.tolist()} for n,v in zip(markers,local)}})
    a=np.zeros((len(body_names),3));b=a.copy();joints={};precision=numerical_precision(**cfg['numerical_budget'])
    for i,parent in enumerate(parents):
        if parent<0:continue
        pp=[];cc=[];ids=[]
        for record,p,t,names,raw,reasons,frames in records:
            pf=frames[body_names[parent]];cf=frames[body_names[i]]
            valid=np.isfinite(pf).all((1,2))&np.isfinite(cf).all((1,2))
            pp.append(pf[valid]);cc.append(cf[valid]);ids.extend([record['member']]*int(valid.sum()))
        if len(ids)<3:
            failures['joint/'+body_names[i]]={'reason':'insufficient_original_reliable_calibration_frames'};continue
        fitted=joint_centres(np.concatenate(pp),np.concatenate(cc),precision,ids)
        a[i],b[i]=np.asarray(fitted['least_norm_representative']).reshape(2,3)
        fitted['interpretation']='Fixed auxiliary optical-frame connection; unresolved directions use the reported least-norm gauge, not anatomical truth'
        joints[body_names[i]]=fitted
    freeze={'natural_actor_id':actor['natural_actor_id'],'modality':'optical','calibration_sources':[r['result'] for r in calibrations],
        'shapes':shapes,'joints':joints,'parent_local_centres_m':a.tolist(),'child_local_centres_m':b.tolist(),
        'failures':failures,'shape_refinement':refinements,'uses_IMU':False,'K_used':False,'repaired_samples_used':False,
        'source_origins_assumed_joint_centres':False,'auxiliary_pose_is_independent_reference':False,
        'unobserved_frame_gauges':cfg['unobserved_frame_gauges'],'geometry_5mm_rule':
        'No repeated source skeleton declarations are present in raw optical CSV. Marker spread is not actor-size disagreement.'}
    freeze_ref=write_new(output/'calibration.json',freeze)
    if failures:return {'calibration':freeze_ref,'failures':failures,'model':None,'mapping':None}
    skeleton,mappings,landmarks=rebase_joint_tree(definition,a,b)
    # All original marker points are stored in OSIM under the same fixed change
    # of local coordinates as each body. No per-motion local point is written.
    landmarks={body:{'optical_'+name:value for name,value in sites.items()} for body,sites in landmarks.items()}
    actor_id=actor['natural_actor_id']+'/optical'
    model=compile_osim(skeleton,output/'actor.osim',actor_id=actor_id,
        geometry_evidence={'status':'calibrated_optical_candidate','reference_origin':'registered_raw_reliable_optical_calibration',
                           'calibration':freeze_ref},diagnostic_candidate=True,world_up=cfg['world_up'],landmarks=landmarks)
    mapping={'natural_actor_id':actor['natural_actor_id'],'actor_id':actor_id,'modality':'optical','model':model['model'],
        'calibration':freeze_ref,'uses_IMU':False,'fit_uses_validation':False,'K_used':False,
        'local_sites_m':{},'attachments':{},'groups':cfg['groups'],'supports':cfg['frame_supports'],
        'source_to_OSIM_body':{n:mappings[i].tolist() for i,n in enumerate(body_names)},
        'unproven':['absolute_anatomy','absolute_sensor_accuracy','physiological_ROM_coordinate_binding','K','X','KX','load'],
        'observation_semantics':'Body-frame observations and fixed local points, not assumed realizable kinematic states',
        'geometry_qualified':False,'A_qualified':False}
    mapping['placement']=cfg.get('placement','direct_triad')
    for body,sites in landmarks.items():
        for name,value in sites.items():
            marker=name.removeprefix('optical_');mapping['local_sites_m'][marker]=value;mapping['attachments'][marker]={'body':body}
    # Pose groups are frozen from calibration source-frame tilt, not selected by
    # validation residual. Degenerate calibration coverage is reported as such.
    mapping['pose_groups']={}
    for body in cfg['frame_supports']:
        per_action=[]
        for record,p,t,names,raw,reasons,frames in records:
            source_frame,valid=direct_frames(p,[names.index(n) for n in cfg['frame_supports'][body]])
            normal=source_frame[:,:3,2];good=np.isfinite(normal).all(-1)
            if good.any():per_action.append(np.quantile(np.arccos(np.clip(normal[good,2],-1,1)),[1/3,2/3]))
        bounds=np.mean(per_action,axis=0) if per_action else np.array([np.nan,np.nan])
        mapping['pose_groups'][body]={'source_quantity':'surface-normal angle to declared world Z',
            'boundaries_rad':bounds.tolist(),'origin':'equal-action calibration tertile boundaries',
            'independent_anatomical_pose_labels':False}
    mapping['complementary_references']={}
    if cfg.get('complementary_reference_rule')=='calibration_conditioning':
        from .optical_rigid import complementary_reference
        for body,support_names in cfg['frame_supports'].items():
            markers=cfg['groups'][body];local=np.asarray([mapping['local_sites_m'][n] for n in markers]);support=[markers.index(n) for n in support_names]
            mapping['complementary_references'][body]={markers[held]:complementary_reference(local,support,held)
                for held in range(len(markers)) if held not in support}
    mapping_ref=write_new(output/'mapping.json',mapping)
    bundle=write_new(output/'observation_bundle.json',{'actor_id':actor_id,'natural_actor_id':actor['natural_actor_id'],
        'modality':'optical','model':model['model'],'optical_mapping':mapping_ref,'uses_IMU':False,
        'scope':'Independent optical local sites; no shared inertial pose or geometry'})
    return {'model':model['model'],'mapping':mapping_ref,'observation_bundle':bundle,
            'receipt':asset(output/'actor.actor.json'),'calibration':freeze_ref,'failures':{}}


def make_adapter(candidate,cfg):
    from .optical_observations import OpticalObservationMap
    mapping=read(candidate['mapping'])
    return OpticalObservationMap(mapping['actor_id'],candidate['model'],candidate['mapping'],
                                 cfg['frame_supports'],candidate['observation_bundle'])


def distribution(values,valid=None):
    v=np.asarray(values,float);keep=np.isfinite(v)
    if valid is not None:keep&=valid
    ids=np.flatnonzero(keep);values=v[keep]
    return {'valid_frames':int(len(ids)),'original_frames':len(v),'probabilities':[0.,.5,.95,.99,1.],
        'quantiles':np.quantile(values,[0.,.5,.95,.99,1.]).tolist() if len(ids) else None,
        'maximum_frame':int(ids[np.argmax(values)]) if len(ids) else None}


def check_distribution(values,valid,bound,groups,pose_reference_valid=None):
    result=distribution(values,valid);result['by_pose_group']={}
    reference=np.ones(len(groups),bool) if pose_reference_valid is None else np.asarray(pose_reference_valid,bool)
    for group in range(3):
        row=distribution(values,valid&(groups==group));q=row['quantiles']
        row['source_pose_frames']=int((reference&(groups==group)).sum())
        row['status']=('not_observed_in_motion' if row['source_pose_frames']==0 else
                       'insufficient_observations' if q is None else 'passed' if q[2]<=bound else 'failed')
        result['by_pose_group'][str(group)]=row
    result['bound']=bound
    if result['quantiles'] is None:result['status']='insufficient_observations'
    elif result['quantiles'][2]>bound or any(v['status']=='failed' for v in result['by_pose_group'].values()):result['status']='failed'
    elif any(v['status']=='insufficient_observations' for v in result['by_pose_group'].values()):result['status']='insufficient_pose_coverage'
    else:result['status']='passed'
    return result


def evaluate_record(row,mapping,cfg,adapter):
    record,p,t,names,raw,reasons=load(row);results={}
    if record['actor_id']!=mapping['natural_actor_id']:raise ValueError('Validation belongs to another natural actor')
    transported=adapter.transport(p,names,t)
    for body,markers in cfg['groups'].items():
        columns=[names.index(n) for n in markers];observed=p[:,columns]
        local=np.asarray([mapping['local_sites_m'][n] for n in markers]);support_names=cfg['frame_supports'].get(body)
        base={'markers':markers,'original_frames':len(p),'original_marker_samples':len(p)*len(markers),
            'reliable_original_marker_samples':int(np.isfinite(observed).all(-1).sum()),
            'repaired_samples_in_acceptance':0,'fixed_parameters_changed':False,'withheld_points_used_for_pose':False}
        if support_names is None:
            base.update(status='insufficient_independent_validation',full_rotation_produced=False,
                        capability='direction_and_points' if len(markers)==2 else 'point_only')
            if len(markers)==2:
                length=np.linalg.norm(local[1]-local[0]);d=np.linalg.norm(observed[:,1]-observed[:,0],axis=-1)
                base['pair_length_consistency']=distribution(abs(d-length));base['frozen_pair_length_m']=float(length)
                base['pair_consistency_is_independent_pose_validation']=False
            results[body]=base;continue
        support=[markers.index(n) for n in support_names]
        source,valid=direct_frames(observed,support);frozen,identified=direct_frames(local[None],support)
        if not identified[0]:raise ValueError('Frozen support frame is unidentifiable')
        body_frame=transported['body_frames'][body];prediction=observe_points(body_frame,local)
        error=np.linalg.norm(prediction-observed,axis=-1)
        tilt=np.arccos(np.clip(source[:,2,2],-1,1));groups=np.digitize(tilt,mapping['pose_groups'][body]['boundaries_rad'])
        withheld=[i for i in range(len(markers)) if i not in support];checks={}
        for i,name in enumerate(markers):
            good=valid&np.isfinite(observed[:,i]).all(-1)
            checks[name]={'used_for_placement':i in support,
                **check_distribution(error[:,i],good,cfg['position_p95_m'],groups,valid)}
        rotations={}
        # Every complementary triad is a required diagnostic, never a pool from
        # which the most favourable reference or output frame is selected.
        for held in withheld:
            for replace in range(3):
                alternative=support.copy();alternative[replace]=held
                other,other_valid=direct_frames(observed,alternative);other_local,ok=direct_frames(local[None],alternative)
                key='replace_'+support_names[replace]+'_with_'+markers[held]
                selected=mapping.get('complementary_references',{}).get(body,{}).get(markers[held])
                acceptance_reference=not selected or selected['selected_replace_index']==replace
                if not ok[0]:rotations[key]={'status':'unidentifiable_complementary_frame','acceptance_reference':acceptance_reference};continue
                if mapping.get('placement')=='rigid_least_squares':
                    from .optical_rigid import support_placement
                    other_body=support_placement(observed,local,alternative)
                else:other_body=other@inverse(other_local[0])
                good=valid&other_valid
                e=np.full(len(p),np.nan)
                relative=body_frame[good,:3,:3].swapaxes(-1,-2)@other_body[good,:3,:3]
                if good.any():e[good]=np.rad2deg(Rotation.from_matrix(relative).magnitude())
                rotations[key]=check_distribution(e,good,cfg['rotation_p95_deg'],groups,valid)
                rotations[key]['shared_support_points']=[markers[i] for i in support if i in alternative]
                rotations[key]['independent_new_validation_point']=markers[held]
                rotations[key]['acceptance_reference']=acceptance_reference
        base.update(capability='surface_frame_and_points',full_rotation_produced=True,point_checks=checks,
            complementary_frame_checks=rotations,status=part_status(checks,rotations),
            rotation_reference_scope='Complementary triads include independent withheld point but share two source points; no independent sensor or anatomical frame')
        results[body]=base
    return {'actor_id':record['actor_id'],'natural_actor_id':record['actor_id'],'member':record['member'],'role':record['role'],
        'modality':'optical','frames':len(p),'source':row['result'],'counts':record['counts'],
        'parts':results,'uses_IMU':False,'K_used':False,'A_qualified':False,
        'status':'passed_observables' if all(v['status']=='passed_on_observed_pose_groups' for v in results.values()) else 'required_evidence_incomplete_or_failed'}


def implementation_probe(candidate,cfg):
    from .probes import known_states
    receipt=read(candidate['receipt']);model=NativeOSIM(receipt);skeleton=receipt['geometry']
    probe=known_states(len(skeleton['names']),seed=cfg['probe_seed'],mixed_frames=8,perturbation_rad=.001)
    actual=model.evaluate(probe['angles_rad'],probe['root_m']);expected=np.tile(np.eye(4),(len(actual),len(model.names),1,1))
    for i,parent in enumerate(skeleton['parents']):
        if parent<0:
            expected[:,i,:3,:3]=probe['local_rotations'][:,i];expected[:,i,:3,3]=probe['root_m']
        else:
            expected[:,i,:3,:3]=expected[:,parent,:3,:3]@probe['local_rotations'][:,i]
            expected[:,i,:3,3]=expected[:,parent,:3,3]+expected[:,parent,:3,:3]@np.asarray(skeleton['offsets_m'][i])
    p=np.linalg.norm(expected[:,:,:3,3]-actual[:,:,:3,3],axis=-1)
    r=np.max(abs(expected[:,:,:3,:3]-actual[:,:,:3,:3]));precision=numerical_precision(**cfg['numerical_budget'])
    return {'frames':len(actual),'translation_max_m':float(p.max()),'rotation_matrix_max':float(r),
        'passed':bool(p.max()<=precision.translation_m and r<=precision.matrix_element),'precision':vars(precision),
        'reference':'Independent articulated composition of frozen joint offsets; identity, signed microperturbations and mixed states',
        'scope':'Numerical implementation only; not empirical cross-action mapping evidence'}


def actor_run(row,cfg,output):
    actor=read(row['result']);folder=Path(output)/actor['natural_actor_id'].replace('/','_');folder.mkdir()
    candidate=freeze_actor(actor,cfg,folder);records=[];numeric=None
    if candidate['model']:
        numeric=implementation_probe(candidate,cfg);mapping=read(candidate['mapping']);adapter=make_adapter(candidate,cfg)
        for row in actor['records']:
            value=evaluate_record(row,mapping,cfg,adapter)
            ref=write_new(folder/(Path(row['member']).stem+'.json'),value)
            records.append({'member':row['member'],'role':row['role'],'frames':row['frames'],'result':ref})
            progress(folder/'progress.json',{'records':len(records),'frames':sum(r['frames'] for r in records)})
    coverage={}
    for row in records:
        if row['role']=='calibration':continue
        for body,part in read(row['result'])['parts'].items():
            for check in part.get('point_checks',{}).values():
                if check['used_for_placement']:continue
                body_groups=coverage.setdefault(body,{str(i):{'source_pose_frames':0,'independent_validation_samples':0} for i in range(3)})
                for group,value in check['by_pose_group'].items():
                    body_groups[group]['source_pose_frames']+=value['source_pose_frames']
                    body_groups[group]['independent_validation_samples']+=value['valid_frames']
    return {'actor_id':actor['natural_actor_id'],'result':write_new(folder/'result.json',{
        'natural_actor_id':actor['natural_actor_id'],'actor_id':actor['natural_actor_id'],'modality':'optical',
        **candidate,'records':records,'original_records':len(actor['records']),'implementation_probe':numeric,
        'uses_IMU':False,'K_used':False,'A_qualified':False,'K_allowed':False,'cross_action_pose_coverage':coverage,
        'status':'optical_fixed_candidate_evaluated' if candidate['model'] else 'calibration_evidence_incomplete'})}


def run(config,output,root):
    from osim_alignment import environment
    cfg=json.loads(Path(config).read_text());index_ref=asset(root/cfg['quality_index']);index=read(index_ref);registration=read(index['registration'])
    if registration['environment']!=environment() or index['uses_IMU'] is not False:raise ValueError('Frozen optical environment required')
    if len(index['actors'])!=13 or index['original_records']!=195:raise ValueError('Full original optical roster required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    refs=[asset(config),asset(Path(__file__)),index_ref,index['registration'],registration['policy']]
    refs.extend(asset(root/'utils/motiogen/evalkit/alignment'/name) for name in
        ('articulated.py','artifacts.py','transforms.py','marker_clusters.py','observation_mapping.py','joint_calibration.py','probes.py',
         'optical_pipeline.py','optical_observations.py','declared_observations.py','optical_rigid.py'))
    refs.extend([asset(root/'python/scripts/osim_alignment.py'),asset(root/'python/scripts/osim_optical_alignment.py')])
    for actor in index['actors']:
        refs.append(actor['result']);value=read(actor['result'])
        for row in value['records']:
            refs.append(row['result']);v=read(row['result']);refs.extend([v['decoded'],v['quality'],v['detector']])
    for ref in refs:verify_asset(ref)
    snapshot=output/'implementation'
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('utils','python','config'):
            target=snapshot/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output/'registration.json',{'config':cfg,'identities':refs,'environment':environment(),
        'original_records':195,'original_actors':13,'uses_IMU':False,'independent_blind_data':False,'K_used':False})
    start=time.monotonic();done=[]
    with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(actor_run,row,cfg,output):row['actor_id'] for row in index['actors']}
        while pending:
            ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for future in ready:
                actor=pending.pop(future)
                try:done.append(future.result())
                except BaseException as exc:
                    progress(output/'progress.json',{'state':'failed','actor':actor,'error':repr(exc)})
                    for f in pending:f.cancel()
                    raise
            progress(output/'progress.json',{'state':'running','actors':len(done),'original_actors':13,'elapsed_s':time.monotonic()-start})
    for ref in refs:verify_asset(ref)
    write_new(output/'index.json',{'actors':done,'original_records':195,'uses_IMU':False,'A_qualified':False,'K_allowed':False})
    progress(output/'progress.json',{'state':'completed','actors':len(done),'original_actors':13,'elapsed_s':time.monotonic()-start})
