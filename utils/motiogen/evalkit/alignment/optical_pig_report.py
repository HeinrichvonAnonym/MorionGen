"""Publish fixed PiG diagnostics and a strict, common-42-marker legacy comparison."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read
from .optical_articulated import distribution
from .optical_sources import load_reliable_original


def pair_distance_lower_bound(points, sites):
    """Per frame, a lower bound on maximum point error for this fixed body.

    Triangle inequality: |observed pair distance - fixed distance| / 2.
    This is not a sensor-noise estimate or a decomposition of quantiles.
    """
    values=[]
    for j in range(len(sites)):
        for k in range(j+1,len(sites)):
            values.append(np.abs(np.linalg.norm(points[:,j]-points[:,k],axis=-1)-np.linalg.norm(sites[j]-sites[k]))/2)
    if not values:return np.full(len(points),np.nan)
    a=np.stack(values,1);result=np.max(np.where(np.isfinite(a),a,-np.inf),axis=1)
    return np.where(np.isfinite(result),result,np.nan)


def paired_errors(current, previous, names):
    for key in ('member','role','raw_source','frames'):
        if current[key]!=previous[key]:raise ValueError('Paired comparison source/role/frame identity differs: '+key)
    for r in (current,previous):verify_asset(r['states'])
    arrays=[];clock=None
    for row in (current,previous):
        with np.load(row['states']['path']) as z:
            fields=z['marker_names'].tolist()
            if len(set(fields))!=len(fields) or not set(names)<=set(fields):
                raise ValueError('Common marker fields missing or ambiguous')
            t=z['time']
            if clock is not None and not np.array_equal(clock,t):raise ValueError('Paired raw clocks differ')
            clock=t.copy();arrays.append(z['marker_residual_m'][:,[fields.index(n) for n in names]])
    if not np.array_equal(np.isfinite(arrays[0]),np.isfinite(arrays[1])):
        raise ValueError('Common original reliable observation masks differ')
    return arrays


def audit_model(cal, cfg):
    verify_asset(cal['model']);tree=ET.parse(cal['model']['path'])
    bodies=[e.attrib['name'] for e in tree.findall('./Model/BodySet/objects/Body')]
    coords=tree.findall('.//Coordinate');joints=tree.findall('.//CustomJoint')
    constraints=tree.find('./Model/ConstraintSet/objects');forces=tree.find('./Model/ForceSet/objects')
    marker_names=[e.attrib['name'] for e in tree.findall('./Model/MarkerSet/objects/Marker')]
    expected=[s['body']+'__'+n for n,s in cfg['markers'].items()]
    if (bodies!=cfg['names'] or len(coords)!=54 or len(joints)!=17 or (constraints is not None and len(constraints)!=0)
            or (forces is not None and len(forces)!=0) or set(marker_names)!=set(expected)):
        raise ValueError('Published OSIM structure differs from approved pure tracking tree')
    return {'model':cal['model'],'bodies':bodies,'body_count':17,'coordinate_count':54,
            'custom_joint_count':17,'constraint_count':0,'force_count':0,'marker_count':42,
            'stored_coordinates_are_independently_observed_dofs':False}


def publish(run, output):
    index_ref=asset(run/'index.json');index=read(index_ref);reg=read(index['registration']);cfg=reg['config']
    if reg['actor_ids']!=['andy/2274']:raise ValueError('Only the reviewed actor can be published')
    if read(asset(run/'progress.json'))['state']!='completed':raise ValueError('Incomplete run')
    for ref in reg['identities']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);folder=output/'andy_2274'
    result=read(index['actors'][0]['result']);cal=read(result['calibration'])
    if (cal['model_family']!=cfg['model_family'] or result['model']!=cal['model']
            or result['natural_actor_id']!='andy/2274' or cal['uses_IMU'] is not False):
        raise ValueError('Actor/model/modality identity differs')
    model_audit=write_new(folder/'model_audit.json',audit_model(cal,cfg))
    quality=read(asset(cfg['quality_index']))
    original=read(next(a['result'] for a in quality['actors'] if a['actor_id']=='andy/2274'))
    expected={r['member']:r for r in original['records']}
    if len(result['records'])!=15 or {r['member'] for r in result['records']}!=set(expected):
        raise ValueError('Incomplete original motion denominator')
    oldrun=Path(cfg['old_comparison_run']);oldindex=read(asset(oldrun/'index.json'))
    oldactor=read(oldindex['actors'][0]['result'])
    if oldactor['natural_actor_id']!='andy/2274':raise ValueError('Wrong legacy actor')
    oldrecords={r['member']:read(r['result']) for r in oldactor['records']}
    names=list(cfg['markers']);all_errors=[];old_errors=[];success=[];oldsuccess=[];records=[];pair_rows={};counts={};quality_counts={}
    rom_counts={};maxp=0.;maxr=0.;distance_floor={b:[] for b in cfg['names']}
    for row in result['records']:
        current=read(row['result']);old=oldrecords[current['member']]
        if current['raw_source']!=expected[row['member']]['result'] or current['model']!=cal['model']:
            raise ValueError('Frozen source or actor changed per motion')
        new,legacy=paired_errors(current,old,names)
        with np.load(current['states']['path']) as z:mask=z['solver_status']>0
        oldsolver=read(asset(Path(old['states']['path']).parent/'solver.json'))
        oldmask=np.array([r['status']=='converged' for r in oldsolver['frames']])
        if len(oldmask)!=len(mask):raise ValueError('Legacy solver frame denominator differs')
        records.append({'member':row['member'],'role':row['role'],'frames':len(mask),
            'whole_body':distribution(new),'previous_common_42':distribution(legacy),
            'regions':current['regions'],'coordinate_checks':current['coordinate_checks'],
            'elapsed_s':current['elapsed_s'],'evidence':row['result']})
        if row['role']=='calibration':continue
        all_errors.append(new);old_errors.append(legacy);success.append(mask);oldsuccess.append(oldmask)
        _,raw_points,_,raw_names,_,_=load_reliable_original({'result':current['raw_source']})
        for b in cfg['names']:
            fields=[n for n in names if cfg['markers'][n]['body']==b]
            floor=pair_distance_lower_bound(raw_points[:,[raw_names.index(n) for n in fields]],
                np.array([cal['local_sites_m'][n] for n in fields]))
            distance_floor[b].append(floor)
        records[-1]['fixed_site_distance_lower_bound']={b:distribution(v[-1]) for b,v in distance_floor.items()}
        for k,v in current['counts'].items():counts[k]=counts.get(k,0)+v
        for k,v in current['original_quality_counts'].items():
            if isinstance(v,(int,float)):quality_counts[k]=quality_counts.get(k,0)+v
        for pair,value in current['point_distance_variation'].items():pair_rows.setdefault(pair,[]).append(value)
        check=current['coordinate_checks'];maxp=max(maxp,check['native_OSIM_marker_FK_max_m']);maxr=max(maxr,check['native_OSIM_rotation_matrix_max'])
        rom=read(check['physiological_ROM'])
        for f,v in rom['features'].items():
            target=rom_counts.setdefault(f,{'frames':0,'outside_set_frames':0,'twist_undefined_frames':0})
            for k in target:target[k]+=v[k]
    new,old=np.concatenate(all_errors),np.concatenate(old_errors)
    ok,oldok=np.concatenate(success),np.concatenate(oldsuccess)
    if len(all_errors)!=13 or counts['finite_reconstruction_samples']!=int(np.isfinite(new).sum()):
        raise ValueError('Validation denominator mismatch')
    regions={};old_regions={};obs=cal['body_observability']
    for b in cfg['names']:
        js=[j for j,n in enumerate(names) if cfg['markers'][n]['body']==b]
        regions[b]={'all_original_reliable_reconstructions':distribution(new[:,js]),
            'converged_frames_only':distribution(new[ok][:,js]),
            'worst_motion_p95_m':max(r['regions'][b]['p95_m'] for r in records if r['role']!='calibration' and r['regions'][b]['p95_m'] is not None)}
        frame_max=np.max(np.where(np.isfinite(new[:,js]),new[:,js],-np.inf),axis=1)
        regions[b]['frame_maximum_point_error']=distribution(np.where(np.isfinite(frame_max),frame_max,np.nan))
        regions[b]['fixed_site_pair_distance_lower_bound_on_frame_max_error']=distribution(np.concatenate(distance_floor[b]))
        regions[b]['distance_bound_interpretation']='Fixed-body triangle-inequality lower bound only; no sensor-noise attribution, no quantile subtraction, no masking or acceptance change'
        old_regions[b]=distribution(old[:,js])
        available=np.isfinite(new[:,js]).sum(1)
        obs[b]['actual_reliable_marker_count_histogram']={str(k):int(np.sum(available==k)) for k in range(len(js)+1)}
    pairs={}
    for pair,rows in pair_rows.items():
        med=[v['median_m'] for v in rows if v['median_m'] is not None]
        dev=[v['within_motion_absolute_deviation']['p95_m'] for v in rows if v['within_motion_absolute_deviation']['p95_m'] is not None]
        pairs[pair]={'motion_median_range_m':[min(med),max(med)] if med else None,
            'worst_motion_absolute_deviation_p95_m':max(dev,default=None),
            'interpretation':'STA/placement/measurement variation together; not an isolated sensor uncertainty bound'}
    mapping=write_new(folder/'mapping.json',{'schema':'optical-PiG-tracking-mapping-v1','natural_actor_id':'andy/2274',
        'modality':'optical','model_family':cfg['model_family'],'model':cal['model'],'calibration':result['calibration'],
        'model_audit':model_audit,'geometry':cal['geometry'],'fixed_local_sites_m':cal['local_sites_m'],
        'fixed_body_attachments':cfg['markers'],'auxiliary_markers':cfg['auxiliary_markers'],
        'world_basis':cfg['source_to_OSIM_world'],'clock':'Unchanged original optical timestamps; no IMU resampling',
        'body_observability':obs,'pose_solver':'global_articulated_OSIM_IK','solver_registration':index['registration'],
        'public_ROM_bindings':cal['public_ROM_bindings'],'parameter_provenance':cal['parameter_provenance'],
        'uses_IMU':False,'per_motion_geometry_update':False,'repaired_samples_in_fit_or_acceptance':False,
        'fit_uses_validation':False,'historical_exposure':reg['historical_exposure'],
        'clinical_PiG_angles_implemented':False,'A_qualified':False,'K_allowed':False,
        'engineering_threshold_status':'pending_user_confirmation_after_distributions'})
    timing=read(asset(run/'progress.json'));oldtiming=read(asset(oldrun/'progress.json'))
    comparison=write_new(folder/'common_42_comparison.json',{
        'new_run':index_ref,'previous_run':asset(oldrun/'index.json'),'common_markers':names,
        'paired_motion_count':13,'paired_frame_count':len(new),'original_reliable_marker_count':int(np.isfinite(new).sum()),
        'comparison_scope':'Same raw records, clocks, reliability masks and 42 fields; all frames including numerical failures',
        'old_original_43_reports_unchanged':True,'per_region_previous_regrouped_to_current_owners':old_regions,
        'previous':{'whole_body':distribution(old),'converged_only':distribution(old[oldok]),
            'converged_frames':int(oldok.sum()),'numerical_failure_frames':int((~oldok).sum()),'total_elapsed_s':oldtiming['elapsed_s']},
        'current':{'whole_body':distribution(new),'converged_only':distribution(new[ok]),
            'converged_frames':int(ok.sum()),'numerical_failure_frames':int((~ok).sum()),'total_elapsed_s':timing['elapsed_s']},
        'timing_scope':'Complete calibration plus 15 records, four CPU workers, registered one-thread numerical libraries; current includes all-frame shared/native FK readback',
        'solver_comparability':'Same 60-iteration budget and 1e-6 numerical tolerance scale; optimizer and degrees of freedom changed as approved, so convergence is not an accuracy qualification',
        'calibration_stability':{'current_stable':cal['geometry_stable'],'current_iterations':len(cal['calibration_history']),
            'current_last_update':cal['calibration_history'][-1]},'A_qualified':False})
    summary={'actor_id':'andy/2274','natural_actor_id':'andy/2274','modality':'optical','model_family':cfg['model_family'],
        'model':cal['model'],'mapping':mapping,'pose_solver':'global_articulated_OSIM_IK',
        'original_records':15,'validation_records':13,'validation_frames':len(new),
        'raw_marker_denominator':counts['original_samples'],'raw_43_marker_denominator':counts['raw_43_samples'],
        'reliable_marker_denominator':int(np.isfinite(new).sum()),'numerical_converged_frames':int(ok.sum()),
        'validation_quality_counts':quality_counts,'observation_counts':counts,
        'whole_body':distribution(new),'whole_body_converged_only':distribution(new[ok]),
        'regions':regions,'raw_point_distance_variation':pairs,'records':records,'body_observability':obs,
        'model_audit':model_audit,'common_42_comparison':comparison,'geometry_stable':cal['geometry_stable'],
        'shared_OSIM_FK_max_m':maxp,'shared_OSIM_rotation_matrix_max':maxr,
        'ROM_feature_counts':rom_counts,'full_ROM_qualified':False,
        'uses_IMU':False,'A_qualified':False,'K_allowed':False,
        'engineering_threshold_status':'pending_user_confirmation_after_distributions'}
    report=write_new(folder/'summary.json',summary)
    candidate=write_new(folder/'candidate.json',{**result,'mapping':mapping,'report':report,'A_qualified':False})
    return write_new(output/'index.json',{'schema':'optical-articulated-published-v1','run_index':index_ref,
        'implementation':[asset(__file__)],'actors':[{'actor_id':'andy/2274','result':candidate}],
        'reports':[report],'A_qualified':False,'K_allowed':False})
