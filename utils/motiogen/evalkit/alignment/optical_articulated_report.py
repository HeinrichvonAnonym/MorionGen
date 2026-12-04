"""Publish frozen articulated mappings and descriptive evidence without an A grant."""
from pathlib import Path
import json
import numpy as np
from .artifacts import asset,verify_asset,write_new
from .object_registry import read
from .optical_articulated import distribution


def publish(run,output):
    run=Path(run);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[4]
    implementation=[asset(__file__),asset(root/'python/scripts/osim_optical_articulated_report.py'),
                    asset(root/'utils/motiogen/evalkit/alignment/optical_articulated.py')]
    index_ref=asset(run/'index.json');index=read(index_ref);reg=read(index['registration']);cfg=reg['config'];names=list(cfg['markers'])
    quality_refs=[r for r in reg['identities'] if Path(r['path']).as_posix().endswith('/'+cfg['quality_index']) or r['path']==cfg['quality_index']]
    if len(quality_refs)!=1:raise ValueError('Registered original optical index is ambiguous')
    quality=read(quality_refs[0]);original_actors={a['actor_id']:read(a['result']) for a in quality['actors']}
    if len(original_actors)!=13 or sum(len(a['records']) for a in original_actors.values())!=195:
        raise ValueError('Original optical denominator changed')
    rows=[];summaries=[]
    for actor in index['actors']:
        result=read(actor['result']);cal=read(result['calibration']);model=cal['model'];verify_asset(model)
        aid=result['natural_actor_id'];folder=output/aid.replace('/','_')
        if result['pose_solver']!='global_articulated_OSIM_IK' or result['uses_IMU'] is not False:
            raise ValueError('Only optical global articulated evidence can be published')
        original=original_actors[aid];expected={r['member']:r for r in original['records']}
        if len(result['records'])!=len(expected) or {r['member'] for r in result['records']}!=set(expected):
            raise ValueError('Incomplete or repeated actor motion records')
        bodies={b:[] for group in cfg['scale_groups'].values() for b in group}
        for n,s in cfg['markers'].items():bodies.setdefault(s['body'],[]).append(n)
        observable={}
        for body,markers in bodies.items():
            local=np.array([cal['local_sites_m'][n] for n in markers]);rank=int(np.linalg.matrix_rank(local-local.mean(0),tol=1e-10)) if markers else 0
            observable[body]={'marker_fields':markers,'fixed_site_rank':rank,
                'direct_observation':'none_structural_prior_only' if not markers else 'point_position' if len(markers)==1 else 'point_positions_and_line_direction' if rank<2 else 'surface_point_configuration',
                'independent_bone_axial_rotation_qualified':False,
                'IK_DOF_interpretation':'Joint chain, native couplers and calibration priors constrain unobserved components; no separate per-segment four-point gate'}
        prior={'citation':cfg['template_prior_citation'],'source_model':asset(cfg['template']),
            'composition':cfg.get('declared_prior_composition'),
            'parameter_scope':'Segment scales and marker sites are calibrated; axes, joint laws and native couplers are declared structural priors, not anatomical truth'}
        corrections=[]
        if prior['composition'] and cal['parameter_provenance']['body_axes_joint_laws_couplers']=='explicit MASI structural prior':
            corrections.append({'field':'calibration.parameter_provenance.body_axes_joint_laws_couplers',
                'reason':'Historical calibration label omitted the explicitly registered Rajagopal lower chain; frozen model/config are correct and unchanged',
                'correct_value':cfg['template_prior_citation']})
        mapping=write_new(folder/'mapping.json',{'schema':'optical-articulated-mapping-v1',
            'natural_actor_id':aid,'modality':'optical','model':model,'calibration':result['calibration'],
            'pose_solver':'global_articulated_OSIM_IK','fixed_local_sites_m':cal['local_sites_m'],
            'fixed_body_attachments':cfg['markers'],'world_basis':cfg['source_to_OSIM_world'],
            'clock':'Original optical timestamps retained per frame; no IMU clock or resampling',
            'observation_mask':'Original quality_v4 reliability mask; repaired values excluded from calibration and evaluation',
            'solver_registration':index['registration'],'body_observability':observable,
            'structural_prior':prior,'metadata_corrections':corrections,
            'runtime_input':'D reliable optical markers, original clock, fixed actor model and fixed mapping/solver configuration; no evaluation R input',
            'uses_IMU':False,'fit_uses_validation':False,'per_motion_geometry_update':False,'A_qualified':False,
            'fit_uses_validation_scope':'Numerical scale/local-site parameter optimization only; method and structural prior have development exposure, not blind validation',
            'engineering_threshold_status':'pending_user_confirmation_after_distributions',
            'unproven':['absolute_anatomy','independent_joint_pose_accuracy','full_gold_ROM_binding','K','X','KX','load']})
        errors=[];converged=[];record_rows=[];denominator=0;pair_rows={};quality_counts={}
        for row in result['records']:
            r=read(row['result'])
            if r['model']!=model:raise ValueError('Per-motion actor model changed')
            if r['raw_source']!=expected[r['member']]['result'] or r['role']!=expected[r['member']]['role']:
                raise ValueError('Raw source identity or calibration/validation role changed')
            verify_asset(r['states'])
            solver_ref=asset(Path(row['result']['path']).parent/'solver.json');solver=read(solver_ref)
            with np.load(r['states']['path']) as z:
                if z['marker_names'].tolist()!=names or len(z['time'])!=r['frames']:raise ValueError('Raw denominator/marker fields changed')
                e=z['marker_residual_m']
            if int(np.isfinite(e).sum())!=r['counts']['original_reliable_samples']:
                raise ValueError('IK/report lost originally reliable point observations')
            success=np.array([s['status']=='converged' for s in solver['frames']])
            if len(success)!=r['frames']:raise ValueError('Solver frame denominator differs')
            record_rows.append({'member':r['member'],'role':r['role'],'frames':r['frames'],
                'whole_body':r['all_frame_original_reliable_reconstruction'],'regions':r['regions'],
                'coordinate_checks':r['coordinate_checks'],'evidence':row['result'],'solver_status':solver_ref})
            if r['role']=='calibration':continue
            source=read(r['raw_source'])
            for key,value in source['counts'].items():
                if isinstance(value,(int,float)):quality_counts[key]=quality_counts.get(key,0)+value
            errors.append(e);converged.append(success);denominator+=r['counts']['original_samples']
            for key,value in r['point_distance_variation'].items():pair_rows.setdefault(key,[]).append(value)
        all_errors=np.concatenate(errors);mask=np.concatenate(converged)
        for body,value in observable.items():
            js=[names.index(n) for n in value['marker_fields']]
            available=np.isfinite(all_errors[:,js]).sum(1)
            value['actual_reliable_marker_count_histogram']={str(k):int(np.sum(available==k)) for k in range(len(js)+1)}
            value['availability_scope']='All noncalibration frames; no reconstruction-error-based exclusion'
        regions={}
        for g in sorted({s['region'] for s in cfg['markers'].values()}):
            js=[names.index(n) for n,s in cfg['markers'].items() if s['region']==g]
            per_record=[r['regions'][g]['p95_m'] for r in record_rows if r['role']!='calibration' and r['regions'][g]['p95_m'] is not None]
            regions[g]={'all_original_reliable_reconstructions':distribution(all_errors[:,js]),
                'converged_frames_only':distribution(all_errors[mask][:,js]),'worst_motion_p95_m':max(per_record,default=None)}
        pairs={}
        for pair,values in pair_rows.items():
            med=[v['median_m'] for v in values if v['median_m'] is not None]
            dev=[v['within_motion_absolute_deviation']['p95_m'] for v in values if v['within_motion_absolute_deviation']['p95_m'] is not None]
            pairs[pair]={'motion_median_range_m':[min(med),max(med)] if med else None,
                'worst_motion_absolute_deviation_p95_m':max(dev,default=None),
                'interpretation':'Original point-distance variation includes STA, placement and measurement effects; not an isolated sensor noise estimate'}
        summary={'actor_id':aid,'natural_actor_id':aid,'modality':'optical','model':model,'mapping':mapping,
            'pose_solver':'global_articulated_OSIM_IK','original_records':len(record_rows),
            'validation_records':len(errors),'validation_frames':len(all_errors),'raw_marker_denominator':denominator,
            'reliable_marker_denominator':int(np.isfinite(all_errors).sum()),'numerical_converged_frames':int(mask.sum()),
            'validation_quality_counts':quality_counts,
            'whole_body':distribution(all_errors),'whole_body_converged_only':distribution(all_errors[mask]),
            'regions':regions,'raw_point_distance_variation':pairs,'records':record_rows,
            'body_observability':observable,'structural_prior':prior,'metadata_corrections':corrections,
            'uses_IMU':False,'A_qualified':False,'K_allowed':False,
            'engineering_threshold_status':'pending_user_confirmation_after_distributions'}
        ref=write_new(folder/'summary.json',summary);summaries.append(ref)
        candidate=write_new(folder/'candidate.json',{**result,'mapping':mapping,'report':ref,'A_qualified':False})
        rows.append({'actor_id':aid,'result':candidate})
    for ref in implementation:verify_asset(ref)
    return write_new(output/'index.json',{'schema':'optical-articulated-published-v1','run_index':index_ref,'implementation':implementation,
        'actors':rows,'reports':summaries,'A_qualified':False,'K_allowed':False})
