"""Read-only cards from registered global-IK runs, never A certificates."""
from pathlib import Path


def published_card(reader, publication, binding):
    """Bind descriptive metrics to the current frozen actor without granting A."""
    report,link=reader.read(publication)
    if (report.get('pose_solver')!='global_articulated_OSIM_IK'
            or report.get('uses_IMU') is not False or report.get('A_qualified') is not False
            or any(report.get(k)!=binding.get(k) for k in ('natural_actor_id','modality','model','mapping'))):
        raise ValueError('Published articulated metrics differ from the current actor binding')
    pairs=[v['worst_motion_absolute_deviation_p95_m'] for p,v in report['raw_point_distance_variation'].items()
           if all(n in ('LFHD','RFHD','LBHD','RBHD') for n in p.split('/'))
           and v['worst_motion_absolute_deviation_p95_m'] is not None]
    result = {'whole_body':report['whole_body'],'whole_body_converged_only':report['whole_body_converged_only'],
        'pooled_regions':{k:v['all_original_reliable_reconstructions'] for k,v in report['regions'].items()},
        'head_pair_deviation_p95_m_range':[min(pairs),max(pairs)] if pairs else None,
        'evidence':link,'publication_verified':True}
    if report.get('common_42_comparison'):
        comparison,comparison_link=reader.read(report['common_42_comparison'])
        result.update(common_42_comparison=comparison,comparison_evidence=comparison_link,
            geometry_stable=report['geometry_stable'],shared_OSIM_FK_max_m=report['shared_OSIM_FK_max_m'])
    return result


def current_cards(reader,run):
    folder=(reader.root/Path(run)).resolve()
    reg,reg_link=reader.read(folder/'registration.json');result={}
    for actor in reg['actor_ids']:
        path=folder/actor.replace('/','_');value={'phase':'queued','completed_records':0,
            'validation_records':0,'original_records':15,'regions':{},'evidence':reg_link,
            'modeled_marker_count':len(reg['config']['markers']),
            'model_family':reg['config'].get('model_family'),
            'engineering_acceptance':'pending_user_confirmation_after_distributions'}
        p=path/'calibration/progress.json'
        if p.exists():
            calibration,link=reader.read(p);value.update(phase='calibrating',iteration=calibration['iteration'],
                total_iterations=calibration['total_iterations'],evidence=link)
        p=path/'calibration/calibration.json'
        if p.exists():
            frozen,link=reader.read(p);value.update(phase='validating',model=frozen['model'],evidence=link)
            maxima=[];failures=0;frames=0;observations=0
            for p in sorted(path.glob('record_*/result.json')):
                record,link=reader.read(p)
                if record['model']!=frozen['model'] or record['solver']!='global_articulated_OSIM_IK':
                    raise ValueError('Global IK report changed the frozen actor or solver')
                value['completed_records']+=1
                if record['role']=='calibration':continue
                value['validation_records']+=1;value['evidence']=link
                maxima.append(record['all_frame_original_reliable_reconstruction']['p95_m'])
                failures+=record['coordinate_checks']['numerical_failure_frames'];frames+=record['frames']
                observations+=record['counts']['finite_reconstruction_samples']
                for region,metric in record['regions'].items():
                    if metric['p95_m'] is not None:value['regions'][region]=max(value['regions'].get(region,0),metric['p95_m'])
            value.update(worst_record_whole_body_p95_m=max((v for v in maxima if v is not None),default=None),
                numerical_failure_frames=failures,evaluated_frames=frames,reliable_reconstruction_samples=observations)
            if (path/'result.json').exists():value['phase']='completed_diagnostics'
        if (folder/'progress.json').exists():
            progress,_=reader.read(folder/'progress.json')
            if progress['state']=='failed':value.update(phase='run_failed',failure=progress['error'])
        result[actor]=value
    return result
