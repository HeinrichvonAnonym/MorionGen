"""Summarize optical evidence without pooling or subtracting quantiles."""
from __future__ import annotations
from pathlib import Path
from .artifacts import asset,write_new
from .optical_pipeline import read


def maximum(old,value):
    return old if value is None else value if old is None else max(old,value)


def summarize(quality_index,actor_index,output):
    quality=read(asset(quality_index));models=read(asset(actor_index));model_by_actor={r['actor_id']:r for r in models['actors']}
    actors=[];totals={}
    for row in sorted(quality['actors'],key=lambda r:r['actor_id']):
        q=read(row['result']);current=model_by_actor[row['actor_id']];m=read(current['result']);counts={};unchanged=True
        for original in q['records']:
            d=read(original['result']);unchanged&=d['reliable_original_unchanged']
            for key,value in d['counts'].items():counts[key]=counts.get(key,0)+value
        for key,value in counts.items():totals[key]=totals.get(key,0)+value
        parts={};validation_records=0
        for record in m.get('records',[]):
            if record['role']=='calibration':continue
            value=read(record['result']);validation_records+=1
            for name,part in value['parts'].items():
                target=parts.setdefault(name,{'records':0,'passed_records':0,'failed_records':0,'insufficient_records':0,
                    'position_p95_m_max':None,'pose_group_position_p95_m_max':None,'rotation_p95_deg_max':None,
                    'pose_group_rotation_p95_deg_max':None,'pair_length_p95_m_max':None,
                    'support_position_p95_m_max':None,'pose_group_support_position_p95_m_max':None,
                    'independent_validation_samples':0,'original_withheld_samples':0,'failed_members':[],'insufficient_members':[]})
                target['capability']=part['capability']
                target['markers']=part['markers']
                target['records']+=1
                if part['status']=='passed_on_observed_pose_groups':target['passed_records']+=1
                elif part['status']=='failed':target['failed_records']+=1;target['failed_members'].append(record['member'])
                else:target['insufficient_records']+=1;target['insufficient_members'].append(record['member'])
                for check in part.get('point_checks',{}).values():
                    if check['used_for_placement']:
                        if check['quantiles']:target['support_position_p95_m_max']=maximum(target['support_position_p95_m_max'],check['quantiles'][2])
                        for group in check['by_pose_group'].values():
                            if group['quantiles']:target['pose_group_support_position_p95_m_max']=maximum(target['pose_group_support_position_p95_m_max'],group['quantiles'][2])
                        continue
                    target['independent_validation_samples']+=check['valid_frames'];target['original_withheld_samples']+=check['original_frames']
                    if check['quantiles']:target['position_p95_m_max']=maximum(target['position_p95_m_max'],check['quantiles'][2])
                    for group in check['by_pose_group'].values():
                        if group['quantiles']:target['pose_group_position_p95_m_max']=maximum(target['pose_group_position_p95_m_max'],group['quantiles'][2])
                for check in part.get('complementary_frame_checks',{}).values():
                    if check.get('acceptance_reference') is False:continue
                    if check.get('quantiles'):target['rotation_p95_deg_max']=maximum(target['rotation_p95_deg_max'],check['quantiles'][2])
                    for group in check.get('by_pose_group',{}).values():
                        if group['quantiles']:target['pose_group_rotation_p95_deg_max']=maximum(target['pose_group_rotation_p95_deg_max'],group['quantiles'][2])
                pair=part.get('pair_length_consistency',{}).get('quantiles')
                if pair:target['pair_length_p95_m_max']=maximum(target['pair_length_p95_m_max'],pair[2])
        actors.append({'actor_id':row['actor_id'],'natural_actor_id':row['actor_id'],'modality':'optical',
            'original_records':len(q['records']),'validation_records':validation_records,'quality_counts':counts,
            'original_reliable_unchanged':unchanged,'model':m.get('model'),'mapping':m.get('mapping'),
            'implementation_probe':m.get('implementation_probe'),'parts':parts,'calibration_failures':m.get('failures',{}),
            'cross_action_pose_coverage':m.get('cross_action_pose_coverage'),
            'evidence':current['result'],'quality_evidence':row['result'],'A_qualified':False,'source_admission':'pending_mapping_and_coverage_review'})
    return write_new(output,{'actors':actors,'original_actors':13,'original_records':195,'original_frames':quality['original_frames'],
        'quality_counts':totals,'quality_index':asset(quality_index),'actor_index':asset(actor_index),
        'uses_IMU':False,'A_qualified':False,'K_allowed':False,
        'metric_definition':'Maxima of per-record or per-pose-group P95s. These are not pooled P95s. Independent withheld-point errors and support reconstruction errors are separate. Support errors also block passing but are not independent evidence.'})


def summarize_repairs(index_path,output):
    index=read(asset(index_path));positions={};frames={};jumps={'injected':0,'detected':0,'additional_noninjected_masked':0}
    for row in index['records']:
        value=read(row['result'])
        for case in value['position_occlusion']:
            d=positions.setdefault(str(case['hidden_frames']),{'marker_records':0,'with_evidence':0,'p95_at_most_5mm':0,'worst_marker_record_p95_m':None})
            d['marker_records']+=1;q=case['error_m']['quantiles']
            if q:
                d['with_evidence']+=1;d['p95_at_most_5mm']+=int(q[2]<=.005);d['worst_marker_record_p95_m']=maximum(d['worst_marker_record_p95_m'],q[2])
        for case in value['frame_occlusion']:
            d=frames.setdefault(str(case['hidden_frames']),{'body_records':0,'with_evidence':0,'position_p95_at_most_5mm':0,
                'rotation_p95_at_most_1deg':0,'worst_body_record_position_p95_m':None,'worst_body_record_rotation_p95_deg':None})
            d['body_records']+=1;p=case['translation_error_m']['quantiles'];r=case['rotation_error_deg']['quantiles']
            if p and r:
                d['with_evidence']+=1;d['position_p95_at_most_5mm']+=int(p[2]<=.005);d['rotation_p95_at_most_1deg']+=int(r[2]<=1.)
                d['worst_body_record_position_p95_m']=maximum(d['worst_body_record_position_p95_m'],p[2])
                d['worst_body_record_rotation_p95_deg']=maximum(d['worst_body_record_rotation_p95_deg'],r[2])
        for case in value['jump_injection']:
            jumps['injected']+=case['injected_samples'];jumps['detected']+=case['detected_samples'];jumps['additional_noninjected_masked']+=case['additional_noninjected_masked_samples']
    return write_new(output,{'index':asset(index_path),'original_records':len(index['records']),
        'position_occlusion':positions,'frame_occlusion':frames,'jump_injection':jumps,'A_qualified':False,
        'scope':'Known artificial missing/spike recovery against original optical data. Threshold counts are descriptive, not a mapping certificate or evidence of sensor truth. Maxima are not pooled quantiles.'})
