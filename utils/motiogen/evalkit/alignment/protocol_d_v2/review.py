"""Read-only post-freeze Gate 1 review; never changes models or solver outputs."""
import argparse
import html
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..artifacts import asset, write_new, verify_asset
from ..core._io import read
from ..core.handoff_contract import CANONICAL_BODIES
from ..core.s8_core1_math import closure_statistics
from .access import OUT, ROOT, install_guard, require_actor
from .sandbox import install_write_sandbox


def segment_metrics(source, target):
    p=np.linalg.norm(target[...,:3,3]-source['frames'][...,:3,3],axis=-1)
    rel=target[...,:3,:3].transpose(0,1,3,2)@source['frames'][...,:3,:3]
    angle=np.degrees(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude()).reshape(p.shape)
    result={}
    for j,name in enumerate(CANONICAL_BODIES):
        pm=source['position_valid'][:,j].copy();rm=source['rotation_valid'][:,j].copy()
        if name=='Head':pm &= rm;rm[:]=False
        result[name]=dict(position_frames=int(pm.sum()),rotation_frames=int(rm.sum()),
            position_RMS_mm=float(np.sqrt(np.mean(p[pm,j]**2))*1000) if pm.any() else None,
            rotation_RMS_deg=float(np.sqrt(np.mean(angle[rm,j]**2))) if rm.any() else None)
    return result


def main(run):
    sandbox=install_write_sandbox(OUT)
    guard=install_guard(run/'logs'/('python_review_'+str(time.time_ns())+'.jsonl'))
    summary=read(asset(run/'gate1_summary.json'));registration=read(asset(run/'registration.json'));rows=[]
    for row in summary['actors']:
        folder=run/require_actor(row['actor_id']);mapping=read(asset(folder/'target/canonical_mapping.json'))
        estimate=read(row['scale_estimation']);conventions=read(mapping['local_frame_calibration'])
        registered=next(a for a in registration['actors'] if a['actor_id']==row['actor_id'])
        old_mapping=read(read(registered['old_freeze'])['mapping'])
        r=dict(actor_id=row['actor_id'],structural_gate_passed=row['structural_gate_passed'],
               height_acceptance=row['anatomy']['height_acceptance'],torso_scales=estimate['estimates']['torso']['scales'],pelvis_scales=estimate['estimates']['pelvis']['scales'],
               readout_translations={n:np.asarray(mapping['segments'][n]['local_frame'])[:3,3].tolist() for n in ('Pelvis','Thorax')},
               foot_rotations_identity=all(np.array_equal(np.asarray(mapping['segments'][n]['local_frame'])[:3,:3],np.eye(3)) for n in ('LFoot','RFoot')),
               Wahba_deg={n:float(np.degrees(Rotation.from_matrix(v['rotation']).magnitude())) for n,v in conventions['segments'].items()},
               pelvis_readout_rotation={label:doc['segments']['Pelvis']['local_frame'] for label,doc in [('old',old_mapping),('new',mapping)]},motions=[])
        metadata=[read(asset(p)) for p in sorted((folder/'source').glob('record_*.json'))]
        for comparison in row['K_comparisons']:
            meta=next(m for m in metadata if m['motion_id']==comparison['motion_id'])
            if meta['role']!='validation':raise PermissionError('review_expected_frozen_validation')
            verify_asset(meta['arrays'])
            with np.load(meta['arrays']['path'],allow_pickle=False) as z:source={k:z[k] for k in ('frames','position_valid','rotation_valid')}
            results={};targets={}
            for label in ('old_K','new_K'):
                ref=comparison[label]['arrays'];verify_asset(ref)
                with np.load(ref['path'],allow_pickle=False) as z:targets[label]=z['target_transforms'];results[label]=segment_metrics(source,targets[label])
            motion=dict(motion_id=comparison['motion_id'],frames=comparison['new_K']['total_frames'],
                        segment_metrics=results,old_K=comparison['old_K'],new_K=comparison['new_K'],closure=None)
            C_old=np.asarray(old_mapping['segments']['Pelvis']['local_frame'])[:3,:3]
            C_new=np.asarray(mapping['segments']['Pelvis']['local_frame'])[:3,:3]
            valid=source['rotation_valid'][:,0]
            median_list=lambda matrices:float(np.median(Rotation.from_matrix(matrices[valid]).as_euler('ZXY',degrees=True)[:,1]))
            actual_old=median_list(targets['old_K'][:,0,:3,:3]@C_old.T)
            actual_new=median_list(targets['new_K'][:,0,:3,:3]@C_new.T)
            expected_old=median_list(source['frames'][:,0,:3,:3]@C_old.T)
            expected_new=median_list(source['frames'][:,0,:3,:3]@C_new.T)
            aligned_new=median_list(targets['new_K'][:,0,:3,:3]@C_old.T)
            delta=Rotation.from_matrix(targets['old_K'][valid,0,:3,:3].transpose(0,2,1)@targets['new_K'][valid,0,:3,:3]).magnitude()
            motion['pelvis_coordinate_audit']=dict(source_rotation_frames=int(valid.sum()),
                source_pelvis_list_median_deg=median_list(source['frames'][:,0,:3,:3]),
                actual_old_body_list_median_deg=actual_old,actual_new_body_list_median_deg=actual_new,
                actual_delta_deg=actual_new-actual_old,source_implied_old_body_list_median_deg=expected_old,
                source_implied_new_body_list_median_deg=expected_new,source_implied_delta_deg=expected_new-expected_old,
                unexplained_delta_deg=(actual_new-actual_old)-(expected_new-expected_old),
                new_reexpressed_old_readout_delta_deg=aligned_new-actual_old,
                canonical_pelvis_old_new_rotation_RMS_deg=float(np.sqrt(np.mean(np.degrees(delta)**2))),
                method='Closed-form SO(3) composition using frozen calibration readouts only; no validation fit',
                independent_anatomical_orientation_truth=False)
            if comparison.get('measured_closure'):
                c=comparison['measured_closure'];old,new=read(c['old']),read(c['new'])
                verify_asset(old['source']);verify_asset(new['source'])
                if old['source']!=new['source']:raise ValueError('paired_force_source_changed')
                if old['source_eligible_frames']!=new['source_eligible_frames']:raise ValueError('paired_force_qualification_changed')
                motion['closure']=dict(source_eligible_frames=new['source_eligible_frames'],source_frames=new['source_frames'],branches={})
                for label,nb in new['branches'].items():
                    ob=old['branches'][label]
                    verify_asset(ob['arrays']);verify_asset(nb['arrays'])
                    with np.load(ob['arrays']['path'],allow_pickle=False) as z:oa={k:z[k] for k in ('status','time','F','M','source_eligible')}
                    with np.load(nb['arrays']['path'],allow_pickle=False) as z:na={k:z[k] for k in ('status','time','F','M','source_eligible')}
                    np.testing.assert_array_equal(oa['time'],na['time']);np.testing.assert_array_equal(oa['source_eligible'],na['source_eligible'])
                    common=(oa['status']==1)&(na['status']==1)
                    motion['closure']['branches'][label]=dict(old=ob,new=nb,common_valid_frames=int(common.sum()),
                        paired_old=closure_statistics(oa['F'],oa['M'],common,48.99,1.53),
                        paired_new=closure_statistics(na['F'],na['M'],common,48.99,1.53),
                        comparison_status='COMPUTED' if common.any() else 'UNVERIFIABLE_NO_COMMON_QUALIFIED_SUPPORT')
            r['motions'].append(motion)
        rows.append(r)
    concerns=[
        'Shared pelvis/torso vertical scaling is identical across Han, BVH and AnDy; independent stature remains post-freeze only.',
        'Pelvis coordinate diagnostics compare the same validation motion and use frozen calibration rotations without validation fitting.',
        'Han force comparisons retain original per-model valid counts and a separate common-frame denominator. Zero support is unavailable.',
        'Full Dev admission requires all user conditions and the separate conditional_gate.json receipt; held-out is never authorized.'
    ]
    result=dict(schema='protocol-d-v2-r3-gate1-review',gate='STOP_GATE_1',decision='NOT_PASSED_PENDING_REVIEW',
        actors=rows,concerns=concerns,qualification_promoted=False,phase1_executed=False,heldout_executed=False,
        scientific_summary=asset(run/'gate1_summary.json'),
        renderer='all VTP triangles and native muscle paths; fixed physical scale',write_sandbox=sandbox)
    ref=write_new(run/'gate1_review_r3.json',result)
    report=(run/'gate1_report.html').read_text()
    intro='<section style="border:2px solid #c78b2b;padding:18px"><h2>r3 试点审阅：条件放行检查</h2><p>结构门禁通过不等于角度恢复、测力闭合或访问审计全项通过。</p><ul>'
    intro+=''.join('<li>'+html.escape(s)+'</li>' for s in concerns)
    intro+='</ul><p><a href="gate1_review_r3.json">逐体段旋转、完整闭合分母及审阅数据</a></p></section>'
    intro+='<h3>Han 新旧 M_X 配对闭合（共同有效帧）</h3><table><tr><th>动作 / 分支</th><th>共同有效帧</th><th>残余力 RMS BW 旧 → 新</th><th>残余力矩 RMS BWH 旧 → 新</th></tr>'
    for row in rows:
        for m in row['motions']:
            if not m['closure']:continue
            for branch,b in m['closure']['branches'].items():
                old,new=b['paired_old'],b['paired_new']
                fmt=lambda v:'不可验证' if v is None else f'{v:.5f}'
                intro+=f"<tr><td>{html.escape(m['motion_id'])} / {branch}</td><td>{b['common_valid_frames']}</td><td>{fmt(old['force_norm_bw']['rms'])} → {fmt(new['force_norm_bw']['rms'])}</td><td>{fmt(old['torque_norm_bwh']['rms'])} → {fmt(new['torque_norm_bwh']['rms'])}</td></tr>"
    intro+='</table><p>力矩为物理骨盆原点处的残余力矩；保留各模型原有有效帧与失败计数。</p>'
    report=report.replace('<h1>Protocol D v2 — Gate 1</h1>','<h1>Protocol D v2 r3 — Gate 1</h1>'+intro)
    report=report.replace('PENDING_WRITTEN_REVIEW','NOT_PASSED_PENDING_REVIEW')
    with (run/'gate1_review_r3.html').open('x') as h:h.write(report)
    if guard['denied']:raise PermissionError('unexpected_review_access_denial')
    print('STOP_GATE_1',ref['path'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run=Path(args.run)
    if not run.is_relative_to(OUT):raise PermissionError('task_output_only')
    main(run)
