"""Read-only reaccounting, compact handoff and external detailed tables."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.actor_projection_v2 import ProjectorV2
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.subtalar_experiment import VARIANTS,GROUPS,boundary_groups
from motiogen.evalkit.alignment.core.actor_projection import IDS

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')
V2=OUT.parent/'20261128_dev_actor_projection_pilot_v2'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274');ROLES=('calibration','validation')
GEOMETRY=('pelvis_root_position_mm','left_ankle_position_mm','right_ankle_position_mm')


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def account_v2():
    reg=read(asset(OUT/'registration.json'));old=read(asset(V2/'registration_v2.json'));result={}
    for row in reg['actors']:
        actor=row['actor_id'];p=ProjectorV2(row['v2_freeze'],old);audit=read(row['v2_audit']);data=[];roles=[];inc_parts=[];exc_parts=[]
        for ref in audit['records']:
            rec=read(ref);state=read(rec['source_solve']);q=arrays(state['checkpoints']['120'])['q'];a=arrays(rec['stages']['v2_frames_120'])
            inc,exc=boundary_groups(q,p.fk);inc_parts.append(inc);exc_parts.append(exc);data.append({k:a[k] for k in GEOMETRY});roles.extend([rec['role']]*len(q))
        data={k:np.concatenate([a[k] for a in data]) for k in GEOMETRY};roles=np.array(roles)
        inc={k:np.concatenate([a[k] for a in inc_parts]) for k in inc_parts[0]};exc={k:np.concatenate([a[k] for a in exc_parts]) for k in exc_parts[0]}
        def s(mask):return dict(frames=int(mask.sum()),geometry={k:distribution(v[mask]) for k,v in data.items()})
        result[actor]={role:dict(all=s(roles==role),inclusive={k:s((roles==role)&v) for k,v in inc.items()},exclusive={k:s((roles==role)&v) for k,v in exc.items()}) for role in ROLES}
    write_new(OUT/'v2_boundary_reaccount.json',dict(source='Frozen v2 outputs only; no source pose reload or new fit',actors=result,
        overlapping_inclusive_groups=True,exclusive_priority=list(GROUPS),all_frames_retained=True))


def compact(s,full_geometry=False):
    out={k:s[k] for k in ('frames','fit_unresolved_frames','convergence_fraction','target_not_met_frames','boundary_frames')}
    out['geometry']=s['geometry'] if full_geometry else {k:s['geometry'][k] for k in GEOMETRY}
    return out


def table(lines,header,rows):
    lines.extend(['','|'+'|'.join(header)+'|','|'+'|'.join(['---']*len(header))+'|'])
    lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)


def cell(v):return 'N/A' if v is None else f'{v:.3f}'


def finalize():
    reg=read(asset(OUT/'registration.json'));actors={};native=[];preserved=[];input_refs={};all_lines=['# 距下解锁对照与任务域完整分账','',
        '两组均回退足部 Wahba，保留其余 v2 局部架与几何通道，单候选 120 步。只改变双侧 subtalar 的锁定声明；全域原样保留。',
        '公共踝点与原生 talus 原点分列。骨盆为根点、足底为固定代理，不是质心/真实接触。触边不等于源姿态超域或误差因果。',
        'inclusive 行可重叠；exclusive 按膝上限→膝下限→其余下肢→仅上肢→根触边且下肢未触边→未触边的顺序互斥穷尽。',
        'root_boundary_only 表示无下肢触边而存在根坐标触边，允许同时上肢触边；不可把此项混入仅上肢。']
    for actor in ACTORS:
        parent=OUT/actor.replace('/','__');variants={};all_lines.extend(['',f'## {actor}'])
        for variant in VARIANTS:
            rref=asset(parent/variant/'run/result.json');r=read(rref);f=read(r['freeze'])
            for ref in f['immutable_assets']:verify_asset(ref)
            for a in r['native_audits']:
                assert a['constraint_satisfaction_fraction']==1 and not any(a['locked_coordinate_movement_rad'].values())
                assert max(a[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))<=1e-10
            native.extend(r['native_audits']);jitter=[]
            for ref in r['records']:
                rr=read(ref);jitter.append(dict(motion_id=rr['motion_id'],role=rr['role'],frames=rr['frames'],jitter={side:dict(
                    adjacent_over_5deg=j['adjacent_over_5deg'],jump_pairs_with_unresolved_endpoint=j['jump_pairs_with_unresolved_endpoint'],
                    high_frequency_above_10Hz_power_fraction=j['high_frequency_above_10Hz_power_fraction'],engineering_jitter_flag=j['engineering_jitter_flag'],
                    velocity_abs_max_deg_s=j['velocity_deg_s']['abs_max'],acceleration_abs_max_deg_s2=j['acceleration_deg_s2']['abs_max']) for side,j in rr['jitter'].items()}))
                verify_asset(rr['states']);verify_asset(rr['errors'])
            access=[json.loads(line) for line in (parent/variant/'run/access.jsonl').read_text().splitlines()]
            assert all(a['actor_id']==actor for a in access)
            for a in access:
                for ref in a['assets']:input_refs[ref['path']]=ref
            variants[variant]=dict(result=rref,freeze=r['freeze'],frames=r['frames'],scopes={role:dict(all=compact(s['all'],True),
                exclusive={k:compact(v) for k,v in s['exclusive'].items()},inclusive={k:compact(v) for k,v in s['inclusive'].items()},
                standing_shank={side:dict(frames=s['v1_near_standing'][side]['frames'],p50_mm=s['v1_near_standing'][side]['position_mm'][label+'Shank']['p50']) for side,label in [('l','L'),('r','R')]},
                foot_rotation_rms_deg={b:s['all']['relative_rotation_deg'][b]['rms'] for b in ('LFoot','RFoot')},subtalar=s['subtalar']) for role,s in r['scopes'].items()},jitter=jitter)
            all_lines.extend(['',f'### {variant}'])
            rows=[];soles=[]
            for role in ROLES:
                for kind,s in [('all',r['scopes'][role]['all'])]+list(r['scopes'][role]['exclusive'].items()):
                    rows.append([role,kind,s['frames'],s['fit_unresolved_frames'],*[cell(s['geometry'][k]['rms'])+'/'+cell(s['geometry'][k]['p95'])+'/'+cell(s['geometry'][k]['max']) for k in GEOMETRY]])
                    soles.append([role,kind,s['frames'],*[cell(s['geometry'][b+'_sole_proxy_'+k+'_mm']['rms'])+'/'+cell(s['geometry'][b+'_sole_proxy_'+k+'_mm']['p95']) for b in ('LFoot','RFoot') for k in ('horizontal','height')]])
            table(all_lines,['划分','互斥组','帧数','未收敛','根 RMS/P95/Max mm','左公共踝 RMS/P95/Max mm','右公共踝 RMS/P95/Max mm'],rows)
            table(all_lines,['划分','互斥组','帧数','左足底代理水平 RMS/P95 mm','左高度 RMS/P95','右水平 RMS/P95','右高度 RMS/P95'],soles)
        assert variants[VARIANTS[0]]['frames']==variants[VARIANTS[1]]['frames']
        dynamics={kind:asset(parent/('dynamics_'+kind)/'result.json') for kind in ('grid','trajectory','derivative_followup','temporal_control')}
        grid=read(dynamics['grid']);traj=read(dynamics['trajectory'])
        dg=dict(grid_native_states=sum(v['grid_points'] for v in grid['curves']),muscles_per_side=len(grid['curves'][0]['muscles']),
            all_native_finite=grid['native_numerical_finite'] and traj['all_sampled_native_finite'],mass_numeric_gate=grid['mass_numeric_gate'],
            path_jump_gate=grid['path_jump_gate'],derivative_warning_states=grid['derivative_warnings'],
            mass_condition_max=max(v['condition'] for v in grid['mass']),mass_relative_asymmetry_max=max(v['relative_symmetry_error'] for v in grid['mass']),
            length_step_max_mm=1000*max(v['length_max_adjacent_step_m'] for v in grid['curves']),moment_arm_step_max_mm=1000*max(v['moment_arm_max_adjacent_step_m'] for v in grid['curves']),
            length_derivative_error_max_mm=1000*max(v['derivative_consistency_max_m'] for v in grid['curves']),
            reverse_sweep_length_max_m=max(v['reverse_sweep_max_difference_m'] for v in grid['curves']),
            actual_samples=sum(v['samples'] for v in traj['records']),static_ID_max_native=max(v['static_ID_max_abs'] for v in traj['records']),
            raw_derivative_ID_max_native=max(v['raw_derivative_ID_max_abs'] for v in traj['records']),
            peak_raw_ID=max(traj['records'],key=lambda v:v['raw_derivative_ID_max_abs'])['peak_raw_ID'],
            locked_zero_equivalence=grid['locked_unlocked_zero_equivalence'],inertia_verified=False,force_eligible=False)
        control=read(dynamics['temporal_control'])
        assert control['same_sample_indices'] and sum(v['frames'] for v in control['records'])==r['frames']
        dg['paired_raw_ID_max']={group:{unit:max(v[group][unit] for v in control['records']) for unit in ('linear_max_N','rotational_max_Nm')} for group in ('locked_raw_ID','unlocked_raw_ID')}
        # Reuse exactly the unlocked >5-degree pairs for both target foot
        # readouts; do not infer causality from an unpaired jitter statistic.
        paired=[];lr=read(variants[VARIANTS[0]]['result']);ur=read(variants[VARIANTS[1]]['result'])
        for lref,uref in zip(lr['records'],ur['records']):
            lrec,urec=read(lref),read(uref);assert lrec['motion_id']==urec['motion_id']
            l,u=arrays(lrec['states']),arrays(urec['states']);row=dict(motion_id=lrec['motion_id'],role=lrec['role'],legs={})
            for side,label in [('l','L'),('r','R')]:
                qi=u['coordinate_names'].tolist().index('subtalar_angle_'+side);mask=abs(np.diff(np.degrees(u['q'][:,qi])))>5;j=IDS[label+'Foot'];stats={}
                for key,ledger in [('locked',l),('unlocked',u)]:
                    R=ledger['target_transforms'][:,j,:3,:3];angle=np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n',R[:-1],R[1:])-1)/2,-1,1)))
                    stats[key]=distribution(angle[mask])
                row['legs'][side]=dict(pairs=int(mask.sum()),target_foot_step_deg=stats)
            paired.append(row)
        pairref=write_new(parent/'paired_foot_jumps.json',dict(records=paired,threshold_deg=5,same_unlocked_jump_pairs=True))
        actors[actor]=dict(variants=variants,dynamics=dynamics,dynamics_summary=dg,paired_foot_jumps=pairref)
    v2ref=asset(OUT/'v2_boundary_reaccount.json');v2=read(v2ref)
    all_lines.extend(['','## 原 v2 触边重新分账（未改 v2）'])
    table(all_lines,['演员','划分','互斥类别','帧数','根 P95 mm','左踝 P95','右踝 P95'],[[a,role,k,s['frames'],*[cell(s['geometry'][n]['p95']) for n in GEOMETRY]] for a,r in v2['actors'].items() for role in ROLES for k,s in r[role]['exclusive'].items()])
    taskref=asset(OUT/'task_domain/result.json');task=read(taskref)
    assert task['heldout_payload_decodes']==task['heldout_trajectory_opens']==0
    all_lines.extend(['','## 账本 B（逐方法 × 任务族；不混算总体比例）'])
    table(all_lines,['方法','任务族','clip','帧','膝超域帧%','受影响clip/比例','clip≥1/5/10%','髋代理超域帧%'],[
        [g['method'],g['task_family'],g['readable_clips'],g['frames'],cell(g['knee_deg']['fraction_all_frames']*100),
         str(g['knee_deg']['affected_clips'])+'/'+cell(g['knee_deg']['affected_clip_fraction']*100)+'%',
         '/'.join(str(v) for v in g['knee_deg']['clips_at_least_fraction'].values()),cell(g['hip_proxy_deg']['fraction_all_frames']*100)] for g in task['groups']])
    all_lines.extend(['','Kimodo：无明确 development 行，N/A；不把 deck_recheck 升格为 development。',
        'PRIMAL：92 条 development 生成行各有 8 个独立输出，clip 分母为 736；其他方法一行一 clip。髋屈为位置代理，不等同原生坐标。'])
    tables=OUT/'diagnostic_tables.md';tables.write_text('\n'.join(all_lines)+'\n')
    for ref in reg['protected_previous']:verify_asset(ref);preserved.append(ref)
    for ref in input_refs.values():verify_asset(ref)
    trajectory_access=read(task['access_audit'])
    for r in trajectory_access:verify_asset(dict(path=r['resolved'],sha256=r['sha256']))
    for part in ('registration','tasks'):
        ref=task['selection'][part];verify_asset(dict(path=ref['path'],sha256=ref['sha256']));assert ref['heldout_payload_decodes']==0
    ref=task['manifest'];verify_asset(dict(path=ref['path'],sha256=ref['sha256']));assert ref['heldout_payload_decodes']==0
    preservation=write_new(OUT/'preservation.json',dict(protected_previous=len(preserved),all_registered_previous_hashes_unchanged=True,
        input_assets_rehashed=len(input_refs),task_development_assets_rehashed=len(trajectory_access),heldout_actor_payloads_opened=0,heldout_task_payloads_decoded=0,
        original3350_fully_rehashed=False,explanation='Sealed actor payloads are not opened; no full original-inventory traversal or full-rehash claim.',
        active_dashboard_unchanged=True,production_family_unchanged=True,prior_v1_v2_models_and_registries_unchanged=True,
        max_native_export_position_m=max(a['native_export_position_max_m'] for a in native),max_native_public_position_m=max(a['canonical_position_max_m'] for a in native),
        audited_actor_frames_per_group=sum(actors[a]['variants'][VARIANTS[0]]['frames'] for a in ACTORS),all_coordinate_domains_satisfied=True,other_locked_coordinates_movement=0.))
    index_paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('finalize.log','artifact_index.json') and not any(part.startswith(('pytest_','tests_initial','__pycache__')) for part in p.relative_to(OUT).parts)]
    index=write_new(OUT/'artifact_index.json',dict(artifacts=[asset(p) for p in sorted(index_paths)],disposable_tests_and_active_stdout_excluded=True))
    regression=read(asset(OUT/'regression_result.json'));assert regression['exit_code']==0
    assert '117 passed' in (OUT/'pytest_final.log').read_text() and '5 passed' in (OUT/'pytest_velocity.log').read_text()
    summary=dict(schema='subtalar-experiment-and-development-task-domain-summary',baseline=reg['baseline'],registration=asset(OUT/'registration.json'),
        actors=actors,v2_boundary_reaccount=v2ref,task_result=taskref,task_groups=task['groups'],unavailable_methods=task['unavailable_methods'],
        diagnostic_tables=asset(tables),preservation=preservation,artifact_index=index,regression=asset(OUT/'regression_result.json'),pytest_unique_passed=117,
        task_definition_partition_recheck=asset(OUT/'task_domain/selection_recheck.json'),native_velocity_identity=asset(OUT/'native_velocity_identity.json'),
        production_family_promoted=False,active_dashboard_changed=False,
        A_qualified=False,inertia_verified=False,force_eligible=False,no_other_actor_expansion=True)
    encoded=json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n';assert len(encoded.encode())<500_000
    path=ROOT/'develop_logs/notes/20261128_pilot_subtalar_and_task_domain.summary.json';path.write_text(encoded)
    print(json.dumps(dict(summary=str(path),bytes=path.stat().st_size,preserved=len(preserved),native_records=len(native))))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['v2_boundaries','finalize']);a=ap.parse_args();os.chdir(OUT)
    install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),OUT/'reporting_denied.jsonl')
    if a.phase=='v2_boundaries':account_v2()
    else:finalize()


if __name__=='__main__':main()
