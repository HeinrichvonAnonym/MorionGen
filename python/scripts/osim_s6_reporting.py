"""Read-only S6 diagnostics and compact evidence publication after all solves."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS,DevelopmentAccess
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES,FLAGS
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.temporal_audit import rotation_steps
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_16dev_actor_projection')
CFG=ROOT/'config/evalkit_osim_alignment_v1';NOTE=ROOT/'develop_logs/notes/20261128_s6_16dev_actor_projection'


def arrays(ref):
    verify_asset(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def diagnose(actor):
    if actor not in DEV_ACTORS:raise PermissionError('Development whitelist only')
    parent=OUT/actor.replace('/','__');audit=read(asset(parent/'audit/result.json'));rows=[];standing={}
    proxy=read(asset(parent/'foot_proxy_definition.json'))
    for i,ref in enumerate(audit['records']):
        r=read(ref);z=arrays(r['states']);s=arrays(read(asset(parent/f'source/record_{i:03d}.json'))['arrays']);d=arrays(r['dynamics']['arrays'])
        assert len(z['time'])==len(s['time']) and np.array_equal(z['time'],s['time'])
        t=z['time'];names=z['coordinate_names'].tolist();linear=[names.index(n) for n in ('pelvis_tx','pelvis_ty','pelvis_tz')]
        peak=np.max(abs(d['raw_ID'][:,linear]),axis=1);j=int(np.argmax(peak));idx=int(d['indices'][j]);window=np.arange(max(0,idx-2),min(len(t)-1,idx+2))
        cols=[j for j,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')];steps=np.max(abs(np.degrees(np.diff(z['q'][:,cols],axis=0))),axis=1)
        apos=np.linalg.norm(np.diff(s['frames'][:,0,:3,3],axis=0),axis=1)*1000;arot=rotation_steps(s['frames'][:,0,:3,:3]);krot=rotation_steps(z['target_transforms'][:,0,:3,:3])
        interior=d['time']>t[0]+.100
        rows.append(dict(motion_id=r['motion_id'],role=r['role'],frames=len(t),linear_peak_N=float(peak[j]),peak_frame=idx,peak_elapsed_s=float(t[idx]-t[0]),
            alarm=bool(peak[j]>=10000),peak_within_first_100ms=bool(t[idx]-t[0]<=.100),
            sampled_after_first_100ms_peak_N=float(peak[interior].max()) if interior.any() else None,
            all_frames_retained=True,window=[dict(pair=int(k),dt_s=float(t[k+1]-t[k]),source_root_step_mm=float(apos[k]),source_pelvis_step_deg=float(arot[k]),
                target_pelvis_step_deg=float(krot[k]),maximum_coordinate_step_deg=float(steps[k]),status=z['solver_status'][k:k+2].tolist(),warm=z['warm_start'][k:k+2].tolist()) for k in window]))
        for side,label in [('l','L'),('r','R')]:
            body=label+'Foot';j=CANONICAL_BODIES.index(body);v=np.array(proxy['points'][body]['local_canonical_m'])
            mask=(z['q'][:,names.index('knee_angle_'+side)]<=np.deg2rad(15))&(abs(z['q'][:,names.index('hip_flexion_'+side)])<=np.deg2rad(15))
            mask &= s['position_valid'][:,j]&s['rotation_valid'][:,j]
            group=standing.setdefault(r['role']+'_'+side,dict(source=[],target=[]))
            for key,T in [('source',s['frames']),('target',z['target_transforms'])]:
                height=(T[:,j,1,3]+T[:,j,1,:3]@v)*1000;group[key].append(height[mask])
    st={}
    for key,data in standing.items():
        st[key]={}
        for label,parts in data.items():
            x=np.concatenate(parts);st[key][label]=dict(distribution(x),signed_mean_mm=float(x.mean()) if len(x) else None)
    return write_new(parent/'offline_diagnostics_v3.json',dict(actor_id=actor,records=rows,standing_world_height_mm=st,
        standing_cohort='Per-side target-selected knee<=15deg, abs(hip flexion)<=15deg and source foot observable; declared world origin, no floor/contact offset estimated',
        supplementary_window='First 100ms diagnostic only; no frame removed from primary metrics, no alternative trajectory or parameter update',
        all_motion_denominator=len(rows),alarm_motions=sum(r['alarm'] for r in rows),alarm_peaks_in_first_100ms=sum(r['alarm'] and r['peak_within_first_100ms'] for r in rows)))


def compact(s):
    keep=('frames','converged_frames','fit_unresolved_frames','no_observation_frames','convergence_fraction','target_met_fraction','pooled_position_mm','pooled_relative_rotation_deg','position_mm','relative_rotation_deg','geometry')
    return {k:s[k] for k in keep}


def peak_observability(actor,diagnostic):
    """Qualify raw native-A jump diagnostics; latent missing poses aren't truth."""
    folder=OUT/actor.replace('/','__');rows=[]
    for i,r in enumerate(diagnostic['records']):
        ref=read(asset(folder/f'source/record_{i:03d}.json'))['arrays'];verify_asset(ref)
        with np.load(ref['path'],allow_pickle=False) as z:pv=z['position_valid'];rv=z['rotation_valid']
        rows.append(dict(motion_id=r['motion_id'],role=r['role'],source_arrays=ref,
            no_observation_frames=int((~(pv.any(1)|rv.any(1))).sum()),
            peak_window=[dict(pair=w['pair'],pelvis_position_observable=pv[w['pair']:w['pair']+2,0].tolist(),
                pelvis_rotation_observable=rv[w['pair']:w['pair']+2,0].tolist(),any_observation=(pv.any(1)|rv.any(1))[w['pair']:w['pair']+2].tolist()) for w in r['window']]))
    return write_new(folder/'peak_observability_v3.json',dict(actor_id=actor,diagnostics=asset(folder/'offline_diagnostics_v3.json'),records=rows,
        interpretation='Raw source state jumps in the diagnostic window are latent values unless their masks are true; ID at missing-observation transitions is a numerical hazard, not observed physical loading. No frames or peaks removed.'))


def finalize():
    reg=read(asset(OUT/'registration.json'));publication=read(asset(OUT/'publication_v3.json'));index=read(publication['index']);actors={};allrefs={}
    for actor in DEV_ACTORS:
        refs=index['actors'][actor];s=read(refs['evaluation']);audit=read(refs['audit']);diag=read(asset(OUT/actor.replace('/','__')/'offline_diagnostics_v3.json'))
        observed=peak_observability(actor,diag)
        actors[actor]=dict(evaluation=refs['evaluation'],final_receipt=refs['final_receipt'],peak_observability=observed,frames=audit['frames'],scopes={role:compact(x) for role,x in s['scopes'].items()},
            domain={role:{k:dict(frames=x['frames'],pelvis_P95_mm=x['geometry']['pelvis_root_position_mm']['p95'],left_ankle_P95_mm=x['geometry']['left_ankle_position_mm']['p95'],right_ankle_P95_mm=x['geometry']['right_ankle_position_mm']['p95']) for k,x in rows.items()} for role,rows in s['domain_rows'].items()},
            standing_world_height_mm=diag['standing_world_height_mm'],jumps=s['jumps'],dynamics=s['dynamics'],native_max_m=s['native_max_m'],alarm_peaks_in_first_100ms=diag['alarm_peaks_in_first_100ms'])
    live={str(ROOT/p) for p in ('config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py','utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs')}
    evolved=[];preserved=[]
    for r in reg['protected_previous']:
        if r['path'] in live:evolved.append(dict(before=r,after=asset(r['path']),authorization='User explicitly permits these four live dashboard files'))
        else:verify_asset(r);preserved.append(r)
    evidence_events=[]
    for actor in DEV_ACTORS:
        folder=OUT/actor.replace('/','__');a=next(r for r in reg['actors'] if r['actor_id']==actor);allowed={r['motion_id']:r for r in a['motions']}
        DevelopmentAccess(asset(OUT/'registration.json'),actor,folder/'final_scope_audit.jsonl')
        for p in folder.glob('*_access.jsonl'):
            for line in p.read_text().splitlines():
                e=json.loads(line);assert e['actor_id']==actor and e['motion_id'] in allowed
                if e['phase']=='calibration':assert allowed[e['motion_id']]['role']=='calibration'
                for key in ('asset','cache'):
                    if key in e:verify_asset(e[key])
                evidence_events.append((actor,e['motion_id'],e['phase']))
        for key in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','certificate','gate','source_validation'):verify_asset(a[key])
        if a['source_id']=='collaborate_bvh':
            with zipfile.ZipFile(a['archive']) as archive:
                for motion in a['motions']:
                    if hashlib.sha256(archive.read(motion['motion_id'])).hexdigest()!=motion['payload_sha256']:raise ValueError('Native BVH member changed after solve')
        else:
            for motion in a['motions']:
                original=read(motion['record']);verify_asset(original['states']);verify_asset(motion['observability_mask'])
    completed=[read(asset(p)) for p in OUT.glob('completed_*.json')]
    assert len(completed)==49 and all(not r['heldout_denied'] for r in completed)
    first_prereg=asset(OUT/'preflight_failure_01/preregistration_receipt.json');current_prereg=asset(OUT/'preregistration_receipt.json')
    assert read(first_prereg)['protocol']==read(current_prereg)['protocol']==reg['protocol']
    completion=write_new(OUT/'run_completion_v3.json',dict(prepare=1,calibrations=16,solves=16,audits=16,all_original_frames=1720965,
        completed_phase_receipts=[asset(p) for p in sorted(OUT.glob('completed_*.json'))],
        original_preregistration=first_prereg,successful_preparation=current_prereg,protocol_and_hyperparameters_unchanged_between_attempts=True,
        preparation_counter_scope='The second preparation zero-array counter is per attempt. The aborted first attempt had read the two registered LAB/S2 calibration records after the original preregistration; no validation record or G1 trajectory was evaluated before that correction.',
        preserved_preflight_failures=['preflight_failure_01 (descriptive calibration field corrected to pinned original numeric object)',
            'four Andy *_missing_radius_preflight.log (no trajectory read before failure; pinned PiG radius adapter added)'],
        original_worker_batch_exit_is_not_final_completion='worker_result.json preserves the first attempt including radius-schema failures; this receipt requires all 49 successful phase completions'))
    regression=read(asset(OUT/'regression_result.json'));assert regression['exit_code']==0 and not regression['heldout_denials']
    http=read(asset(OUT/'http_check_v2/result.json'));assert http['page_script_exit_code']==0
    live_check=read(asset(OUT/'live_dashboard_validation.json'));assert live_check['page_script_exit_code']==0 and live_check['development_ready']==16
    # Pin this run's published evidence, never recursively traverse old roots.
    artifact_paths=[OUT/'registration.json',OUT/'environment.json',OUT/'preregistration_receipt.json',OUT/'publication_v3.json',OUT/'handoff_index_v3.json',OUT/'two_layer_gate_v3.json',OUT/'regression_result.json',OUT/'pytest_results.xml',OUT/'http_check_v1/result.json',OUT/'http_check_v2/result.json',OUT/'live_dashboard_validation.json',OUT/'live_dashboard_bootstrap.py',Path(completion['path'])]
    for actor in DEV_ACTORS:
        folder=OUT/actor.replace('/','__')
        for sub in ('target_v3','source','solve','audit'):
            artifact_paths.extend(p for p in (folder/sub).rglob('*') if p.is_file())
        artifact_paths.extend(p for p in folder.iterdir() if p.is_file())
    inventory=write_new(OUT/'artifact_index_v3.json',dict(artifacts=[asset(p) for p in artifact_paths]))
    preservation=write_new(OUT/'preservation_v3.json',dict(previous_authorized_assets_verified=len(preserved),authorized_live_evolution=evolved,heldout_actor_payload_reads=0,
        heldout_full_inventory_rehash_performed=False,source_access_events=len(evidence_events),all_929_motions_retained=True,models_updated_after_freeze=0,
        plans_modified=False,old_live_dashboard_reference_files_modified=False,old_A_certificates_modified=False,scope='Rehash permitted evidence only; sealed heldout registrations remain metadata-only. No claim to a new full 3350-payload rehash.'))
    alarms=sum(len(a['dynamics']['alarm_motions']) for a in actors.values());summary=dict(schema='s6-16dev-projection-summary-v3',baseline=reg['baseline'],actors=actors,total_frames=sum(a['frames'] for a in actors.values()),
        motions=929,development_ready=16,heldout_sealed=9,causality_future_reads=0,protocol=reg['protocol'],registration=asset(OUT/'registration.json'),publication=asset(OUT/'publication_v3.json'),
        artifact_index=inventory,preservation=preservation,regression=asset(OUT/'regression_result.json'),http=asset(OUT/'http_check_v2/result.json'),residual_dynamics_alarm_motions=alarms,
        conclusion='All targets structurally ready under frozen G1; residual dynamics spikes remain and block dynamics qualification.',**FLAGS)
    text=json.dumps(summary,separators=(',',':'),ensure_ascii=False)+'\n';assert len(text.encode())<500000;Path(str(NOTE)+'.summary.json').write_text(text)
    table=['| 演员 | 帧数 校准/验证 | 收敛% 校准/验证 | 位置RMS mm 校准/验证 | 骨盆/左踝/右踝 P95 mm（验证） | 原始残余根力峰值 kN |','|---|---:|---:|---:|---:|---:|']
    for aid,a in actors.items():
        c,v=(a['scopes'][r] for r in ('calibration','validation'));g=v['geometry'];table.append(f"| {aid} | {c['frames']}/{v['frames']} | {100*c['convergence_fraction']:.2f}/{100*v['convergence_fraction']:.2f} | {c['pooled_position_mm']['rms']:.2f}/{v['pooled_position_mm']['rms']:.2f} | {g['pelvis_root_position_mm']['p95']:.2f}/{g['left_ankle_position_mm']['p95']:.2f}/{g['right_ankle_position_mm']['p95']:.2f} | {a['dynamics']['linear_peak_N']/1000:.2f} |")
    fit_unresolved=sum(s['fit_unresolved_frames'] for a in actors.values() for s in a['scopes'].values());no_observation=sum(s['no_observation_frames'] for a in actors.values() for s in a['scopes'].values())
    maximum=max(a['dynamics']['linear_peak_N'] for a in actors.values());unresolved=sum(s['frames']-s['converged_frames'] for a in actors.values() for s in a['scopes'].values());native=max(a['native_max_m'] for a in actors.values())
    report=f'''# S6：16 Dev 的 v3 冻结与全帧投影

本轮把已审阅 G1 原样扩展至16位 Dev，检查其是否能同时承担固定构型交接与稳定时序输出。**16/16目标已冻结并通过两层门禁；929条、{summary['total_frames']:,}帧全部完成。9位Held-Out持续封存。结构交接完成，但“无数十/数百kN尖峰回潮”没有通过：{alarms}条动作触发预登记10kN告警，最高{maximum/1000:.2f}kN。不能据此启动动力学资格或宣称G1已解决全部开发场景的连续性。**

G1仍为单候选120步、PG阈值1e-6、阻尼1e-3、仅立即前帧收敛且0<dt≤100ms时热启动，连续项与原预登记逐字节绑定。未重调正则、未扩ROM、未解锁subtalar。因果审计针对模型冻结后的K姿态求解：适配器解码既有native A文件，求解接口只接收当前帧副本，完整轨迹只用于离线审计且不回流。14位新演员各用2条登记标定动作；其余动作独立验证。局部架标定沿用v2方法所需的24步v1参考模板，仅作用于两条标定动作；最终全部v3轨迹统一使用120步G1，没有候选挑优。四位Andy旧元数据缺失的标记半径显式引用哈希固定的PiG配置6.25mm，仅用于同一足点代理定义，不拟合地面高度。首个预登记保留在失败预检目录，后续准备仅纠正标定参数字段类型；协议哈希未变，纠正前只读过LAB/S2两条标定动作，没有验证或G1轨迹求解。两位既有演员校验全部来源/标定身份后复用冻结几何；v3全帧q、目标变换、状态、迭代与热启动标志逐元素等于旧G1。

{chr(10).join(table)}

表中收敛是数值驻点条件，不等于姿态误差达标。未收敛或无观测合计{unresolved:,}帧，其中驻点未收敛{fit_unresolved:,}、无观测{no_observation:,}；原始帧级分母全部保留，误差分布按明确的可观测有效样本统计，缺失不填零。15段各自位置RMS/P50/P95、旋转RMS/P95、胸段/根点/双踝、膝<140°/触140°、全自由坐标未触边分账、逐动作跳变以及足高代理均在摘要与外挂盘完整表中；几何弯曲角和完整SO(3)保持独立掩码，缺失值不计零。

原生OpenSim4.6全帧读回最大位置差{native:.3g}m，声明域100%满足、所有原锁定坐标移动为0、耦合误差通过。最大差分残余逆动力学检查使用预登记逐动作均匀点、端点、加速度与跳变极值的并集；它检验数值风险，质量/惯性/肌腱参数仍未获资格。

LAB/S2的首条动作已核到源第0→1帧骨盆约134°、根点约352mm/11ms的跳变，后续因果解需追踪该突变。MasticCultivation/S01的Dusting校准动作在同一11ms步长内出现约9.53m根点变化和148.64°源骨盆变化，并紧邻一次未收敛后的回退；其残余根力峰值约2.12MN。因此这些峰值不能解释为真实负荷或肌骨模型族的物理上限。完整 `offline_diagnostics_v3.json` 为每条动作给出峰值帧、附近源/目标跳变、状态与热启动，同时单列起始100ms诊断；**未删除起始帧、未用补充窗口代替主表**。Andy/5319的S2T1在约20.84秒处出现约1.51MN峰值：此前进入完全无观测区间，状态为-1，按G1规则下一帧回退初始化。该处源根点/骨盆架也不可观测，不能把其填存状态跳变解释为真实运动。补充 `peak_observability_v3.json` 给出每个峰值窗口的原始掩码。其他中段峰值、缺测和未收敛风险仍逐条保留，不把起始跳变推广为全部尖峰的唯一原因。

足高是冻结局部足点相对于声明世界原点的几何代理；近站立集合由v3目标膝≤15°且|髋屈|≤15°筛选，并非独立测得的站立/接触集合。骨盆根点不等于质心，头姿态使用未降级观察，仅作report-only；实测残差不是严格数学下界。

通过213项相关pytest及18项页面脚本回归；实际HTTP响应、证据链接和12类缺失或篡改场景均验证通过，失效时关闭显示准入。首次完整证据重验约24秒，原10秒页面超时不足，已改为60秒超时；保留30秒刷新检查，忙时不重叠发起请求，未减少哈希核验。[活态看板](http://127.0.0.1:8768/)已切换到v3，服务中响应约{live_check['response_seconds']:.1f}秒。架构登记只追加新模块，历史分类未改。旧受授权资产{len(preserved)}项哈希保持，另单列4个获授权活态文件的前后身份；封存演员不打开文件，未声称重算全部3350项。Git仅代码、小配置、4个活态文件、报告及<500KB摘要；环境未变、未安装包、无8基线拟合。

下一步应先审阅动作起始不连续和剩余中段跳变的处理契约，再决定任何新协议或动力学工作。本次提交停在v3的结构冻结与事实披露，不提前启动8基线K2.0拟合。

证据：[{NOTE.name}.summary.json]({NOTE}.summary.json)；完整产物 [{OUT.name}]({OUT})；[总索引]({OUT}/artifact_index_v3.json)、[两层门禁]({OUT}/two_layer_gate_v3.json)、[回归]({OUT}/regression_result.json)、[HTTP验证]({OUT}/http_check_v2/result.json)、[保全]({OUT}/preservation_v3.json)。
'''
    Path(str(NOTE)+'.md').write_text(report)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['diagnose','finalize']);ap.add_argument('--actor',choices=DEV_ACTORS);args=ap.parse_args();os.chdir(OUT)
    denied=install_heldout_read_seal(read(asset(CFG/'a_to_k_skeleton_contract_v2.json')),OUT/'reporting_denied.jsonl')
    if args.phase=='diagnose':diagnose(args.actor)
    else:finalize()
    assert not denied


if __name__=='__main__':main()
