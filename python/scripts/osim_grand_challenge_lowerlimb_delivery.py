#!/usr/bin/env python
"""Read-only post-certification attribution and lightweight delivery index.

Never rerun calibration/IK or rewrite a gate/certificate. Extended per-motion
disclosures do not replace the unchanged contract's pooled-scope thresholds.
"""
from pathlib import Path
import argparse,json
import numpy as np
import osim_grand_challenge_lowerlimb_cert as run
u=run.u;OUT=run.OUT


def spans(mask,times):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return [dict(first_frame=int(start),last_frame=int(stop-1),frames=int(stop-start),
        first_time_s=float(times[start]),last_time_s=float(times[stop-1])) for start,stop in edges.reshape(-1,2)]


def attribution():
    reg=run.registration();summary=u.read(OUT/'summary.json');actors=[]
    for actor in reg['actors']:
        total_sse=0.;rows=[]
        for row in actor['records']:
            ref=u.asset(run.actor_folder(actor)/'records'/row['trial']/'result.json');r=u.read(ref);raw=run.adapter.load_motion(row,actor['config'])
            with np.load(r['states']['path']) as z:
                status=z['solver_status'];e=z['marker_residual_m'];sse=float(np.nansum(e*e));total_sse+=sse
                missing=status<0;budget=status==0
                assert np.array_equal(missing,~(raw.reasons==0).any(1))
                with np.load(row['source_mask']['path']) as m:
                    ids=[m['names'].tolist().index(n) for n in raw.names];sr=m['source_reasons'][:,ids]
                affected=(status<=0);bits,counts=np.unique(sr[affected],return_counts=True)
                rows.append(dict(motion=row['trial'],role=row['role'],frames=len(status),SSE_m2=sse,
                    no_observation_frames=int(missing.sum()),numerical_budget_failure_frames=int(budget.sum()),
                    no_observation_spans=spans(missing,raw.times),budget_failure_spans=spans(budget,raw.times),
                    source_reason_counts_on_unconverged={str(int(k)):int(v) for k,v in zip(bits,counts)},
                    unconverged_original_nonfinite=int((~np.isfinite(raw.points[affected]).all(-1)).sum()),
                    unconverged_original_zero_triplets=int(np.all(raw.points[affected]==0,-1).sum()),
                    numerical_failed_residuals_m=run.cert.distribution(e[budget]),
                    numerical_failed_final_gradients=run.cert.distribution(z['final_gradient_inf'][budget]),
                    fit_errors_m=r['fit_errors_m'],regions_m=r['regions_m'],marker_errors_m=r['marker_errors_m'],
                    affine_rank_below_two_frames=r['affine_rank_below_two_frames'],source=row['source'],mask=row['source_mask'],result=ref))
        for r in rows:r['actor_SSE_fraction']=r['SSE_m2']/total_sse if total_sse else 0.
        actors.append(dict(actor_id=actor['actor_id'],unit=actor['unit'],records=rows,
            all_source_frames_retained=True,no_model_or_source_changed=True))
    run.write(OUT/'additional_disclosures.json',dict(actors=actors,summary=u.asset(OUT/'summary.json'),
        purpose='Separate missing-observation from numerical-budget failures and expose worst per-motion fits even when pooled thresholds pass',
        contract_trigger_count=sum(a['disclosure_count'] for a in summary['actors']),existing_certificates_unchanged=True,**run.DENIALS))


def deliver():
    reg=run.registration();summary=u.read(OUT/'summary.json');extra=u.read(OUT/'additional_disclosures.json')
    protection=u.read(OUT/'protection_after.json');preservation=u.read(OUT/'external_preservation_after.json')
    assert protection['old_frozen_assets_unchanged']==3350 and protection['main_inventory_unchanged'] and preservation['passed']
    assert summary['records']==207 and summary['frames']==123470 and summary['calibration_records']==24 and summary['noncalibration_records']==183
    for a in summary['actors']:
        for ref in a['result'].values():
            if isinstance(ref,dict):run.cert.verify_asset(ref)
        assert a['result']['passed']==bool(a['result']['certificate'])
    files=['python/scripts/osim_grand_challenge_lowerlimb_cert.py','python/scripts/osim_grand_challenge_lowerlimb_delivery.py',
        'utils/motiogen/evalkit/alignment/grand_challenge_tracking.py','python/tests/test_grand_challenge_lowerlimb_cert.py',
        'config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_execution_v1.json',
        'config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_features_v1.json',
        'config/evalkit_osim_alignment_v1/active_architecture_v1.json',
        'develop_logs/notes/20261128_grand_challenge_lowerlimb_cert_v1.md']
    snapshots=[]
    for name in files:
        path=u.ROOT/name;dest=OUT/'delivery_implementation'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:f.write(path.read_bytes())
        snapshots.append(dict(repository=u.asset(path),snapshot=u.asset(dest)))
    run.write(OUT/'delivery_implementation.json',dict(snapshots=snapshots,environment=u.environment(),dependencies=u.dependencies(__file__),
        production_implementation_unchanged=True,**run.DENIALS))
    manifest=run.write(OUT/'delivery_manifest.json',dict(artifacts=[u.asset(p) for p in sorted(OUT.rglob('*')) if p.is_file()],**run.DENIALS))
    compact=dict(baseline=run.BASE,PASS=summary['PASS'],FAIL=summary['FAIL'],records=207,frames=123470,calibration_records=24,noncalibration_records=183,
        original_members=1159,original_capture_keys=356,external_directory=str(OUT),external_manifest=manifest,
        production_summary=u.asset(OUT/'summary.json'),registration=u.asset(OUT/'registration.json'),additional_disclosures=u.asset(OUT/'additional_disclosures.json'),
        protection=u.asset(OUT/'protection_after.json'),external_preservation=u.asset(OUT/'external_preservation_after.json'),
        tests=u.asset(OUT/'pytest_final.log'),delivery_implementation=u.asset(OUT/'delivery_implementation.json'),
        knee_positive_overlap_registered=160,knee_positive_overlap_original=264,
        kinematic_PASS_knee_positive_overlap=summary['kinematic_PASS_knee_positive_overlap'],load_streams_dynamically_verified=False,actors=[],**run.DENIALS)
    for a in summary['actors']:
        row={k:v for k,v in a.items() if k!='scopes'}
        row['scopes']={scope:{k:v for k,v in s.items() if k!='motion_names'} for scope,s in a['scopes'].items()}
        compact['actors'].append(row)
    target=u.ROOT/'develop_logs/notes/20261128_grand_challenge_lowerlimb_cert_v1_summary.json'
    encoded=json.dumps(run.clean(compact),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    assert len(encoded.encode())<500000
    with target.open('x') as h:h.write(encoded)


def report():
    summary=u.read(OUT/'summary.json');reg=run.registration()
    actors=summary['actors'];fmt=lambda v:f'{v:.2f}'
    def metrics(scope):
        v=scope['fit_errors_m'];return '/'.join(fmt(v[k]*1000) for k in ('p50','rms','p95'))
    lines=['# Grand Challenge 下肢 7 段正式收口',
        '', '接 `cbec4fe5`，本轮执行已冻结的 6 个届次/附件布局范围、207 条试次（24 条标定、183 条严格非标定），检验同一 7 段刚体树经标定、全量因果 IK 与原生 OSIM 回读后能否通过统一光学合同。',
        '', '**结论：5/6 组 PASS 并签发 scoped A；第 2 届保持 FAIL。** 6 组误差指标和几何稳定性均达标；第 2 届失败来自 `dm_chairrise_1` 开头 184 帧完全没有核心观测，使双口径收敛率低于 99.5%，不是迭代预算耗尽。没有重试选优、调参、换标定、删动作或修复观测。',
        '', '**5 个 PASS 范围覆盖 172 条试次、95,678 帧，其中 136 条具有实测膝载荷正时间重叠候选**：占预登记 160 条的 85.0%，占原 264 条基数的 51.5%。它们获得的是下肢表面运动学资格，载荷流仍未做力学或独立同步验证。',
        '', '所有重产物位于 [外盘目录]('+str(OUT)+'/)。[轻量摘要与证书索引]('+str(u.ROOT/'develop_logs/notes/20261128_grand_challenge_lowerlimb_cert_v1_summary.json')+') 绑定完整 SHA 清单；逐组 `certificate.json` 或 `evaluation.json/gate.json` 均在外盘对应 `collection_N_layout_1/`。',
        '', '## 双口径门禁',
        '', '误差均为全部原可靠核心点残差汇总的 **P50/RMS/P95（mm）**，不是动作分位数的平均。收敛分母保留全部原帧，包括完全无观测和预算失败帧。',
        '', '|届次 / 布局|条数 / 原帧|标定步数 / 最后步长 mm|全集误差|非标定误差|全集 / 非标定收敛率|结果|',
        '|---|---:|---:|---:|---:|---:|---|']
    for a in actors:
        all_,val=a['scopes']['retained_all'],a['scopes']['retained_noncalibration']
        lines.append(f"|{a['competition']} / 1|{all_['motions']} / {all_['frames']:,}|{a['calibration_iterations']} / {a['final_geometry_change_m']*1000:.5f}|{metrics(all_)}|{metrics(val)}|{all_['converged_fraction']*100:.3f}% / {val['converged_fraction']*100:.3f}%|{'PASS' if a['result']['passed'] else '**FAIL**'}|")
    lines+=['','6 组均首次在 4–13 步稳定停机，未触及 200 步上限。所有 123,470 帧均经过原生 OpenSim 4.6 FK；另一次审计重新载入状态、原始点和掩码，逐帧复算残差与冻结数组精确相等。',
        '', '|届次|原生 FK/标记往返最大误差 m|公式/世界刚体不变性最大误差 °|几何稳定|', '|---|---:|---:|---|']
    for a in actors:lines.append(f"|{a['competition']}|{a['numerical']['native_FK_max_m']:.3e}|{a['formula_error_deg']:.3e}|{a['geometry_stable']}|")
    lines+=['','最大 FK 误差 **1.21e−14 m**，最大公式误差 **3.41e−13°**，分别低于 1e−10 m 和 1e−8°。每组已知状态与微扰覆盖双髋、双膝、双复合踝共 30 个处方状态，并检查任意世界旋转/平移不变性；未用拟合动作值充当公式真值。ROM 越界另报，不用 ROM 删除动作。',
        '', '## 体段与尾部披露',
        '', '下表为各段 **全集 / 非标定 P95（mm）**。合同的 20 mm 门槛作用于汇总点分布；单区域 P95>30 mm 和全局 P99>40 mm 是披露触发项，不是新设单动作门槛。',
        '', '|届次|骨盆|左大腿|右大腿|左小腿|右小腿|左足|右足|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in actors:
        cells=[]
        for b in ('Pelvis','LThigh','RThigh','LShank','RShank','LFoot','RFoot'):
            cells.append('/'.join(fmt(a['scopes'][scope]['regions_m'][b]['p95']*1000) for scope in ('retained_all','retained_noncalibration')))
        lines.append('|'+a['competition']+'|'+'|'.join(cells)+'|')
    lines+=['', '**强制阈值触发项为 0**：12 个组/口径中最高全局 P99 为 29.67 mm，最高区域 P95 为 23.96 mm。每组仍保存完整 `attribution.json`，所有动作/标记/体段统计及原点距证据可回查。另无条件补充 `additional_disclosures.json`：',
        '', '- **第 2 届 FAIL：**`dm_chairrise_1` 共 960 帧，零基帧 0–183、原时钟 0–1.525 s 的全部 23 核心点均为原始非有限缺测，共 4,232 个点槽；原掩码理由为 SOURCE_MISSING(16)，不是新几何掩码或零值推断。全组 184 帧无观测、0 帧预算耗尽；其余 27,608 帧全部收敛。标定帧仍完整纳入全集；非标定的 24,962 帧中保留相同 184 个空窗。增加优化预算不能补出原观测，本轮没有插值或截掉开头。',
        '- **第 1 届虽 PASS，仍有局部严重误差：**`jw_tsgait_11` 的 297 帧全身 RMS/P95 为 62.07/143.15 mm，贡献本组 62.46% SSE，其中 81 帧达到 120 步预算仍未收敛；另 `jw_wpgait_12` 有开头 2 帧全核心缺测。所有失败帧、原可靠残差均已纳入门禁。该组 pooled 指标满足批准合同，不能把组级 PASS 解释成这条动作或每帧均达 10/20 mm。唯一物理/标签成因尚未证明，不自动隔离。',
        '- **第 5 届：**右足区域 P95 约 24 mm；`ps_staticout2` 全身 RMS/P95 为 16.03/32.66 mm，贡献本组 26.57% SSE。两者均完整保留。全组门禁通过不等于每个局部点簇单独通过 20 mm，未据此调整任何点角色。',
        '', '第 2 届逐动作、逐体段、逐标记残差及空窗清单全部保留；上述补充披露只读冻结状态，没有调用标定或 IK，也没有改写已签证书。',
        '', '## 配对覆盖与资格边界',
        '', '|届次 / 布局|运动学状态|本范围膝载荷正重叠|计入 PASS 配对数|', '|---|---|---:|---:|']
    for a in actors:lines.append(f"|{a['competition']} / 1|{'PASS' if a['result']['passed'] else 'FAIL'}|{len(a['knee_positive_overlap_trials'])}|{len(a['kinematic_PASS_knee_positive_overlap_trials'])}|")
    lines+=['|合计|5 PASS / 1 FAIL|160|**136**|',
        '', '136 条中，125 条仍有未被上轮错列处置隔离的提供方同步流；另 11 条涉及第 3 届原始 C3D 替换，原生与提供方光学时钟约 1.667 ms 差异未被擅自平移。125 也不是“同步准确度已通过”或力学金标数量；仪器标定、单位、侧别、延迟及动力学一致性均未获资格。',
        '', '证书仅覆盖 7 段表面运动学与已声明的髋/膝/复合踝公式：无胸、上肢、头、手，静态膝/踝/附加趾、Patella、虚拟中心、器具和轴图形均未入拟合或评分。第 1/2 届为 23 核心点，第 3–6 届为 24 核心点。JW 第 1/4 届仍是同一人下的不同届次/附件模型；第 1 届未使用非 JW 的发布骨几何；第 6 届 DM 跨届身份链接继续 `unqualified`。',
        '', '全局及证书继续 `A_qualified=false / k2_0_allowed=false / inertia_verified=false / force_eligible=false / anatomical_bone_truth=false`。scoped A 不授予内在骨轴、独立距下/MTP、所有动作 ROM 合法或负荷验证资格。',
        '', '## 实现、冻结与保全',
        '', '已冻结来源协议、处置、207 条范围及 24 条标定逐字节不变。仅新增执行配置和 6 通道特征策略；模型为父坐标系固定偏移、子关节帧偏移零、ZXY、0 coupler/0 force。逐文件正交换基保持 det=+1，统一 +Y 向上/重力 −Y，数值可逆检查为零误差。',
        '', '独立来源适配器沿用核心两动作几何循环，仅泛化为四动作等权；两动作回归与原核心结果逐值相等。200 步/0.1 mm 停机按本次批准固定，原核心 20 mm 偏移/30 mm 附件初值先验和 0.5 s 时间积分采样不变；这不是验收放宽或测量不确定度。所有原标定帧仍参与全量 IK 和评分。种子只用四条标定的表面坐标系与既有功能枢轴解算，先将子段附件平移到所估枢轴，再建立零子帧偏移树；没有经验 HJC 或提供方虚拟关节中心观测。',
        '', '每组只运行一份冻结模型；IK 120 步、100 ms 因果热启动、末次梯度复检，标定/评分修复点始终 0。6 模型、207 条、123,470 帧及 183 条严格非标定的分母全部核对；原 1,159 成员、148 条暂缓试次、54 个错列隔离成员、3 个场景损坏 CSV 和 21 个 unparsed TRC 不变。',
        '', '登记 Python 3.11.15 / OpenSim 4.6 / NumPy 2.4.6 / SciPy 1.17.1，4 个工作进程各 CPU 单线程，未安装包。新增与既有本范围回归 **45 passed**，测试临时模型仅为外盘合成回归；静态与运行时依赖均无 `frozen_historical`。初次测试发现脚本被放入只允许模块/配置的架构条目清单，已在任何生产运行前改为新适配器条目的入口字段；失败日志保留，生产实现冻结后未改。',
        '', '**3,350/3,350 旧冻结资产、12,806 项既有外盘交付索引记录前后哈希不变**；除追加架构登记外，8,935 项旧跟踪文件不变，主树 406,967 项清单及 master 不变。没有修改旧证书、plans、看板、a_to_k 或 k_actor_registry，没有跨分支合并。所有重产物留外盘，Git 仅包含代码、轻量配置/测试/报告/摘要。',
        '', '复现入口：`osim_grand_challenge_lowerlimb_cert.py register → run → audit → certify`，输出采用新文件模式，禁止覆盖或事后挑选；`osim_grand_challenge_lowerlimb_delivery.py attribution → report → deliver` 只做只读披露和交付。摘要绑定模型/轨迹/证书外盘清单、逐记录独立回读及前后保全证据。',
        '', '验证了冻结范围内的组级运动学门禁与公式/数值一致性；未证明每条动作都低残差、缺测帧可恢复、真实骨运动或膝载荷动力学。下一步如需处理第 2 届，应先审阅原始缺测空窗/独立表征资格；第 1 届 `jw_tsgait_11` 适合另做纯源与局部误差归因。**本轮不执行这些新处置，提交后停止等待审阅。**','']
    path=u.ROOT/'develop_logs/notes/20261128_grand_challenge_lowerlimb_cert_v1.md'
    with path.open('x') as h:h.write('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['attribution','report','deliver']);args=parser.parse_args()
    u.environment();globals()[args.phase]()
