"""Format existing KX1 receipts; no numerical experiments or payload traversal."""
import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from motiogen.evalkit.alignment.kx1_access import ROOT,OUT,PREVIOUS,read,asset,verify,write,require_runtime
from motiogen.evalkit.alignment.core.kx1_freeze import validate_manifest,validate_protocol

NAME='20261130_kx1_full_chain_freeze_and_dashboard'
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def identities(path):
    result={}
    for case in ET.fromstring(Path(path).read_bytes()).iter('testcase'):
        parts=case.get('classname','').split('.')
        index=next(i for i,p in enumerate(parts) if p.startswith('test_'))
        key='.'.join(parts[index:])+'::'+case.get('name')
        result[key]='failed' if case.find('failure') is not None or case.find('error') is not None else 'skipped' if case.find('skipped') is not None else 'passed'
    return result


def main():
    require_runtime()
    ap=argparse.ArgumentParser();ap.add_argument('--audit',default='access_acceptance_final.json')
    ap.add_argument('--junit',action='append');ap.add_argument('--destination',default='delivery_01');a=ap.parse_args()
    if not a.destination.replace('_','').isalnum():raise ValueError('destination')
    baseline=read(PREVIOUS/'tests/accepted_tests_final_v7.json');historical=set()
    for ref in baseline['receipts']:
        verify(ref)
        historical.update(k for k,v in identities(ref['path']).items() if v=='passed')
    if len(historical)!=1200:raise ValueError('historical_identity_denominator: '+str(len(historical)))
    sources=a.junit or ['joint_regression/pytest_results.xml','joint_regression/pytest_results_dependency.xml']
    final={};receipts=[];attempts=[]
    for relative in sources:
        p=OUT/relative
        if not p.is_relative_to(OUT) or '..' in Path(relative).parts:raise ValueError('test_receipt_output_scope')
        rows=identities(p);final.update(rows);receipts.append(asset(p));attempts.append(dict(receipt=str(p),counts=dict(Counter(rows.values()))))
    if any(v=='failed' for v in final.values()):raise ValueError('unresolved_test_failure')
    passed={k for k,v in final.items() if v=='passed'}
    if historical-passed:raise ValueError('missing_historical_identities: '+str(sorted(historical-passed)))
    skipped=[k for k,v in final.items() if v=='skipped']
    if len(skipped)!=3 or not all('test_all_original_han_calibrations' in k and any(s in k for s in ('s003','s005','s007')) for k in skipped):
        raise ValueError('unexpected_skips')
    frontend=read(OUT/'tests/frontend_result.json')
    if frontend['counts']['pass']!=25 or frontend['counts']['fail']!=0:raise ValueError('frontend_not_passed')
    audit=read(OUT/a.audit)
    if audit['total_violations'] or audit['actual_path_truncations'] or audit['unresolved_syscalls']:raise ValueError('audit_not_zero')
    manifest=read(CFG/'kx1_full_chain_freeze_manifest_v1.json');validate_manifest(manifest)
    protocol=read(CFG/'kx2_blind_unsealing_protocol_v1.json');validate_protocol(protocol)
    proof=read(OUT/'build_02/verification.json')
    mref=asset(CFG/'kx1_full_chain_freeze_manifest_v1.json');pref=asset(CFG/'kx2_blind_unsealing_protocol_v1.json')
    if proof['manifest']['sha256']!=mref['sha256']:raise ValueError('manifest_proof_changed')
    tests=dict(unique_passed=len(passed),historical_passed=len(historical),new_passed=len(passed-historical),
        skipped=skipped,frontend_passed=25,frontend_optional_live_snapshot_skipped=2,
        no_historical_assertions_weakened=True,receipts=receipts,attempts=attempts,
        scope='Approved historical 1200 identities, explicit same three Han skips; regression fixture reads only; no scientific production reruns')
    tests['superseded_new_test_failures']='The long historical suite loaded the earlier KX1 validator before the confirmation-model inventory was appended; seven KX1-only failures are retained in its XML. The fresh-process complete 49-test KX1 run passed against the final inventory. No historical scientific assertion failed or was weakened.'
    initial=OUT/'tests/kx1.xml'
    if initial.exists():
        tests['initial_fixture_attempt']=dict(receipt=asset(initial),counts=dict(Counter(identities(initial).values())),
            reason='Synthetic copied summary filename contained sealed actor token; guard rejected before IO. Fixed neutral fixture alias; no guard relaxation.')
    compact_access={k:v for k,v in audit.items() if k not in ('traces','schema')}
    summary=dict(schema='kx1-full-chain-freeze-summary-v1',accepted_base_commit=manifest['accepted_base_commit'],
        freeze_manifest_sha256=mref['sha256'],protocol_sha256=pref['sha256'],
        assets=dict(total=len(manifest['assets']),kinds=dict(Counter(r['kind'] for r in manifest['assets'])),
            asset_set_sha256=proof['asset_set_sha256'],model_denominators={k:len(v) for k,v in manifest['models'].items()},
            source_bytes_verified=True,heldout_asset_references_followed=0,raw_arrays_reopened_for_production=0),
        stages=manifest['stages'],metrics=manifest['metrics'],claims=manifest['claims'],kernels=manifest['kernels'],
        tests=tests,access=compact_access,scientific_recomputations=dict(Phase_A=0,S6=0,S7=0,S8=0,X3=0,X4=0,X5=0),
        dashboard=dict(config='config/evalkit_osim_alignment_v1/dashboard_closure_v2.json',entry='python/scripts/osim_alignment_dashboard_closure_v2.py',
            old_architecture_retained=True,old_8768_untouched=True,validation='offline metadata-only snapshot and tamper/concurrency/refresh tests; optional live legacy snapshots not run',
            dependency_cycle_note='Dashboard config pins this Git-committed summary; this summary does not hash its downstream config. Git commits bind both.'),
        KX2=dict(status='SEALED_PENDING_USER_SIGNATURE',execution_authorized=False,track_A=protocol['tracks']['A']['actors'],
            track_B=protocol['tracks']['B']['actors'],Benchmark='SEALED_AFTER_KX2',prior_exposure=protocol['prior_exposure_disclosure']),
        flags=dict(force_eligible=False,X_qualified=False),
        runtime_controls=[asset(ROOT/p) for p in (
            'scripts/run_kx1.sh','scripts/kx1_node_guard.cjs','python/kx1_bootstrap/sitecustomize.py',
            'utils/motiogen/evalkit/alignment/kx1_access.py','utils/motiogen/evalkit/alignment/core/kx1_freeze.py',
            'utils/motiogen/evalkit/alignment/dashboard_closure_v2.py','utils/motiogen/evalkit/alignment/dashboard.html',
            'python/scripts/kx1_freeze.py','python/scripts/kx1_access_audit.py','python/scripts/kx1_regression.py',
            'python/scripts/kx1_frontend.py','python/scripts/kx1_report.py','python/scripts/osim_alignment_dashboard_closure_v2.py',
            'config/evalkit_osim_alignment_v1/kx1_execution_policy_v1.json','python/tests/test_kx1.py',
            'python/tests/test_alignment_dashboard_refresh.cjs')],
        receipts=dict(manifest=mref,protocol=pref,build_proof=asset(OUT/'build_02/verification.json'),access=asset(OUT/a.audit),frontend=asset(OUT/'tests/frontend_result.json')))
    replay=read(OUT/'build_03/verification.json')
    if replay['manifest']['sha256']!=mref['sha256'] or replay['asset_set_sha256']!=proof['asset_set_sha256']:
        raise ValueError('deterministic_freeze_replay_changed')
    summary['deterministic_replay']=dict(receipt=asset(OUT/'build_03/verification.json'),identical_manifest=True,
        inventory='git ls-tree at accepted BASE, independent of later KX1 additions')
    dest=OUT/a.destination
    ref=write(dest/(NAME+'.summary.json'),summary)
    if Path(ref['path']).stat().st_size>=500000:raise ValueError('summary_size_limit')
    byid={r['id']:r for r in manifest['assets']}
    lines=['# KX1：全链冻结、KX2 待签发协议与统一看板', '',
        '本轮仅核验、绑定既有证据；Phase A / S6 / S7 / S8 / X3 / X4 / X5 科学重算均为 **0**。所有留出数据继续封存，KX2 尚未获得执行授权。', '',
        f"冻结清单 SHA-256：`{mref['sha256']}`。",f"KX2 协议 SHA-256：`{pref['sha256']}`。",'',
        f"直接复验 **{len(manifest['assets'])}** 项：789 项 Git 绑定、157 项冻结凭据/模型资产；35 个模型定义（16 Dev M_K、4 Han M_K、4 M_X、6 OpenCap 确认模型、5 GC 负荷代理模型）。原始 C3D、NPZ 与轨迹仅通过既有哈希凭据传递绑定，本轮没有重新打开或重哈希这些 payload；未递归跟随留出演员凭据。",'',
        '| 阶段 | 验收提交 | 既有证据 SHA-256（前 16 位） | 冻结结论/范围 |','|---|---|---|---|']
    for stage in manifest['stages']:
        ref0=byid[stage['accepted_evidence']]
        lines.append(f"| {stage['id']} | `{stage['commit'][:8]}` | `{ref0['sha256'][:16]}` | {stage['label']} |")
    lines+=['','全部完整 SHA 与 Git commit、代码/配置列表和逐模型绑定见冻结清单。历史阶段提交的证据与 45aff891 最终执行依赖分别绑定；不改写原有 v1/v2/v3 文件及冻结模型。','',
        '| 业务线 | 最终措辞 | 必须保留的限制 |','|---|---|---|',
        '| 物理 Q1/Q2 | 双实验室真人测力台支撑的开发/确认证据；J 主力优先，L 历史对照 | Han 2000 Hz 五板；OpenCap 6/7 是通过人数（subject3/4/5/9/10/11）。双支撑六维零空间；恒定穿地靠几何；DJ 受 10 Hz 带宽限制；未获得严格全指标资格。 |',
        '| 负荷 Q3 | **基于标准 Rajagopal2023 模型的 evalkit 代理测得量** | JW 单条深蹲共同成功样本轴向 r=0.93–0.96，不代表幅度准确；GC 七试次中仅两记录/2,043 样本可评分；OrthoLoad 72 患者日、0 合格同日安静站立基线，ρ 不可评分。 |',
        '| 工效 Q3 | 架构②六旋转原生无截断角度读法；两位置表示 excluded | 自动角度/公式/FK 验证与人工专家 RULA/REBA 打分验证有明确缺口；不授予解剖骨真值。 |','',
        '**PHC/UHC 已彻底移出人体物理裁判路线。** 方块/胶囊碰撞几何、质量惯量、关节/接触与控制奖励均是模拟假设，策略稳定或无穿透不能替代真人牛顿—欧拉闭合与实测力台。',
        '负荷误差分三段披露：reference+gold 的基础模型/测量适配；degraded+gold 的 K 增量；degraded+J/L 的外力增量。增量不构成因果识别，不能把全部基础误差归于共收缩或 X_pred。','',
        '看板对两个易混淆口径作了显式说明：S8 的 **3.93 mm 是站立足底高度 RMS**，相应 F−R_K 位置 RMS 为 **8.33 mm**；C 零 10 kN 告警，但 B 的 12 条告警不抹除。J 是用户在 X4.2 后确定的研究优先内核，保留 Han v3 官方 CV 无有限赢家及 OpenCap 严格通过数为 0。v2 的 0.0211/0.0177 BW 是历史 **L** 传播结果，不转称 J 结果。','',
        '| 已有证据指标 | 数值 | 分母/口径 |','|---|---|---|']
    for row in manifest['metrics']:
        value=f"{row['value']:.6g}" if isinstance(row['value'],(int,float)) else str(row['value'])
        lines.append(f"| {row['id']} | {value} {row['unit']} | {row['scope']} |")
    lines+=['','KX2 事前协议已固定：',
        '- Track A：9 位 K Held-Out，S6 v3.3 g1_locked_causal 与断口复位，一次性投影后冻结；S7-v2 Arm B/C × 8 固定退化，输出 F−R_K、足高、双时钟 ≥10 kN、FK 往返及失败/收敛分母。',
        '- Track B：Han s003/s005/s007，M_K 与单跳 M_X、五力门禁/四分流、闭合 v2、J/L、三链传播及 ±2/3/5 cm 缺陷 A/B 表。Table 2 质量独立固定，绝不由 GRF 反标。',
        '- 全部 FAIL 与缺测原样保留；不得按盲测误差改参数、改阈值或换样本。Benchmark 8 基线留出任务行在 KX2 后仍封存；Grouvel/LAAS 仍封存。',
        '- 只有用户明确签署清单与协议 SHA 后才能另起 KX2。K heldout/ Han KX-test 有历史 Phase A 准入元数据，此处“盲测”指未用于相应 K/KX 开发，不声称历史从未接触过任何 Phase A 元信息。','',
        f"回归：**{len(passed)}/{len(passed)} 唯一 pytest 身份最终通过**（原有 1,200 + 新增 {len(passed-historical)}）；3 项 Han 封存测试明确跳过，不计通过。**25/25 前端测试**（原有 21 + 新增 4）；另 2 项可选旧实时快照测试未运行。防篡改覆盖配置/清单/协议/摘要的同尺寸同 mtime 改写、失败共享与恢复、注册证据链接及刷新失效后的撤权。",'',
        '尝试账本保留：首次新增夹具复制摘要时因文件名含 s005 被守卫提前拒绝（41 通过、8 错误），后改用中性别名；长套件加载了扩充确认模型清单前的校验器，保留 7 项新增测试失败，新进程完整 49 项复验全部通过。1,200 项原有科学断言全部通过，未弱化。正式验收以唯一测试身份合并，不累加重复通过数。', '',
        f"访问验收：{audit['trace_count']} 份已完成跟踪（含失败尝试），`strace -f -s 4096 -yy`；封存访问 0、生产原始 payload 访问 0、主树范围违规 0、指定输出根外写入 0、共享演员根枚举 0、路径截断 0、未闭合系统调用 0。运行/测试产物与缓存均在指定外盘。审计自身仍在写的当前 trace 在下一轮验收中覆盖；终端格式化/审计尾部另留 receipt，未隐藏生产或回归尝试。",'',
        '历史 X5 的安装目录 opensim.log write-open 事件仍在原证据中完整保留，不被重写为“历史全程零违规”。KX1 从 bootstrap 禁用默认 sink，新运行没有该事件。源码编辑与最终 Git 提交是本轮授权开发操作，不属于计算产物写入；主树 WIP 未触碰。',
        '版本化看板复用原刷新合并/HTTP 架构，v1 配置与旧入口保留，8768 进程未触碰；离线验收，新入口默认 8879。只读 SHA 锁定的紧凑 JSON，不跟随模型/数组引用；证据错误时撤销 ✓、0 READS 声明及旧证据链接，开盒授权始终关闭。',
        '冻结构建已独立重放一次，946 项清单与资产集合 SHA 完全相同。复跑使用固定 BASE 的 Git 树清单，不因后续 KX1 新文件进入 Git 而改变冻结对象；为 --build 指定新的外盘子目录即可保留旧证据。',
        '', '**最终状态：`force_eligible=false`、`X_qualified=false`；KX2 待用户签字，Benchmark 继续封存。**','']
    dest.mkdir(parents=True,exist_ok=True);(dest/(NAME+'.md')).write_text('\n'.join(lines))
    print(json.dumps(dict(summary=asset(dest/(NAME+'.summary.json')),report=asset(dest/(NAME+'.md')),tests=tests['unique_passed'],new_tests=tests['new_passed']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
