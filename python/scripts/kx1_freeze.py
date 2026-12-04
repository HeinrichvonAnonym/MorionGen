"""Bind accepted evidence without importing or rerunning scientific pipelines."""
import argparse
import json
import subprocess
from pathlib import Path
from motiogen.evalkit.alignment.kx1_access import ROOT, OUT, read, asset, verify, write, require_runtime
from motiogen.evalkit.alignment.core.kx1_freeze import (
    LOAD_CLAIM, digest, pointer, validate_protocol, verify_manifest, verified_metrics)

BASE = '45aff89172a2e325f5233223675482d67b87f232'
CFG = 'config/evalkit_osim_alignment_v1/'
NOTES = 'develop_logs/notes/'
# Each stage is anchored at its accepted commit; final executable dependencies
# are separately bound at BASE. Historical aggregate Han summaries are metadata.
STAGES = [
 ('A_BVH','54325f1','20261127_andy_bvh_closure_summary.md','BVH 16/16 scoped A'),
 ('A_Andy','5af3fb8','20261127_andy_optical_certificates_and_policy.md','Andy 9/10；5124 保留 FAIL'),
 ('A_OpenCap','87ad256f','20261128_opencap_subject11_closure_summary.json','OpenCap 6/7；6 是通过人数'),
 ('A_Han','181e1adb','20261128_han_s005_budget200_closure_summary.json','Han 7/7 历史 scoped A；本轮不打开 KX-test'),
 ('A_GC','a5364669','20261128_grand_challenge_lowerlimb_cert_v1_summary.json','GC 下肢 7 段 5/6；C2 FAIL'),
 ('S6_16dev','caa0b526','20261128_s6_v3_3_blackout_break_refresh.summary.json','S6 v3.3 16/16 Dev；9 Held-Out 封存'),
 ('S7_v2','f02211c1','20261129_s7_v2_k2_core_fix.summary.json','S7-v2 Arm C 六旋转 F−R_K 1.00 mm；B/C 零 ≥10 kN 告警'),
 ('S8_prep','26fd9873','20261129_s8_prep_han_kxdev_and_k2_stress.summary.json','Han KX-dev 4 人冻结'),
 ('S8_stress','73a617ca','20261129_s8_prep_part2_han_k2_stress.summary.json','256 路压测；C 六旋转足底高度 3.93 mm / 位置 8.33 mm；C 零告警，B 保留 12 告警'),
 ('X3','bcff4e50','20261129_s8_core1_han_force_audit_and_closure.summary.json','X3 五门禁、四分流、单跳 M_X 与闭合账本完成'),
 ('X4_1','ce86a76b','20261129_s8_core2a_han_xpred_and_propagation.summary.json','X4.1 闭合 v2；step 属非平地道具'),
 ('X4_v2','521a797d','20261129_s8_core2a_v2_han_xpred_and_propagation.summary.json','需求先做 10 Hz 匹配滤波；保留历史 L 传播数字'),
 ('X4_v3','2cd76632','20261130_s8_core2a_v3_interior_cone_cv.summary.json','内接偏置锥；官方 CV 无有限赢家的结论保留'),
 ('X4_2','7d816ebe','20261130_s8_core2b_opencap_confirmation.summary.json','OpenCap 独立实验室确认；J 主力优先，非全指标合格赢家'),
 ('X5','45aff891','20261130_s9_load_gc_orthoload.summary.json','负荷定档为 evalkit 代理测得量；未获真实负荷资格'),
]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def git_bytes(commit, path):
    # --end-of-options avoids revision/filename disambiguation probes.
    return git('cat-file', 'blob', commit + ':' + path)


def reader(ref):
    if ref['kind'] == 'git' and not ref['current_copy_required']:
        return git_bytes(ref['commit'], ref['repo_path'])
    return Path(ref.get('path', str(ROOT / ref.get('repo_path', '')))).read_bytes()


def build(destination):
    require_runtime()
    assets, bykey = [], {}

    def bind_git(path, commit=BASE, current=True):
        key = (commit, path)
        if key in bykey:
            return bykey[key]
        raw = git_bytes(commit, path)
        if current and (ROOT / path).read_bytes() != raw:
            raise ValueError('frozen_worktree_changed: ' + path)
        ref = dict(id='g%04d' % len(assets), kind='git', repo_path=path,
                   commit=commit, sha256=digest(raw), current_copy_required=current)
        assets.append(ref); bykey[key] = ref
        return ref

    def bind_asset(ref, actor, authorized):
        # Check actor before constructing, resolving, hashing or opening paths.
        if actor not in authorized:
            raise PermissionError('actor_before_path_required')
        if Path(ref['path']).suffix.lower() not in ('.json', '.md', '.osim'):
            raise ValueError('metadata_or_model_only')
        key = ('file', ref['path'])
        if key not in bykey:
            verify(ref)
            row = dict(id='a%04d' % len(assets), kind='frozen_asset', actor=actor, **ref)
            assets.append(row); bykey[key] = row
        elif bykey[key]['sha256'] != ref['sha256']:
            raise ValueError('inconsistent_asset_reference')
        return bykey[key]

    stages, summaries = [], {}
    for sid, short, filename, label in STAGES:
        commit = git('rev-parse', short+'^{commit}').decode().strip()
        ref = bind_git(NOTES+filename, commit, current=False)
        display = bind_git(NOTES+filename)
        stages.append(dict(id=sid, commit=commit, accepted_evidence=ref['id'],
                           display_evidence=display['id'], label=label,
                           status='DEVELOPMENT_CONFIRMATION_COMPLETE_NOT_GLOBAL_QUALIFICATION'))
        if filename.endswith('.json'):
            summaries[sid] = json.loads(reader(display))

    # Entire accepted alignment code/config inventory, including frozen legacy
    # definitions for provenance. Inclusion does not authorize runtime imports.
    paths = git('ls-tree','-r','--name-only',BASE,'--','utils/motiogen/evalkit/alignment','config/evalkit_osim_alignment_v1','python/scripts').decode().splitlines()
    for path in paths:
        if (path.startswith('python/scripts/') and not Path(path).name.startswith(('s7_', 's8_', 's9_', 'osim_'))):
            continue
        if Path(path).suffix not in ('.py', '.json', '.html'):
            continue
        bind_git(path, current=not path.endswith(('active_architecture_v1.json', 'dashboard.html')))

    contract = read(ROOT/CFG/'a_to_k_skeleton_contract_v3_3.json')
    allowed = set(contract['development_projection_actors'])
    if len(allowed) != 16:
        raise ValueError('development_whitelist_denominator')
    han = {'han/s001','han/s002','han/s004','han/s006'}
    models = {'M_K_dev':[], 'M_K_Han_dev':[], 'M_X_Han_dev':[]}
    for name, registry, whitelist in (
            ('M_K_dev','k_actor_registry_v3_3.json',allowed),
            ('M_K_Han_dev','han_kxdev_k_actor_registry_v1.json',han)):
        rows = read(ROOT/CFG/registry)['actors']
        for row in rows:
            actor = row['actor_id']
            if actor not in whitelist:
                continue  # No path access, even a stat, for excluded identities.
            receipt = bind_asset(row['receipt'], actor, whitelist)
            doc = read(row['receipt'])
            if doc['actor_id'] != actor:
                raise ValueError('receipt_actor_mismatch')
            refs = {key:bind_asset(doc[key],actor,whitelist)['id']
                    for key in ('m_k_actor','m_a_native','head_neck_attachment','mapping','base_model','model_contract') if key in doc}
            for key in ('cache_receipt','freeze'):
                if key in row:
                    refs[key] = bind_asset(row[key],actor,whitelist)['id']
            models[name].append(dict(actor=actor, receipt=receipt['id'], assets=refs))
    for row in read(ROOT/CFG/'s8_core1_mx_registry_v1.json')['actors']:
        actor = row['actor_id']
        if actor not in han:
            raise PermissionError('Han_whitelist_before_MX')
        refs = {k:bind_asset(row[k],actor,han)['id'] for k in ('parent','model','receipt')}
        models['M_X_Han_dev'].append(dict(actor=actor, assets=refs,
            target_mass_kg=row['target_mass_kg'], derived_mass_kg=row['derived_mass_kg'],
            native_FK_max_m=row['native_FK_max_m'], native_FK_poses=row['native_FK_poses']))

    # X4.2 and X5 model definitions and compact provenance also remain frozen.
    # Never follow the raw files listed inside their evidence manifests.
    oc={'opencap/subject'+s for s in ('3','4','5','9','10','11')}
    models['OpenCap_confirmation']=[]
    for row in summaries['X4_2']['model_audits']:
        source=row['source'];actor=source['actor_id']
        if actor not in oc:raise PermissionError('OpenCap_identity_before_model')
        models['OpenCap_confirmation'].append(dict(actor=actor,model=bind_asset(source['model'],actor,oc)['id']))
    gc={'grand_challenge/'+s for s in ('1','3','4','5','6')}
    for ref in summaries['X5']['receipts']:
        bind_asset(ref,'metadata/X5',{'metadata/X5'})
    registry=next(r for r in summaries['X5']['receipts'] if r['path'].endswith('/models_gauge_v2/registry.json'))
    models['GC_load_proxy']=[]
    for row in read(registry):
        actor='grand_challenge/'+row['competition']
        if actor not in gc:raise PermissionError('GC_identity_before_model')
        refs={k:bind_asset(row[k],actor,gc)['id'] for k in ('freeze','model','model_contract','provenance')}
        proof=read(row['provenance'])
        refs['source']=bind_asset(proof['source'],actor,gc)['id']
        models['GC_load_proxy'].append(dict(actor=actor,assets=refs))

    metrics = []
    def metric(name, source, path, unit, scope):
        ref = next(x['display_evidence'] for x in stages if x['id']==source)
        metrics.append(dict(id=name, source=source, evidence=ref, pointer=path,
                            value=pointer(summaries[source],path), unit=unit, scope=scope))
    metric('S7_C_rotation_F_minus_RK','S7_v2',['v2','actor_clusters',4,'actor_median_metrics','R_K','position_mm','rms'],'mm','16 演员、192 路；演员中位聚合，非全帧池化')
    metric('S7_C_rotation_alerts','S7_v2',['v2','actor_clusters',4,'residual_alarm_routes'],'routes','Arm C 六旋转；≥10 kN')
    metric('S8_C_rotation_sole_height','S8_stress',['clusters',10,'metrics','R_A','standing_foot_height_mm','rms'],'mm','4 演员、96 路；62,084 有效足高值；相对 R_A')
    metric('S8_C_rotation_F_minus_RK','S8_stress',['clusters',10,'metrics','R_K','position_mm','rms'],'mm','4 演员、96 路；1,693,170 有效位置值')
    for family in ('walking','squats','DJ'):
        metric('OpenCap_'+family+'_closure','X4_2',['closure',family,'lp10','force_rms_bw','mean'],'BW','原试次等权均值；10 Hz；n='+str(summaries['X4_2']['closure'][family]['lp10']['records']))
    for kernel in ('legacy_0','minimum_joint_moment_temporal_0.0001'):
        for key,unit in (('foot_force_vector_rmse_bw','BW'),('foot_cop_planar_rmse_m','m')):
            path=['prediction',kernel,'all','five_metrics',key]
            n=pointer(summaries['X4_2'],path+['n'])
            metric('OpenCap_'+kernel+'_'+key,'X4_2',path+['mean'],unit,'94 原试次；有效记录 n='+str(n)+'；缺失保留')
    for i, row in enumerate(summaries['X5']['knee_by_subject_family']):
        if row['subject']=='JW' and row['family']=='squat':
            for key,unit in (('pearson_r','r'),('rmse_bw','BW')):
                metric('JW_squat_'+row['chain']+'_'+key,'X5',['knee_by_subject_family',i,'successful_common','axial',key,'mean'],unit,'JW 单条深蹲，四链共同成功样本；轴向代理')
    for key in ('patient_days','qualified_baselines','scorable'):
        metric('Ortho_'+key,'X5',['OrthoLoad',key],'count','869 VBR / 1,221 元记录；352 fixator 未使用')

    dependencies = [dict(path=r['repo_path'],commit=r['commit'],sha256=r['sha256']) for r in assets if r['kind']=='git' and r['commit']==BASE]
    heldout = [r['actor_id'] for r in contract['allowlist'] if r['partition']=='heldout_test']
    protocol = dict(schema='kx2-blind-unsealing-protocol-v1', status='SEALED_PENDING_USER_SIGNATURE',
        execution_authorized=False, approval=dict(required=True,signature=None,
            requirement='用户明确签署本文件 SHA-256 与 KX1 清单 SHA-256 后另起 KX2；KX1 不执行解锁'),
        tracks={
            'A':dict(actors=heldout, arms=['B_fixed_template','C_frozen_actor'],
                degradation_methods=read(ROOT/CFG/'s7_k2_fixed_actor_v2.json')['methods'],
                projection='S6 v3.3 g1_locked_causal；黑屏/瞬移断口复位；每演员一次冻结 M_K_actor',
                solver='S7-v2 K2.0 unchanged; zero tuning; original native clock + PCHIP evaluation clock',
                outputs=['F_minus_RK_RMS','standing_sole_height_RMS_P95','native_and_PCHIP_10kN_alert','OSIM_FK_roundtrip','convergence_and_failure_denominators'],
                alerts=dict(residual_N_greater_equal=10000, no_clipping=True),
                failure_policy='所有演员/动作/帧/失败与无效区间分母入账；不得按误差重选'),
            'B':dict(actors=['han/s003','han/s005','han/s007'],
                steps=['MK_and_single_hop_MX','five_force_gates_fourway_ledger','RK_Xgold_closure_v2','frozen_J_and_L','FK_three_chains','floating_penetration_discrimination'],
                kernels={'J':dict(family='minimum_joint_moment_temporal',weight=.0001),'L':dict(family='legacy',weight=0.)},
                force_gates=['strict_unloaded_baseline_drift','static_DC_mass_ledger','sign_unit_axes','COP_bone_optical_hulls','complete_event_impulse_momentum'],
                ledger=['dirty_data','incomplete_observation','repaired_engineering','model_metadata_limits'],
                chains=['R_K+X_gold','F_K+X_gold','F_K+X_pred[J]','F_K+X_pred[L]'],
                defects_cm=[2,3,5], geometry_penetration_threshold_m=.025,
                residual_thresholds_BW=[.06,.42,.50], output_tables=['residual_AUROC_empirical_cross_actor_FP_FN','joint_clean_FP_floating_penetration_FN'],
                mass='Table 2 independently fixed; never infer or tune mass from GRF; single-hop M_X only',
                gate_rules='X3 unchanged with X4.1 step non-flat prop reclassification; no relaxed rules',
                incomplete_support='three-state unknown stays missing; chairs/steps/hand support excluded with reasons')},
        single_attempt=dict(retune_from_blind_feedback=False,replace_failed_samples=False,honest_FAIL_preserved=True,
            execution='Freeze input/source ledger once; deterministic actor/trial order; infrastructure retries only reuse identical hashes and keep every failed attempt; no scientific rerun for a better outcome',
            benchmark_degradations='Apply eight frozen degradation definitions to Track A K heldout motions; NEVER read Benchmark heldout task rows'),
        preserved_seals=dict(benchmark_eight_baseline_task_rows='SEALED_AFTER_KX2',Grouvel='SEALED',LAAS='SEALED'),
        scientific_invariants=dict(parameter_changes_after_unsealing=False,knee_max_degrees=140,subtalar='locked',
            head_neck='independent attachment, no new inertial body',evaluation='PCHIP',q_domain='native legal domain before ID; do not clip filtered excursions',
            force_filter='250 Hz, fourth-order 10 Hz sosfiltfilt; identical q/wrench operator within eligible continuous segments; no postfilter on cone output',
            f_floor_BW=.005,mu=.8,tau0_s=.02,Fn_nonpositive='zero total output; missing COP retains infinite penalty',
            metrics='TARGETS and strict pass unchanged; no finite-winner fallback promotion',
            ergo='six rotation native unclipped readout; two position representations excluded',force_eligible=False,X_qualified=False),
        prior_exposure_disclosure='K heldout means held out from K development; Phase A admission metadata exists. Han 3 actors have historical Phase A calibration, but no KX force/propagation opening here. This is not a claim of never having observed any Phase A metadata.',
        frozen_dependencies=dependencies)
    validate_protocol(protocol)
    protocol_ref = write(destination/'kx2_blind_unsealing_protocol_v1.json',protocol)
    claims = dict(
        physics=dict(wording='双实验室真人测力台支撑的残余力/接触外力开发与确认证据；最终留出盲测待签发',
            authorities=['Han 2000 Hz 五块 Type-4 板','OpenCap 独立实验室 6/7 scoped A；认证 subject3/4/5/9/10/11'],
            PHC_UHC=dict(status='REMOVED_AS_HUMAN_PHYSICS_JUDGE',reason='SMPL 方块/胶囊碰撞几何、质量/惯量分布、关节与接触模型和控制器奖励均是模拟器假设；策略稳定或无穿透不构成人体牛顿—欧拉/测力台真值，不能替代双实验室实测外力。'),
            limits=['双支撑总 wrench 存在六维脚间分配零空间','恒定穿地主要依靠 0.025 m 几何判据；不可声称残余力检出全部穿地','DJ 高冲击受 10 Hz 带宽限制；36 条均值残余 0.687 BW','Han v3 官方 CV 无有限赢家；OpenCap 严格全指标通过 0；J 是用户冻结研究优先内核','历史 v2 0.0211/0.0177 BW 为 L 的六旋转/两位置传播结果，不转称 J 实测结果']),
        load=dict(wording=LOAD_CLAIM,scope='膝接触力/腿部肌肉用力/L5-S1 均为标准模型代理；无个人真实负荷资格',
            limits=['JW 深蹲轴向波形 r≈0.93–0.96，仅单记录共同成功样本；不代表绝对幅度准确','误差三段：reference+gold 基础模型/测量适配；degraded+gold 的 K 增量；degraded+J/L 的外力增量。增量不是因果识别，不把全部基线误差归于共收缩或 X_pred','四受试者七试次面板中仅 JW/PS 两记录提供 2,043 评分样本；没有窗口通过全部预登记界限','OrthoLoad 72 患者日、0 合格同日安静站立基线；ρ 不可评分，不声称 L5/S1 绝对真值','保留 X5 初次安装目录 opensim.log write-open 历史事件；KX1 不抹除旧审计']),
        ergonomics=dict(wording='架构②：六旋转原生无截断角度校验；两位置投影 excluded',
            limits=['自动角度/公式/FK 校验不等于人工专家 RULA/REBA 打分验证','膝≤140°与 subtalar 锁定及躯干/头部惯性近似不变；不授予解剖骨真值']))
    manifest = dict(schema='kx1-full-chain-freeze-manifest-v1',accepted_base_commit=BASE,
        state=dict(development_confirmation='COMPLETE',KX2='SEALED_PENDING_USER_SIGNATURE',heldout_reads=0,
                   force_eligible=False,X_qualified=False,A_qualified=False,inertia_verified=False),
        stages=stages,models=models,assets=assets,metrics=metrics,claims=claims,
        kernels=dict(primary=dict(id='J',family='minimum_joint_moment_temporal',weight=.0001),
            control=dict(id='L',family='legacy',weight=0.),f_floor_BW=.005,mu=.8,tau0_s=.02,output_postfilter_passes=0,
            decision='User final KX1 decision after X4.2; preserves original pre-confirmation manifest bytes and historical official CV conclusions'),
        KX2_protocol=dict(repo_path=CFG+'kx2_blind_unsealing_protocol_v1.json',sha256=protocol_ref['sha256']),
        verification_scope=dict(direct='Every listed code/config/summary/receipt/model SHA; historical Git blobs and unchanged current scientific files',
            transitive='Raw C3D/NPZ/trajectories are bound by existing hashed receipts, not reopened or rehashed in KX1',
            scientific_pipeline_runs=0,native_ID_production_runs=0,K2_production_runs=0,
            excluded='No heldout actor receipt/model/payload traversal; no benchmark task rows; synthetic/regression unit tests are not scientific production reruns'))
    proof = verify_manifest(manifest,reader,git_bytes)
    verified_metrics(manifest,summaries)
    manifest_ref = write(destination/'kx1_full_chain_freeze_manifest_v1.json',manifest)
    dashboard = dict(schema='dashboard-closure-v2',manifest=dict(repo_path=CFG+Path(manifest_ref['path']).name,sha256=manifest_ref['sha256']),
        protocol=dict(repo_path=CFG+Path(protocol_ref['path']).name,sha256=protocol_ref['sha256']),
        summaries={s['id']:dict(repo_path=NOTES+fn,sha256=next(a['sha256'] for a in assets if a['id']==s['display_evidence']))
                   for s,(_,_,fn,_) in zip(stages,STAGES) if fn.endswith('.json')},
        security='Metadata-only pinned JSON; every refresh rehashes bytes; never follow model/trajectory references',
        host='127.0.0.1',isolated_port=8879,old_port_untouched=8768)
    dashboard_ref=write(destination/'dashboard_closure_v2.json',dashboard)
    write(destination/'verification.json',dict(**proof,manifest=manifest_ref,protocol=protocol_ref,dashboard=dashboard_ref,
        model_denominators={k:len(v) for k,v in models.items()},metrics_bound=len(metrics),scientific_recomputations=0))
    print(json.dumps(dict(**proof,metrics=len(metrics),manifest=manifest_ref,dashboard=dashboard_ref),ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',default='build_01');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:
        m=read(ROOT/CFG/'kx1_full_chain_freeze_manifest_v1.json')
        print(json.dumps(verify_manifest(m,reader,git_bytes)),flush=True)
    else:
        if not a.build.replace('_','').isalnum():raise ValueError('build_name')
        build(OUT/a.build)


if __name__=='__main__':main()
