"""Chinese X4.1 audit: full denominators, locked tests, CV and defect evidence."""
import collections,json
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_math import auc,lowpass,runs
from motiogen.evalkit.alignment.core.s8_core1_math import describe
from motiogen.evalkit.alignment.core.s8_core2a_predict import GRID,FAMILIES
from motiogen.evalkit.alignment.core.s8_core2a_metrics import TARGETS
from s8_core2a_predict import key

TITLE='20261129_s8_core2a_han_xpred_and_propagation'


def average(values):
    v=[x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def metrics_table(rows,name,band,kind,family=None):
    rows=[r for r in rows if family is None or r['family']==family]
    scores=[r['scores'][name][band][kind] for r in rows]
    return dict(records=len(rows),frames=sum(s['frames'] for s in scores),
        strict_pass=sum(s['record_pass'] for s in scores),complete_event_records=sum(s['event_coverage_complete'] for s in scores),
        failed_frames=sum(s['failed_frames'] for s in scores),
        metric_record_medians={k:float(np.median(v)) if (v:=[s['values'][k] for s in scores if s['values'][k] is not None]) else None for k in TARGETS},
        metric_record_denominators={k:sum(s['values'][k] is not None for s in scores) for k in TARGETS},
        total_force_record_mean_bw=average([s['total_force_rmse_bw'] for s in scores]),
        total_moment_record_mean_bwh=average([s['total_moment_rmse_bwh'] for s in scores]))


def v1_comparison(native,old_summary):
    by={r['motion_id']:r for r in native};paired=recall=lost=recovered=0;differences={b:[] for b in ('raw','lp6','lp10','lp15')}
    old_names={'raw':'unfiltered_antialias','lp6':'lp6','lp10':'lp10','lp15':'lp15'}
    records=[]
    for old in old_summary['records']:
        n=by[old['motion_id']];base=X3/old['actor_id'].replace('/','__')/'closure'/old['motion_id'];r=read(base/'result.json')
        with np.load(r['paired_support']['path'],allow_pickle=False) as a:mask=a['paired_support']
        with np.load(n['arrays']['path'],allow_pickle=False) as a:
            good=a['eligible'];t=a['time']
            # Use the immutable v1 support itself. V2 intentionally changes
            # step/prop observability, so reconstructing from v2 would erase
            # the historical denominator before computing recall.
            with np.load(r['branches']['unfiltered_antialias']['arrays']['path'],allow_pickle=False) as z:support=z['comparison_support']
            assert int(support.sum())==r['branches']['unfiltered_antialias']['comparison_support_frames']
            paired+=int(mask.sum());recall+=int(np.sum(mask&good));lost+=int(np.sum(support&~mask));recovered+=int(np.sum(support&~mask&good))
            local={};bw=ANTHRO[n['actor_id']][0]*9.80665
            for band,prior in old_names.items():
                with np.load(r['branches'][prior]['arrays']['path'],allow_pickle=False) as z:before=z['linear_residual_N'][mask&good]/bw
                after=(a['required_'+band][:,:3]-a['gold_'+band][:,:,:3].sum(1))[mask&good]/bw
                local[band]=dict(frames=len(after),old_rms=float(np.sqrt(np.mean(np.sum(before**2,axis=1)))) if len(after) else None,
                    new_rms=float(np.sqrt(np.mean(np.sum(after**2,axis=1)))) if len(after) else None,
                    difference_rms=float(np.sqrt(np.mean(np.sum((after-before)**2,axis=1)))) if len(after) else None)
                differences[band].append(local[band])
            records.append(dict(actor_id=n['actor_id'],motion_id=n['motion_id'],comparisons=local,
                v2_nonflat_prop=n['prop'],historical_paired_not_retained=int(np.sum(mask&~good)),historical_loss_not_recalled=int(np.sum(support&~mask&~good))))
    def pooled(rows,key):
        total=sum(r['frames'] for r in rows)
        return float(np.sqrt(sum(r['frames']*r[key]**2 for r in rows if r['frames'])/total)) if total else None
    return dict(X3_paired_frames=paired,retained_paired_frames=recall,X3_domain_common_loss_frames=lost,recovered_loss_frames=recovered,
        branches={b:{k:pooled(v,k) for k in ('old_rms','new_rms','difference_rms')} for b,v in differences.items()},records=records,
        q_filter_and_wrench_filter_not_mathematically_equivalent=True,derivative_v1='gradient twice',derivative_v2='registered five-point polynomial')


def source_pool(native,family,branch):
    rows=[r for r in native if r['family']==family and r['scored_frames']]
    n=sum(r['branches'][branch]['frames'] for r in rows)
    def rms(name):return float(np.sqrt(sum(r['branches'][branch][name]['rms']**2*r['branches'][branch]['frames'] for r in rows)/n)) if n else None
    return dict(records=len(rows),frames=n,force_rms_bw=rms('force'),world_origin_moment_rms_bwh=rms('moment'),
        vertical_dc_bw=sum(r['branches'][branch]['vertical_dc']*r['branches'][branch]['frames'] for r in rows)/n if n else None)


def chain_table(records):
    result={}
    for group,labels in [('six_rotation',('ardy','chois','closd','dart','kimodo','primal')),('position_only',('motionlcm','omnicontrol'))]:
        rows=[r for r in records if r['label'] in labels];result[group]={}
        for band in ('raw','lp10'):
            n=sum(r['chains'][band]['R_K_X_gold']['frames'] for r in rows)
            pooled={k:[] for k in ('R_K_X_gold','F_K_X_gold','F_K_X_pred')}
            for r in rows:
                if not r['chains'][band]['R_K_X_gold']['frames']:continue
                bw=ANTHRO[r['actor_id']][0]*9.80665
                with np.load(r['arrays']['path'],allow_pickle=False) as a:
                    valid=a['three_chain_support'];cutoff=10. if band=='lp10' else None
                    ref,_=lowpass(a['reference_required'],valid,cutoff);fk,_=lowpass(a['required_common_grid'],valid,cutoff)
                    gold,_=lowpass(a['gold_raw'],valid,cutoff);pred=a['conditional_prediction_'+band]
                    for label,demand,w in (('R_K_X_gold',ref,gold),('F_K_X_gold',fk,gold),('F_K_X_pred',fk,pred)):
                        pooled[label].append(np.linalg.norm((demand[:,:3]-w[:,:,:3].sum(1))[valid],axis=1)/bw)
            result[group][band]=dict(routes=len(rows),frames=n,unique_windows=len({r['window_id'] for r in rows}),
                native_hz=sorted(set(round(r['native_hz'],6) for r in rows)),
                force_rms_bw={chain:float(np.sqrt(sum(r['chains'][band][chain]['force']['rms']**2*r['chains'][band][chain]['frames'] for r in rows if r['chains'][band][chain]['frames'])/n)) if n else None
                    for chain in ('R_K_X_gold','F_K_X_gold','F_K_X_pred')},
                route_P95_mean_bw={chain:average([r['chains'][band][chain]['force']['p95'] for r in rows]) for chain in ('R_K_X_gold','F_K_X_gold','F_K_X_pred')},
                force_p95_bw={chain:float(np.percentile(np.concatenate(v),95)) if v else None for chain,v in pooled.items()},
                estimated_force_rmse_record_mean_bw=average([r['predicted_foot_force_rmse_bw'][band] for r in rows]))
    return result


def defect_table(records):
    pooled=collections.defaultdict(list)
    for r in records:
        group='R_K' if r['label']=='R_K' else 'F_K_position' if r['label'] in ('motionlcm','omnicontrol') else 'F_K_six_rotation'
        for c in r['cases']:pooled[(group,r['actor_id'],r['window_id'],c['case'])].append(c)
    windows=[]
    for (group,actor,window,case),rows in pooled.items():
        scores=[r['residual_force_rms_bw'] for r in rows]
        score=float(np.sqrt(np.mean(np.square(scores)))) if all(v is not None for v in scores) else None
        frames=sum(r['frames'] for r in rows)
        windows.append(dict(group=group,actor_id=actor,window_id=window,case=case,score=score,methods=len(rows),
            failed_frames=sum(r['failed_frames'] for r in rows),frames=frames,
            combined_frame_positive_rate=sum(r['combined_positive_frames'] for r in rows)/frames if frames else None,
            geometry_frame_positive_rate=sum(r['geometry_positive_frames'] for r in rows)/frames if frames else None))
    result={}
    for group in ('R_K','F_K_six_rotation','F_K_position'):
        controls=[r for r in windows if r['group']==group and r['case']=='control'];negative=[r['score'] for r in controls if r['score'] is not None]
        result[group]=dict(control_windows=len(controls),scored_control_windows=len(negative),clean_scores=describe(negative),cases={})
        for case in ('up_2cm','up_3cm','up_5cm','down_2cm','down_3cm','down_5cm'):
            rows=[r for r in windows if r['group']==group and r['case']==case];positive=[r['score'] for r in rows if r['score'] is not None]
            operating={};cv={}
            for fp in (.05,.08):
                threshold=float(np.quantile(negative,1-fp,method='higher')) if negative else None
                operating[str(fp)]=dict(threshold_bw=threshold,actual_FP=float(np.mean(np.array(negative)>threshold)) if negative else None,
                    FN=float(np.mean(np.array(positive)<=threshold)) if positive and threshold is not None else None)
                false=[];miss=[];folds=[]
                for actor in ACTORS:
                    training=[r['score'] for r in controls if r['actor_id']!=actor and r['score'] is not None]
                    clean=[r['score'] for r in controls if r['actor_id']==actor and r['score'] is not None]
                    defect=[r['score'] for r in rows if r['actor_id']==actor and r['score'] is not None]
                    if not training:continue
                    th=float(np.quantile(training,1-fp,method='higher'));false.extend([v>th for v in clean]);miss.extend([v<=th for v in defect])
                    folds.append(dict(test_actor=actor,training_control_windows=len(training),threshold_bw=th,test_clean=len(clean),test_defect=len(defect)))
                cv[str(fp)]=dict(actual_FP=float(np.mean(false)) if false else None,FN=float(np.mean(miss)) if miss else None,folds=folds)
            result[group]['cases'][case]=dict(windows=len(rows),scored_windows=len(positive),scores=describe(positive),AUROC=auc(negative,positive),
                empirical_ROC=operating,clean_actor_crossfit_threshold=cv,failed_frames=sum(r['failed_frames'] for r in rows),
                combined_geometry_judge_clean_FP=average([r['combined_frame_positive_rate'] for r in controls]),
                combined_geometry_judge_FN=1-average([r['combined_frame_positive_rate'] for r in rows]) if any(r['combined_frame_positive_rate'] is not None for r in rows) else None)
    return dict(groups=result,window_scores=windows,unit='one actor x frozen window; six/two methods pooled within window, not independent replicates',
        selection_exposure='X_pred family/weight selected on Han development, not independent external validation; defect labels never select method or thresholds')


def main():
    install_guard();reg=read(OUT/'registration.json');plan=read(OUT/'execution_plan.json');native=[]
    for row in reg['records']:native.append(read(OUT/row['actor_id'].replace('/','__')/'native'/row['motion_id']/'result.json'))
    scored=[read(r) for r in read(OUT/'scoring_registry.json')['records']]
    propagation=[read(r) for actor in ACTORS for r in read(OUT/actor.replace('/','__')/'propagation/index.json')['records']]
    sensitivity=[read(r) for actor in ACTORS for r in read(OUT/actor.replace('/','__')/'sensitivity/index.json')['records']]
    ledgers=[read(r) for r in read(OUT/'interface_registry.json')['records']]
    old=read(X3/'20261129_s8_core1_han_force_audit_and_closure.summary.json');cv=read(OUT/'cross_validation.json')
    science=read(OUT/'scientific_acceptance_v2.json')
    access=read(OUT/'access_acceptance.json');tests=read(OUT/'tests/accepted_tests_v2.json');physics=read(OUT/'physics_constraints.json')
    comparison={key(f,w):{band:{kind:metrics_table(scored,key(f,w),band,kind) for kind in ('all','single','double')} for band in ('raw','lp10')} for f,w in GRID}
    families={key(f,w):{family:metrics_table(scored,key(f,w),'lp10','all',family) for family in ('static','walk','squat','jump','other')} for f,w in GRID}
    fold_by_actor={f['test_actor']:f for f in cv['folds']};oof={}
    for family in FAMILIES:
        rows=[{**r,'scores':{family:r['scores'][key(family,fold_by_actor[r['actor_id']]['choices'][family]['selected_weight'])]}} for r in scored]
        oof[family]={band:{kind:metrics_table(rows,family,band,kind) for kind in ('all','single','double')} for band in ('raw','lp10')}
    physics_rows=[r['pure_physics_demand10'] for r in scored];physics_n=sum(r['frames'] for r in physics_rows)
    physics_diagnostic=dict(records=len(scored),frames=physics_n,
        force_rms_bw=float(np.sqrt(sum(r['force']['rms']**2*r['frames'] for r in physics_rows if r['frames'])/physics_n)),
        fixed_world_origin_moment_rms_bwh=float(np.sqrt(sum(r['moment']['rms']**2*r['frames'] for r in physics_rows if r['frames'])/physics_n)),
        raw_then_matched_scores={band:metrics_table(scored,'physics_0',band,'all') for band in ('raw','lp10')})
    coverage=[{k:r[k] for k in ('actor_id','window_id','motion_id','family','source_eligible_frames','common_kinematic_frames')} for r in propagation if r['label']=='R_K']
    fk_receipts=[read(Path(r['arrays']['path']).parent/'native_receipt.json') for r in propagation if r['label']!='R_K']
    maximums={}
    for row in physics['records']:
        for name,v in row['checks'].items():
            target=maximums.setdefault(name,{k:0. for k in v if k!='frames'})
            for k in target:target[k]=max(target[k],v[k])
    fourflow={str(k):dict(records=sum(k in r['bucket_flags'] for r in ledgers),
        frames=sum(i['optical_end_exclusive']-i['optical_start'] for r in ledgers for i in r['intervals'] if k in i['issue_buckets'])) for k in (1,2,3,4)}
    summary=dict(schema='s8-core2a-summary-v1',baseline='bcff4e50',source_records=len(native),frozen_R_K_records=245,frozen_R_K_frames=936416,
        source_frames=sum(r['source_frames'] for r in native),v2_frames=sum(r['scored_frames'] for r in native),
        v2_records=sum(r['scored_frames']>0 for r in native),domain_overshoot_frames=sum(r['domain_overshoot_frames'] for r in native),
        native_failure_frames=sum(r['native_failure_frames'] for r in native),max_native_balance_identity_error=max(r['native_balance_identity_error_max'] for r in native),
        identity_short_filter_segments=sum(x['frames']<3 for r in native for x in r['segments']),
        identity_short_filter_frames=sum(x['frames'] for r in native for x in r['segments'] if x['frames']<3),
        old_hard_conflict_frames=sum(r['old_hard_conflict_frames'] for r in ledgers),new_hard_conflict_frames=sum(r['new_hard_conflict_frames'] for r in ledgers),
        step_reclassified_frames=sum(r['step_reclassified_frames'] for r in ledgers),four_flow=fourflow,
        walk=[{k:r[k] for k in ('actor_id','motion_id','scored_frames','segments','branches')} for r in native if r['family']=='walk'],
        closure={family:{band:source_pool(native,family,band) for band in ('raw','lp6','lp10','lp15')} for family in ('static','walk','squat','jump','other')},
        X3_comparison=science['X3_comparison'],execution_plan=plan,comparison=comparison,by_family=families,out_of_fold_metrics=oof,
        pure_physics_diagnostic=physics_diagnostic,
        measured_execution={phase:read(OUT/(phase+'_execution.json')) for phase in ('native','predict','propagation','sensitivity')},
        cv={k:v for k,v in cv.items() if k!='out_of_fold_rows'},physics_constraint_maxima=maximums,
        sensitivity={label:dict(records=len(sensitivity),force_record_mean_bw=average([r['scores'][label]['lp10']['values']['foot_force_vector_rmse_bw'] for r in sensitivity]),
            strict_pass=sum(r['scores'][label]['lp10']['record_pass'] for r in sensitivity)) for label in ('mu_0.5','mu_1.2','bone_mu_0.8')},
        propagation=science['propagation'],defects=science['defects'],propagation_routes=len(propagation),
        propagation_window_coverage=coverage,
        frozen_FK_native_audit=dict(routes=len(fk_receipts),native_failure_frames=sum(len(r['failures']) for r in fk_receipts),
            retained_input_domain_warning_frames=sum(r['input_domain_warning_frames_retained'] for r in fk_receipts)),
        raw_native_rates_hz=sorted(set(round(r['native_hz'],6) for r in propagation)),
        tests=tests,access={k:v for k,v in access.items() if k!='traces'},trace_files=len(access['traces']),
        candidate=read(ROOT/'config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v1.json'),
        business_conclusion=dict(reliable_2_or_3_cm_threshold_demonstrated=False,
            reason='Constant penetration remains dynamically balanceable; all signed amplitudes and both baseline groups must be considered. Small development sample and 4 unobservable chair windows prevent a reliability claim.',
            historical_raw_agreement_demonstrated=False,external_confirmation_run=False),
        source_ledger=[{k:r[k] for k in ('actor_id','motion_id','family','source_frames','scored_frames','native_failure_frames','domain_overshoot_frames')} for r in native],
        receipts={n:asset(OUT/n) for n in ('registration.json','execution_plan.json','cross_validation.json','scoring_registry.json',
            'interface_registry.json','physics_constraints.json','rigid_shoe_attachments.json','scientific_acceptance_v2.json','visual_review.json','visual_review_3d_v2.json','access_acceptance.json','final_manifest_v2.json')},
        external_lock=True,**FLAGS)
    text=json.dumps(summary,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
    if len(text.encode())>=500000:raise ValueError('compact_summary_exceeds_500KB')
    path=OUT/(TITLE+'.summary.json')
    if path.exists() and path.read_text()!=text:raise FileExistsError('immutable summary')
    if not path.exists():path.write_text(text)
    report(summary)
    print('Final summary',len(text.encode()),'bytes; source frames',summary['v2_frames'],flush=True)


def fmt(v):return 'N/A' if v is None else f'{v:.4f}'


def report(s):
    lines=['# S8-Core.2a / X4.1：闭合算子 v2、Han X_pred 与缺陷分辨力','',
        '范围仅 Han s001/s002/s004/s006。外部数据保持 external_lock；冻结 M_K_actor、M_X 与 K2.0 权重均未修改，未重跑 K2.0。候选仅待用户审阅签发，force_eligible=false、X_qualified=false。','',
        '**业务结论：本轮不能把悬空与穿地共同的可靠分辨门限宣布推进到 2 cm 或 3 cm。** 六旋转 F_K 在 12 个可评分开发窗上，+2/+3/+5 cm 的 AUROC 为 0.6806/0.9375/1.0000；经验 FP=0 时 FN 为 66.7%/16.7%/0%。−2/−3/−5 cm 的 FN 均为 100%。跨演员干净窗定阈值后实际 FP=8.33%，没有验证严格的 5%/8% 误杀保证。四个 chair 窗保留但不能评分。','',
        f"证据根：`{OUT}`。保留 {s['source_records']} 条来源 / {s['source_frames']:,} 光学帧、245 条冻结 R_K / 936,416 帧；所有重产出、失败历史与跟踪在外盘。",'',
        '## 闭合算子 v2 与来源分母','',
        f"step 道具归观测不完备：硬冲突从 {s['old_hard_conflict_frames']:,} 降至 {s['new_hard_conflict_frames']:,} 帧，明确重分类 {s['step_reclassified_frames']:,} 帧；未删除来源行或更改 X3 证据。",'',
        '| 分流（多标签，不能相加） | 记录 | 光学帧 |','|---|---:|---:|']
    for k,name in [('1','真脏/硬冲突'),('2','观测不完备/道具'),('3','工程适配'),('4','模型/元数据限制')]:lines.append(f"| {name} | {s['four_flow'][k]['records']} | {s['four_flow'][k]['frames']} |")
    c=s['X3_comparison']
    lines+=['',f"v2 评分 {s['v2_records']} 条 / {s['v2_frames']:,} 帧，domain_overshoot={s['domain_overshoot_frames']}，原生失败 {s['native_failure_frames']}。X3 共同帧 {c['X3_paired_frames']:,} 中保留 {c['retained_paired_frames']:,}；此前共同分母损失 {c['X3_domain_common_loss_frames']:,} 帧中召回 {c['recovered_loss_frames']:,}。",'',
        '21 万帧召回达到 210,999/210,999（100%）；原共同帧减少的 6 帧全部来自 s001_20220513_step_2 的非平地道具重分类，保留其历史行与原因，不把它们静默剔除。', '',
        '原生合法 q 不滤波、不裁剪。按历史 X 协议使用五点物理时间多项式求导，整段先算原生需求 wrench 和 21 个非地面关节的三维子树净矩，再在完整外力段内匹配滤波。总需求由原生逐体加速度合成，另与原生根部 ID 核验；最大差 '+format(s['max_native_balance_identity_error'],'.3e')+' SI。根部广义力与关节矩数组完整保存。',
        '', '所有滤波力矩统一在固定世界原点。内部 Y-up；实验室 Z-up=[X,−Z,Y]。角残余表的参考点明确为世界原点，不能与 X3 盆骨原点的角残余直接混比。主带宽 10 Hz，四阶 Butterworth、sosfiltfilt，padlen=min(15,N−1)，N<3 保留原值并登记；2000→250 Hz 使用段内反射抗混叠。无跨 unknown 滤波，无力比值滤波。',
        '', f"短段保留反射边缘，属于边界敏感的诊断召回。全量有 {s['identity_short_filter_segments']} 段 / {s['identity_short_filter_frames']} 帧长度不足 3，按协议保留原值、登记为 identity-short 未分辨；逐段边界见 native 收据。步行最长连续段为 24–46 帧（所有步行段最短 9 帧），不足以提供稳健长窗频谱或独立滤波上下文，不能把召回本身称为资格通过。",
        '', '| 动作族/分支 | 记录/帧 | 线性 RMS BW | 竖直 DC BW | 世界原点角 RMS BW·H |','|---|---:|---:|---:|---:|']
    for family,branches in s['closure'].items():
        for band,v in branches.items():lines.append(f"| {family}/{band} | {v['records']}/{v['frames']} | {fmt(v['force_rms_bw'])} | {fmt(v['vertical_dc_bw'])} | {fmt(v['world_origin_moment_rms_bwh'])} |")
    lines+=['','| X3 共同帧分支 | X3 RMS BW | v2 RMS BW | 配对差 RMS BW |','|---|---:|---:|---:|']
    for band,v in c['branches'].items():lines.append(f"| {band} | {fmt(v['old_rms'])} | {fmt(v['new_rms'])} | {fmt(v['difference_rms'])} |")
    lines+=['','10 Hz 配对 pooled RMS 从 0.05575 变为 0.05443 BW，但逐帧差仍为 0.01769 BW。raw 从 0.23220 增至 0.76558 BW，不能称为两版全带宽高度一致。同算子对 wrench 的线性等价性由测试验证；非线性 q→ID 运算不与低通交换，且 X3 的二次 gradient 与本轮预登记五点导数有不同高频增益。没有通过事后改变求导或滤波制造一致性。','',
        '| 步行来源 | 合格帧 | 段数/最长段 | raw RMS | 6 Hz | 10 Hz | 15 Hz |','|---|---:|---:|---:|---:|---:|---:|']
    for r in s['walk']:lines.append(f"| {r['motion_id']} | {r['scored_frames']} | {len(r['segments'])}/{max((x['frames'] for x in r['segments']),default=0)} | "+' | '.join(fmt(r['branches'][b]['force']['rms']) for b in ('raw','lp6','lp10','lp15'))+' |')
    p=s['execution_plan']
    lines+=['','## 候选、四折 CV 与冻结候选','',
        f"两条 source-only pilot 的较慢成本加 25% 余量：全量约 {p['conservative_full_seconds']/60:.1f} 分钟；固定选择 {p['mode']}，{p['prediction_records']} 条、全部 {p['all_walk_records']} 条合格 walk 及传播窗中具有完整测力资格的来源，预计 {p['conservative_selected_seconds']/60:.1f} 分钟。全部 16 个传播窗仍做原生审计，非平地 chair 不混入预测评分面板。未运行的合格预测来源 {len(p['not_selected_motions'])} 条逐条保留。闭合仍为全量；最多两个单线程计算 worker。",'',
        '预测 API 仅接收运动学需求与独立光学鞋轮廓/高度接触，拒绝 X_gold 数值字段；力台资格只规定评测支持域。单独的 physics 诊断没有行为先验。八射线内接摩擦锥、非负压力和多边形顶点分布保证原生预测的单边力、摩擦、COP 与有限自由矩；legacy 保留旧四射线 NNLS 目标。',
        '', '净关节矩先验是所有非地面关节的三维子树净矩，不是欧拉广义力矩范数。时序家族是明确登记的因果单步物理时间导数惩罚，1 s 标度、weight/dt²，并在缺口/接触变化处重置；不宣称全局双向时序最优。未训练分布先验，另测单支撑先边缘化再求逆的无偏置守卫。',
        '', '主预测表对原生受约束预测与金标各做一次相同 10 Hz 处理。移动几何下，滤后的显示值不自动继承逐帧锥可行性；原生与滤后约束违规均留在 physics_constraints.json。另对 10 Hz 需求独立求零先验物理下界，避免将软平衡先验当作下界。',
        '', '下表为逐记录最差脚指标的中位数；峰值/冲量仅含完整事件。删失短段的描述性值另存收据，不能冒充完整事件通过。缺失预测 COP 或求解失败在选型中按无限综合误差处理；缺失完整事件不填零且严格记录通过为否。',
        '', '| 配置/带宽 | 帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量/BW·时长 | 严格通过/记录 | 五指标有效记录 n |','|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for name,bands in s['comparison'].items():
        for band,groups in bands.items():
            v=groups['all'];lines.append(f"| {name}/{band} | {v['frames']} | "+' | '.join(fmt(v['metric_record_medians'][k]) for k in TARGETS)+f" | {v['strict_pass']}/{v['records']} | "+'/'.join(str(v['metric_record_denominators'][k]) for k in TARGETS)+' |')
    lines+=['','| 配置/10 Hz 支撑 | 帧 | 分脚力 BW | 总合力 BW | 总力矩 BW·H |','|---|---:|---:|---:|---:|']
    for name,bands in s['comparison'].items():
        for kind in ('single','double'):
            v=bands['lp10'][kind];lines.append(f"| {name}/{kind} | {v['frames']} | {fmt(v['metric_record_medians']['foot_force_vector_rmse_bw'])} | {fmt(v['total_force_record_mean_bw'])} | {fmt(v['total_moment_record_mean_bwh'])} |")
    lines+=['','双支撑的两个完整脚 wrench 共 12 个分量，整体平衡只提供 6 个独立方程，因此一般仍有 6 维分配零空间。接触约束缩小可行集，先验从中选择分配；低总残余不能认证分脚力、COP 或自由矩准确。单/双支撑均使用同一固定分母规则，未用金标反选先验。']
    lines+=['','| 配置 | static | walk | squat | jump | other |','|---|---:|---:|---:|---:|---:|']
    for name,families in s['by_family'].items():lines.append('| '+name+' | '+' | '.join(f"{v['strict_pass']}/{v['records']}" for v in families.values())+' |')
    ph=s['pure_physics_diagnostic']
    lines+=['',f"独立零行为先验的 10 Hz 需求可行性诊断：{ph['records']} 条 / {ph['frames']} 帧，线性残余 RMS {fmt(ph['force_rms_bw'])} BW，世界原点角残余 RMS {fmt(ph['fixed_world_origin_moment_rms_bwh'])} BW·H。这里最小化的是已登记的合力/COM 参考矩联合范数，不将分量误称各自独立最小值。",'',
        '| 家族 OOF / 支撑 / 10 Hz | 帧 | 力 BW | COP m | 自由矩 BW·H | 峰值 BW | 冲量/BW·时长 | 通过/记录 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for family,bands in s['out_of_fold_metrics'].items():
        for kind,v in bands['lp10'].items():lines.append(f"| {family}/{kind} | {v['frames']} | "+' | '.join(fmt(v['metric_record_medians'][k]) for k in TARGETS)+f" | {v['strict_pass']}/{v['records']} |")
    lines+=['','每折仅用其余三人选择家族内权重。下表列 held-out 演员及五个家族的训练折选择，完整训练网格在摘要。候选家族按 OOF 最差动作族失败率、综合误差、结构顺序排名；最终部署权重在四名开发演员上重选并明确标为开发拟合。','',
        '| 留出演员 | legacy | contact | contact temporal | joint | joint temporal |','|---|---:|---:|---:|---:|---:|']
    for fold in s['cv']['folds']:lines.append('| '+fold['test_actor']+' | '+' | '.join(str(fold['choices'][f]['selected_weight']) for f in FAMILIES)+' |')
    lines+=['','| 家族 OOF | 原始组 | 最差动作失败率 | 归一化误差 |','|---|---:|---:|---:|']
    for f,v in s['cv']['out_of_fold_family_ranking'].items():lines.append(f"| {f} | {v['groups']} | {fmt(v['worst_family_failure'])} | {fmt(v['normalized_error'])} |")
    lines+=['',f"唯一待审批候选：**{s['cv']['recommended_family']} / weight={s['cv']['final_development_weight']}**。排序第一不等于达到验收目标；缺完整事件和失败记录仍然保留。冻结候选清单记录代码哈希、μ=0.8、光学鞋轮廓、10 Hz 与 external_lock，尚未用户签发。",'',
        '| 敏感性 | 记录 | 力误差记录均值 BW | 严格通过 |','|---|---:|---:|---:|']
    for label,v in s['sensitivity'].items():lines.append(f"| {label} | {v['records']} | {fmt(v['force_record_mean_bw'])} | {v['strict_pass']} |")
    name=key(s['cv']['recommended_family'],s['cv']['final_development_weight'])
    lines+=['','| 选中候选输出 | 负法向力 N | 摩擦锥超限 N | COP 越界 m | 自由矩超限 N·m | 非活跃脚非零 |','|---|---:|---:|---:|---:|---:|']
    for band in ('raw','lp10'):
        v=s['physics_constraint_maxima'][name+'_'+band]
        lines.append('| '+band+' | '+' | '.join(fmt(v[k]) for k in ('normal_violation_N','friction_violation_N','cop_outside_max_m','free_moment_bound_violation_Nm','inactive_wrench_max'))+' |')
    lines+=['','原生预测满足逐帧约束至浮点误差；10 Hz 之后出现负法向力和 COP 越界，**滤后值只能作为匹配带宽诊断，不能作为已验证的物理可行外力接口**。没有事后裁零、重投影或改变带宽掩盖这些违规。全部候选的逐项最大值见摘要 physics_constraint_maxima。光学轮廓/COP 审阅图按演员×动作族首条试次的合格中点固定抽取，索引见外盘 visual_review.json，不按误差挑图。',
        '', '计算阶段实测墙钟：'+', '.join(f"{phase}={r['elapsed_seconds']/60:.2f} min" for phase,r in s['measured_execution'].items())+'；另保留独立 pilot 耗时，未将缓存命中计为重新计算。']
    lines+=['','用户 3D 审阅仍待签发；原生体原点连线仅为骨架示意，不能当成解剖骨表面。全部示例来自未同时达标的候选记录，视觉审阅不能覆盖数值失败。','']
    for actor in ACTORS:
        sid=actor.split('/')[1];prefix=OUT/'figures'/actor.replace('/','__')
        lines.append(f"- {sid}：[光学/模型/外力 3D]({prefix}_source_model_force_3d_v2.png)；[鞋轮廓/COP 平面图]({prefix}_geometry_cop.png)。")
    lines+=['','## 冻结 F_K 三链传播','',
        '128 条 Arm C 路线、16 个冻结窗均保留。每窗先取 R_K 与八基线共同的源/合法运动学支持；原生时钟求导和 ID 后才插值需求 wrench，不插值或重拟合 q。下表帧为路线帧次，重复基线不是独立重复实验。原生采样率 '+str(s['raw_native_rates_hz'])+' Hz；低采样率的 Nyquist 限制不能由 250 Hz 重采样恢复。',
        '', '| 基线组/带宽 | 路线/帧次 | R_K+gold RMS | F_K+gold RMS | F_K+pred RMS | R/g P95 | F/g P95 | F/p P95 | 外力误差均值 BW |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group,bands in s['propagation'].items():
        for band,v in bands.items():lines.append(f"| {group}/{band} | {v['routes']}/{v['frames']} | "+' | '.join(fmt(x) for x in v['force_rms_bw'].values())+' | '+' | '.join(fmt(x) for x in v['force_p95_bw'].values())+f" | {fmt(v['estimated_force_rmse_record_mean_bw'])} |")
    lines+=['','F_K 原生只有 20/30 Hz，原生低采样运动学的微分噪声与 250 Hz R_K 不同；F_K+gold 的较低残余不能反向解释为降级运动学更接近物理真值。三链保留了这一时钟混杂，未重采样 q 以掩盖它。']
    lines+=['','| 冻结窗 / 来源 | 动作族 | 源合格帧 | R_K 与八基线共同帧 |','|---|---|---:|---:|']
    for r in s['propagation_window_coverage']:lines.append(f"| {r['window_id']} / {r['motion_id']} | {r['family']} | {r['source_eligible_frames']} | {r['common_kinematic_frames']} |")
    audit=s['frozen_FK_native_audit']
    lines+=['',f"128 条冻结 F_K 原生动力学失败帧 {audit['native_failure_frames']}；保留 {audit['retained_input_domain_warning_frames']} 个输入域警告帧，不把原始输入膝角警告误当成 F_K 输出失败。四个 squat_sit 窗实际都是 chair，未测座椅支撑导致零源合格帧，不能形成三链或缺陷对照；不换样本、不放宽观测门禁，仍计入全部 16 窗分母。冻结 high_dynamic 四窗实际为 ballethighleg，不能称为真实跳跃；Part 2 预测面板另有四条真实 balletsmalljump。"]
    lines+=['','## 2/3/5 cm 缺陷分辨力','',
        '采用既有整窗 pelvis_ty 平移定义。需求力不凭标签增加冲击；世界原点力矩按平移协变换点。业务口使用独立光学准静止姿态一次冻结的鞋部刚性附着，在各自 R_K/F_K 上重算高度接触，固定地面、0.02 m 接触余量；没有逐帧 R_K 几何 oracle 或缺陷标签输入。',
        '', '每个演员×窗口为一个统计单位；六旋转/两位置方法在同窗内合并，不把方法数当独立样本。候选已用于 Han 开发选型，因此这是开发面板分辨力，不是外部验证。经验 ROC 给出实际达到的 FP；跨演员阈值只由另外三人的干净窗确定。小分母不保证能恰好达到 5% 或 8%。',
        '', '| 口/缺陷 | 窗 | AUROC | 经验 FP@5% / FN | 经验 FP@8% / FN | 跨演员 FP@5% / FN | 跨演员 FP@8% / FN |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group,v in s['defects']['groups'].items():
        for case,d in v['cases'].items():
            vals=[d['empirical_ROC'][f] for f in ('0.05','0.08')]+[d['clean_actor_crossfit_threshold'][f] for f in ('0.05','0.08')]
            lines.append(f"| {group}/{case} | {d['scored_windows']}/{d['windows']} | {fmt(d['AUROC'])} | "+' | '.join(fmt(x['actual_FP'])+' / '+fmt(x['FN']) for x in vals)+' |')
    lines+=['','| 口/缺陷 | 既有残余+穿地几何判据：干净帧 FP 均值 | 缺陷帧 FN 均值 |','|---|---:|---:|']
    for group,v in s['defects']['groups'].items():
        for case,d in v['cases'].items():lines.append(f"| {group}/{case} | {fmt(d['combined_geometry_judge_clean_FP'])} | {fmt(d['combined_geometry_judge_FN'])} |")
    lines+=['','第二表保留既有判据：接触/转换/飞行残余阈值分别为 0.06/0.42/0.50 BW，转换邻域 ±0.04 s，穿地几何阈值 0.025 m。ROC 的干净窗百分位仅为单独评测操作点，没有替换这些产品阈值。几何判据不能声称是 residual_force_rms_bw 的能力。恒定竖直平移本身不增加加速度；穿地仍可能满足动力学力平衡，故低残余不排除几何碰撞。不能只凭悬空成功便宣布悬空/穿地共同分辨门限已推进到 2 或 3 cm。各口完整干净/缺陷分布、阈值、失败分母见摘要。',
        '', '## 回归、封锁与复跑','',
        f"本轮 pytest 唯一通过 {s['tests']['unique_passed']}；889 个历史身份均逐条对账，其中历史通过 {s['tests']['historical_passed']}，用户批准 external_lock 跳过 {s['tests']['external_skipped']}。另有原已封存的 {s['tests']['sealed_skipped']} 项继续跳过，均不计通过。新增通过 {s['tests']['new_passed']}。前端 {s['tests']['frontend_passed']} 项通过、{s['tests']['frontend_skipped']} 项原有 HTTP 集成用例跳过。",
        '', '首次完整回归的失败及补验收据全部保留，按测试身份去重，未把重跑次数累加为通过数。回归适配仅将旧配置常量指向当前工作树、将四人 Han 历史别名映射到原 SHA 相同的外盘内容、用代码文件清单判断依赖扫描中的包候选，以及为解析合成日志的 X3 单测指定本轮临时输出根。历史科学断言与冻结输入不改，外部数据依赖的 13 项测试没有运行。',
        '',f"strace -f -s 4096 -yy：{s['trace_files']} 份跟踪；真实封存 payload 访问 {s['access']['sealed_payload_accesses']}，external_lock payload 访问 {s['access']['external_locked_payload_accesses']}，外盘以外正式运行写入 {s['access']['outside_output_writes']}，共同数据根枚举 {s['access']['shared_actor_root_enumerations']}。{s['access']['preserved_assets']} 个输入哈希保持一致。",
        '',f"另单列 {s['access']['git_revision_path_disambiguations']} 次 Git revision:path 文件名消歧：仅已确认 git show 进程对其配置参数做 ENOENT 元数据探测，不是外部 payload 访问；打开、存在文件或数据参数均不能套用此归类，6 项合成跟踪测试覆盖其边界。原始跟踪与早期误报缓存保留。",
        '', '复跑使用 scripts/run_s8_core2a.sh：prepare → tests → native/predict 两条 pilot → schedule → run native → interface/attachments → run predict → rescore → cv → run sensitivity/propagation → physics_audit/science_acceptance → plots/plots3d/freeze → regression/frontend/accept_tests → manifest → access_audit → summary。将 freeze 产出的候选清单逐字复制到规定配置路径并追加架构登记。现有证据不可覆盖；新代次须另行登记输出根。所有 Python 子进程继承 sitecustomize 访问守卫；Node 回归另有只读夹具守卫。',
        '', '最终新增测试收据为 tests/unit_v6/results.xml（tests 入口使用 X4_TEST_RUN=unit_v6）；accepted_tests_v2.json 按身份合并全量回归与补验。final_manifest_v2.json 固定最终实现、测试和报告代码，并链接保留的 final_manifest.json。候选 v1 的 24 项数值语义／访问守卫哈希未改；审计分类修正只在后处理及合成测试中发生。',
        '', '外部数据下一跳仍须候选清单经用户签发后才解锁；本轮未访问 OpenCap、Grouvel、LAAS、Grand Challenge、OrthoLoad 数据，未运行外部确认。']
    (OUT/(TITLE+'.md')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
