"""Phase 2 paired regression, complete denominators and explicit missing evidence."""
import html,json,os,re
from pathlib import Path
import numpy as np
from . import *
from .access import forbidden,require_actor
from ..protocol_d_v2_phase1.report import pooled,paired_propagation,fmt,STYLE,write_open_syscall
from ..protocol_d_v2_phase1.stress import arrays


def traced_paths(line, cwd):
    """Read syscall arguments, excluding exec argv and returned readlink text."""
    match=re.match(r'^\s*(?:(\d+)\s+)?([a-z0-9_]+)\((.*)',line)
    if not match:return []
    name,args=match[2],match[3]
    if name in ('execve','execveat'):args=args.split(', [',1)[0]
    if name=='getdents64':return re.findall(r'<(/[^<>]*)>',args.split(', [',1)[0])
    if name in ('readlink','readlinkat'):args=args.split(', "',2)[0] if name=='readlink' else args.split(', "',2)[0]+', "'+args.split(', "',2)[1]
    quoted=re.findall(r'"([^"\n]*)"',args.split(') =',1)[0])
    # Descriptor annotations resolve openat-relative operands. All launched
    # workers start in run; any actual chdir is handled by the scanner below.
    fds=re.findall(r'<(/[^<>]*)>',args.split(') =',1)[0])
    base=fds[0] if fds and name.endswith('at') else cwd
    return [os.path.normpath(s if s.startswith('/') else os.path.join(base,s)) for s in quoted if s]+fds


def write_paths(line,paths):
    if write_open_syscall(line):return paths
    m=re.match(r'^\s*(?:\d+\s+)?([a-z0-9_]+)\(',line)
    if not m:return []
    if m[1] in ('mkdir','mkdirat','unlink','unlinkat','rmdir','chmod','fchmodat','chown','lchown','fchownat','truncate','utime','utimes','utimensat','rename','renameat','renameat2'):
        return paths
    if m[1] in ('link','linkat','symlink','symlinkat'):
        # Source/target text is not written; the last quoted path is the new name.
        quoted=re.findall(r'"([^"\n]*)"',line.split(') =',1)[0])
        return [p for p in paths if quoted and (p==quoted[-1] or p.endswith('/'+quoted[-1]))]
    return []


def access_audit(run):
    active=os.environ.get('PDV2_TRACE');bad=[];writes=[];traces=[];lines=0;early=[];roles=[];members=[];denied=[]
    for path in sorted((run/'logs').glob('syscalls_*.trace')):
        if str(path)==active:continue
        cwd={}
        with path.open() as f:
            for line in f:
                lines+=1;pid=line.split(None,1)[0]
                paths=traced_paths(line,cwd.get(pid,str(run)))
                for s in paths:
                    if forbidden(s):bad.append(dict(trace=path.name,path=s,line=line.strip()[:1200]))
                    if s in write_paths(line,paths) and s not in ('/dev/null','/dev/tty') and not s.startswith(str(OUT)+'/'):
                        writes.append(dict(trace=path.name,path=s,line=line.strip()[:1200]))
                if re.match(r'^\s*(?:\d+\s+)?chdir\(',line) and line.rstrip().endswith('= 0') and paths:cwd[pid]=paths[0]
        traces.append(asset(path))
    for actor in ACTORS:
        for path in sorted((run/require_actor(actor)).rglob('source_access.jsonl')):
            for line in path.open():
                row=json.loads(line);roles.append({k:row.get(k) for k in ('actor_id','motion_id','role','phase','kind')})
                if row.get('phase')=='calibration' and row.get('role')!='calibration':early.append(row)
    for path in sorted((run/'logs').glob('python_*.jsonl.members')):
        for line in path.open():
            r=json.loads(line);require_actor(r['actor']);members.append(r)
    for path in sorted((run/'logs').glob('python_*.jsonl')):
        for line in path.open():
            r=json.loads(line)
            if r.get('denied') or r.get('decision')=='deny':denied.append(dict(log=path.name,event=r))
    for path in sorted((run/'execution').glob('guard_*.json')):
        r=read(asset(path))
        denied.extend(dict(receipt=str(path),event=e) for e in r['denied'])
    from .relocation import PREFIX,NAMES
    blocked=[d for d in denied if d['event'].get('reason')=='forbidden_before_resolution' and d['event'].get('path') in {PREFIX+n for n in NAMES}]
    unexpected=[d for d in denied if d not in blocked]
    return dict(schema='protocol-d-v2-phase2-access-audit',label=LABEL,traces=traces,syscall_lines=lines,
        forbidden_path_syscalls=bad,writes_outside_task_output=writes,validation_access_before_freeze=early,
        python_denials=denied,source_access_events=roles,authorized_BVH_member_events=members,
        blocked_legacy_config_attempts=blocked,unexpected_denials=unexpected,
        passed=not(bad or writes or early or unexpected),authorized_actors=list(ACTORS),
        excluded_current_sealing_trace=active,scope='All completed traced processes and children; current sealing scan excluded to avoid self-reference',
        external_Benchmark_Grouvel_LAAS_access=False,CARBON_M2_M3_access=False,second_blind_test_claim=False)

def collect_actor(run,row):
    actor=row['actor_id'];dest=run/actor.replace('/','__')
    required=['model_audit_result','native_result','stress_result']+(['forces_result','qualified_closure_result','propagation_result','xtip_result'] if actor.startswith('han/') else ['proxy_result'])
    missing=[n for n in required if not (dest/(n+'.json')).exists()]
    if missing:raise ValueError('Gate_2_not_complete/'+actor+'/'+','.join(missing))
    docs={n:read(asset(dest/(n+'.json'))) for n in required}
    anatomy=read(docs['model_audit_result']['anatomy']);native=[r for r in map(read,docs['native_result']['records']) if r['role']=='validation']
    nframes=sum(r['original_frames'] for r in native)
    if nframes!=row['validation_frames'] or len(native)!=len(row['validation_motions']):raise ValueError('validation_denominator/'+actor)
    K={v:dict(position_m=pooled([r[v+'_K']['position_m'] for r in native]),rotation_deg=pooled([r[v+'_K']['rotation_deg'] for r in native]),
        unresolved_frames=sum(r[v+'_K']['solver_failed_frames'] for r in native),unobserved_frames=sum(r[v+'_K']['unobserved_frames'] for r in native),
        native_position_max_m=max(r[v+'_K']['native_position_max_m'] for r in native),native_rotation_matrix_max=max(r[v+'_K']['native_rotation_matrix_max'] for r in native)) for v in ('old','new')}
    for v in ('old','new'):
        stats=[r[v+'_K'] for r in native]
        K[v]['engineering_diagnostics']=dict(records=len(stats),position_RMS_threshold_m=.02,rotation_RMS_threshold_deg=5.,
            position_below_threshold=sum(s['position_m']['rms'] is not None and s['position_m']['rms']<=.02 for s in stats),
            rotation_below_threshold=sum(s['rotation_deg']['rms'] is not None and s['rotation_deg']['rms']<=5. for s in stats),
            both_below_threshold=sum(s['position_m']['rms'] is not None and s['rotation_deg']['rms'] is not None
                and s['position_m']['rms']<=.02 and s['rotation_deg']['rms']<=5. for s in stats),
            interpretation='unchanged engineering diagnostic lines; not independent anatomical or dynamic qualification')
    stress=list(map(read,docs['stress_result']['records']));groups=[]
    group=next(g for g in read(asset(run/'panel.json'))['actors'] if g['actor_id']==actor)
    expected_routes=3*len(group['routes'])
    if len(stress)!=expected_routes:raise ValueError('stress_denominator/'+actor)
    for arm in ('B','C_old','C_new'):
        for method in ('ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'):
            rr=[r for r in stress if r['arm']==arm and r['method']==method]
            groups.append(dict(arm=arm,method=method,routes=len(rr),unresolved=sum(r['unresolved_frames'] for r in rr),
                metrics={ref:dict(position_mm=pooled([r['metrics'][ref]['position_mm'] for r in rr]),rotation_deg=pooled([r['metrics'][ref]['relative_rotation_deg'] for r in rr])) for ref in ('R_A','R_K_old','R_K_new')},
                native_10kN_routes=sum(r['native_clock_dynamics']['alarm_10kN'] is True for r in rr),
                PCHIP_10kN_routes=sum(r['evaluation_clock_dynamics']['alarm_10kN'] is True for r in rr)))
    result=dict(actor_id=actor,structural_gate_passed=anatomy['structural_gate_passed'],anatomical_gate_passed=anatomy['anatomical_gate_passed'],
        height=anatomy['height_acceptance'],anatomy=docs['model_audit_result']['anatomy'],views=docs['model_audit_result']['views'],
        validation_records=len(native),validation_frames=nframes,K=K,stress=groups,stage_receipts={k:asset(dest/(k+'.json')) for k in required},
        mass_status=row['mass_status'],native_agreement=anatomy['native_agreement'])
    if actor.startswith('han/'):
        force=list(map(read,docs['forces_result']['records']));closure=[];x4=[];source_qualification=[]
        qualified={r['motion_id']:r for r in map(read,docs['qualified_closure_result']['records'])}
        for rec in force:
            r=dict(motion_id=rec['motion_id'],source_frames=rec['source_frames'],models={},round3_models={})
            for variant in ('old','new'):
                b=rec['branches'][variant]
                source_audit=read(b['source_audit'])
                source_qualification.append(dict(motion_id=rec['motion_id'],variant=variant,
                    source_audit=b['source_audit'],source_status=source_audit.get('status','audited'),error=source_audit.get('error'),kinematics_available=b['kinematics_available'],
                    **{k:source_audit.get(k) for k in ('primary_bucket','issues','frames','eligible_optical_frames',
                        'complete_optical_frames','hard_conflict_frames','nonfinite_sensor_samples','total_wrench_observable_frames')}))
                full=read(qualified[rec['motion_id']]['branches'][variant])
                r['models'][variant]=full if full['status']=='COMPUTED' else None
                r['round3_models'][variant]=None if not b.get('X3_closure') else read(b['X3_closure'])
                x=read(b['X4_1']);x4.append(dict(motion_id=rec['motion_id'],variant=variant,source_frames=x['source_frames'],scored_frames=x['scored_frames'],
                    nonflat=x.get('nonflat'),branches=x.get('branches',{}),scores=x.get('scores',{}),constraints=x.get('constraints',{}),prediction_diagnostics=x.get('prediction_diagnostics'),
                    native_failure_frames=x.get('native_failure_frames'),native_failures=x.get('native_failures',[]),
                    native_balance_identity_error_max=x.get('native_balance_identity_error_max')))
            r['common_frame_lp10']=None
            if all(r['models'][v] is not None for v in ('old','new')):
                oz,nz=[arrays(r['models'][v]['branches']['lp10']['arrays']) for v in ('old','new')]
                valid=(oz['status']==1)&(nz['status']==1)
                from ..core.s8_core1_math import closure_statistics
                meta=read(asset(dest/'independent_acceptance_metadata.json'))
                r['common_frame_lp10']=dict(frames=int(valid.sum()),**{v:closure_statistics(z['F'],z['M'],valid,meta['mass_kg'],meta['height_m']) for v,z in [('old',oz),('new',nz)]})
            closure.append(r)
        result['Han']=dict(source_records=len(force),source_frames=sum(r['source_frames'] or 0 for r in force),unknown_source_frame_records=sum(r['source_frames'] is None for r in force),
            source_qualification=source_qualification,closure=closure,X4_1=x4,propagation=list(map(read,docs['propagation_result']['records'])),
            X_Tip=[read(c) for rr in map(read,docs['xtip_result']['records']) for c in rr['cases']])
        meta=read(asset(dest/'independent_acceptance_metadata.json'))
        result['Han']['paired_propagation']=paired_propagation(result['Han']['propagation'],meta['mass_kg'],meta['height_m'])
    else:
        proxy=list(map(read,docs['proxy_result']['records']))
        result['proxy']={v:dict(records=len(proxy),source_frames=sum(r['branches'][v]['total_frames'] for r in proxy),
            observed_frames=sum(r['branches'][v]['observed_frames'] for r in proxy),COM_outside_frames=sum(r['branches'][v]['COM_outside_frames'] for r in proxy),
            inferred_support_frames=sum(r['branches'][v]['inferred_support_frames'] for r in proxy),
            unsupported_proxy_frames=sum(r['branches'][v]['unsupported_proxy_frames'] for r in proxy),
            penetration_proxy_frames=sum(r['branches'][v]['penetration_proxy_frames'] for r in proxy),
            dynamics_computed=sum(read(r['branches'][v]['dynamics'])['computed'] for r in proxy),
            dynamics_failures=sum(read(r['branches'][v]['dynamics'])['failures'] for r in proxy),
            dynamics_samples=sum(read(r['branches'][v]['dynamics'])['samples'] for r in proxy),
            derivative_unavailable_samples=sum(read(r['branches'][v]['dynamics'])['derivative_unavailable'] for r in proxy),
            dynamics_scope='unchanged registered sampling of endpoints, uniform frames, acceleration extremes and jump neighbors; geometry/COM uses every native frame',
            actual_contact_truth=False,measured_load_closure='UNVERIFIABLE',actual_tipping='UNVERIFIABLE') for v in ('old','new')}
    return result


def page(path,title,parts):
    with path.open('x') as h:h.write('\n'.join(['<!doctype html><meta charset="utf-8"><title>'+html.escape(title)+'</title>',STYLE,'<h1>'+html.escape(title)+'</h1>',*parts]))


def han_page(dest,r):
    d=r['Han'];parts=['<p><a href="../phase2_report.html">回归复核总表</a> · <a href="actor_summary.json">全部原始指标与失败收据</a></p>',
        '<p>冻结 J=1e-4、L=0、μ=0.8、f_floor=0.005 BW、τ₀=0.02 s。新旧均重新计算；缺失测力或运动学数据记不可验证，不删分母。</p>',
        '<h2>测力闭合：新旧共同 lp10 支撑</h2><table><tr><th>动作</th><th>共同帧</th><th>力 RMS：旧→新 BW</th><th>力矩 RMS：旧→新 BW·H</th></tr>']
    for c in d['closure']:
        p=c['common_frame_lp10']
        metric=lambda k:'不可验证' if p is None else ' → '.join(fmt(p[v][k]['rms'],4) for v in ('old','new'))
        parts.append(f'<tr><td>{c["motion_id"]}</td><td>{0 if p is None else p["frames"]}</td><td>{metric("force_norm_bw")}</td><td>{metric("torque_norm_bwh")}</td></tr>')
    parts.append('</table><h2>完整源资格分母</h2><table><tr><th>动作/模型</th><th>源帧/可评分帧</th><th>状态/问题</th></tr>')
    for q in d['source_qualification']:
        parts.append(f'<tr><td>{q["motion_id"]}/{q["variant"]}</td><td>{q["frames"]}/{q["eligible_optical_frames"]}</td><td>{html.escape(str(q["source_status"]))}: {html.escape(str(q["issues"]))} {html.escape(str(q["error"]))}</td></tr>')
    parts.append('</table><h2>X4.1：J/L 逐足力误差</h2><table><tr><th>动作/模型</th><th>评分/总帧</th><th>J RMSE BW</th><th>L RMSE BW</th></tr>')
    for x in d['X4_1']:
        score=lambda k:fmt(x['scores'].get(k,{}).get('values',{}).get('foot_force_vector_rmse_bw'),4)
        parts.append(f'<tr><td>{x["motion_id"]}/{x["variant"]}</td><td>{x["scored_frames"]}/{x["source_frames"]}</td><td>{score("J")}</td><td>{score("L")}</td></tr>')
    parts.append('</table><h2>X4.1 传播：新旧共同支撑</h2><table><tr><th>窗口/表征</th><th>配对帧</th><th>J FK+预测力 RMS：旧→新 BW</th><th>L：旧→新</th></tr>')
    for p in d['paired_propagation']:
        show=lambda k:' → '.join(fmt(p['chains'][k][v]['F_K_X_pred']['force']['rms'],4) for v in ('old','new'))
        parts.append(f'<tr><td>{p["window_id"]}/{p["label"]}</td><td>{p["chains"]["J"]["paired_frames"]}</td><td>{show("J")}</td><td>{show("L")}</td></tr>')
    parts.append('</table><p>±2/3/5 cm 七工况、五分支闭合、预测约束和每条路线的失败记录完整保留于 Actor JSON。</p><h2>X-Tip：刚体倾转/时间压缩</h2><table><tr><th>模型/窗口/表征/工况</th><th>状态</th><th>J joint6 RMS</th><th>原因</th></tr>')
    for c in d['X_Tip']:
        parts.append(f'<tr><td>{c["variant"]}/{c["window_id"]}/{c["label"]}/{c["case"]}</td><td>{c["status"]}</td><td>{fmt(c.get("metrics",{}).get("J",{}).get("joint6",{}).get("rms"),4)}</td><td>{html.escape(c.get("error",""))}</td></tr>')
    parts.append('</table>')
    page(dest/'han_regression.html',r['actor_id']+' · 新旧 X 回归复核',parts)


def report(run):
    reg=read(asset(run/'registration.json'));panel=read(asset(run/'panel.json'))
    for ref in reg['implementation']+[reg['protocol']]+reg['frozen_phase1_code']:verify_asset(ref)
    rows=[collect_actor(run,r) for r in reg['actors']]
    if len(rows)!=12 or sum(r['validation_records'] for r in rows)!=708 or sum(r['validation_frames'] for r in rows)!=1841777:raise ValueError('regression_denominator')
    from .xtip_statistics import analyze
    tip_ref=analyze(run);tip=read(tip_ref)
    compact=[{k:v for k,v in r.items() if k!='Han'} for r in rows]
    summary=dict(schema='protocol-d-v2-r3-phase2-regression',label=LABEL,stop='AWAIT_FINAL_REVIEW',actors_total=12,
        frozen_commit='29636538',parameter_changes=0,second_blind_test_claim=False,
        actors=compact,structural_passed=sum(r['structural_gate_passed'] for r in rows),
        anatomical_passed=sum(r['anatomical_gate_passed'] for r in rows),validation_records=708,validation_frames=1841777,
        planned_K_fits=panel['planned_fits'],completed_K_fits=sum(sum(g['routes'] for g in r['stress']) for r in rows),
        historical_missing=panel['missing_original_routes'],X_Tip_statistics=tip_ref,authorization=reg['authorization'],
        qualification_promoted=False,external_benchmarks_authorized=False)
    write_new(run/'phase2_summary.json',summary)
    parts=['<p><b>'+LABEL+' · 修复后零调参回归复核。完成后等待终审，不宣称二次开封盲测。</b></p>',
        '<p>使用 29636538 冻结的 Round 3 公式、原始 calibration 子集和全部注册 validation。身高仅作冻结后验收；裸骨高度原始误差保留，未加头皮/鞋底补偿，也未把 Dev 书面豁免转为数值修正。</p>',
        '<p><a href="phase2_summary.json">总表 JSON</a> · <a href="access_audit_final.json">最终 strace 审计</a> · <a href="delivery.json">冻结哈希清单</a> · <a href="reproduction.json">复现</a></p>',
        f'<p>结构通过 {summary["structural_passed"]}/12；含独立身高的解剖总门禁 {summary["anatomical_passed"]}/12。708 动作、1,841,777 帧；K 表征拟合 {summary["completed_K_fits"]}/720。历史缺失 2 窗口与 1 个 PRIMAL 导出保留。</p>',
        '<p>KX2-A 九人无独立质量/身高：模板质量代理，不宣称真实绝对载荷。COM/足底/倾倒代理不等于接触真值或真实倾倒。结构通过不授予 anatomical_bone_truth、inertia_verified、X_qualified。</p>',
        '<h2>12 人解剖门禁与完整 K2.0</h2><table><tr><th>Actor</th><th>结构/总门禁</th><th>网格高度/独立误差</th><th>动作/帧</th><th>位置 RMS mm 旧→新</th><th>旋转 RMS ° 旧→新</th><th>未收敛帧旧→新</th></tr>']
    for r in rows:
        h=r['height'];a,b=r['K']['old'],r['K']['new'];delta='未提供' if h['true_m'] is None else fmt(h['signed_relative_error']*100)+'% '+h['status']
        folder=require_actor(r['actor_id'])
        parts.append(f'<tr><td><a href="{folder}/actor_report.html">{r["actor_id"]}</a></td><td>{r["structural_gate_passed"]}/{r["anatomical_gate_passed"]}</td><td>{h["measured_m"]:.4f} m / {delta}</td><td>{r["validation_records"]}/{r["validation_frames"]}</td><td>{fmt(a["position_m"]["rms"]*1000)} → {fmt(b["position_m"]["rms"]*1000)}</td><td>{fmt(a["rotation_deg"]["rms"])} → {fmt(b["rotation_deg"]["rms"])}</td><td>{a["unresolved_frames"]} → {b["unresolved_frames"]}</td></tr>')
        dest=run/folder;write_new(dest/'actor_summary.json',r)
        actor_parts=['<p><a href="../phase2_report.html">总表</a> · <a href="actor_summary.json">全部指标</a> · <a href="audit/anatomy.json">解剖审计</a> · <a href="target/scale_estimation.json">尺度来源</a></p>']
        if 'Han' in r:
            han_page(dest,r);actor_parts.append('<p><a href="han_regression.html">新旧测力台闭合、X4.1 与 X-Tip 完整对比</a></p>')
        actor_parts.append('<h2>同尺度模板、旧版、新版实际全网格</h2>')
        actor_parts.extend('<a href="'+str(Path(v['path']).relative_to(dest))+'"><img src="'+str(Path(v['path']).relative_to(dest))+'"></a>' for v in r['views'])
        if 'proxy' in r:
            actor_parts.append('<h2>静态/动态 COM 与足底代理</h2><table><tr><th>模型</th><th>观察帧/源帧</th><th>推断支撑帧</th><th>COM 超界帧</th><th>动力学已算/采样</th><th>动力学失败</th></tr>')
            for variant,p in r['proxy'].items():
                actor_parts.append(f'<tr><td>{variant}</td><td>{p["observed_frames"]}/{p["source_frames"]}</td><td>{p["inferred_support_frames"]}</td><td>{p["COM_outside_frames"]}</td><td>{p["dynamics_computed"]}/{p["dynamics_samples"]}</td><td>{p["dynamics_failures"]}</td></tr>')
            actor_parts.append('</table><p>COM 与几何覆盖全部原生帧；动力学沿用冻结的采样规则。测力闭合、真实接触和真实倾倒均不可验证。</p><details><summary>完整代理分母与证据等级</summary><pre>'+html.escape(json.dumps(r['proxy'],ensure_ascii=False,indent=2))+'</pre></details>')
        actor_parts.append('<h2>B/C 与八表征诊断</h2><table><tr><th>分支/表征</th><th>路线</th><th>未收敛帧</th><th>位置 RMS mm / 旋转 RMS °（相对 R_A）</th><th>原生/PCHIP 10 kN 报警路线</th></tr>')
        for g in r['stress']:
            m=g['metrics']['R_A']
            actor_parts.append(f'<tr><td>{g["arm"]}/{g["method"]}</td><td>{g["routes"]}</td><td>{g["unresolved"]}</td><td>{fmt(m["position_mm"]["rms"])} / {fmt(m["rotation_deg"]["rms"])}</td><td>{g["native_10kN_routes"]}/{g["PCHIP_10kN_routes"]}</td></tr>')
        actor_parts.append('</table><details><summary>全部参考轨迹指标</summary><pre>'+html.escape(json.dumps(r['stress'],ensure_ascii=False,indent=2))+'</pre></details>')
        page(dest/'actor_report.html',r['actor_id']+' · '+LABEL,actor_parts)
    parts.append('</table><h2>Han 测力台闭合配对</h2><table><tr><th>Actor</th><th>源动作/未知帧源</th><th>共同帧</th><th>力 RMS 旧→新 BW</th><th>力矩 RMS 旧→新 BW·H</th><th>新力矩更低/可评分动作</th></tr>')
    for r in rows:
        if 'Han' not in r:continue
        h=r['Han'];pairs=[c['common_frame_lp10'] for c in h['closure'] if c['common_frame_lp10'] is not None and c['common_frame_lp10']['frames']>0]
        show=lambda k:' → '.join(fmt(pooled([p[v][k] for p in pairs])['rms'],4) for v in ('old','new'))
        wins=sum(p['new']['torque_norm_bwh']['rms']<p['old']['torque_norm_bwh']['rms'] for p in pairs)
        parts.append(f'<tr><td><a href="{require_actor(r["actor_id"])}/han_regression.html">{r["actor_id"]}</a></td><td>{h["source_records"]}/{h["unknown_source_frame_records"]}</td><td>{sum(p["frames"] for p in pairs)}</td><td>{show("force_norm_bw")}</td><td>{show("torque_norm_bwh")}</td><td>{wins}/{len(pairs)}</td></tr>')
    parts.append('</table><h2>X-Tip：固定 Dev 阈值回归复核</h2><p><a href="X_Tip_regression_statistics.json">完整统计、失败、缺失与覆盖分母</a>。直接复用已验收 Phase 1 Dev 的 95% clean 阈值；本队列不重估阈值、不重做 LOAO 参数拟合。AUROC 保持原配对窗口算法。</p>')
    parts.append(f'<p>计划 {tip["planned_cases"]} 工况；完成收据 {tip["completed_case_receipts"]}，失败 {len(tip["failed_cases"])}，原窗口缺失对应 {tip["unavailable_original_cases"]} 工况。</p><table><tr><th>模型/表征组/工况</th><th>窗口</th><th>J joint6 AUROC</th><th>固定 Dev 阈值 FP/FN</th></tr>')
    for t in tip['tables']:
        if t['subset']=='all_registered' and t['kernel']=='J' and t['metric']=='joint6':parts.append(f'<tr><td>{t["variant"]}/{t["cohort"]}/{t["case"]}</td><td>{t["n"]}</td><td>{fmt(t["auc"],3)}</td><td>{fmt(t["fp"],3)}/{fmt(t["fn"],3)}</td></tr>')
    parts.append('</table>')
    for v in ('front','side','back'):parts.append(f'<h2>{v}：12 人同尺度全网格</h2><a href="visual_wall/{v}.png"><img src="visual_wall/{v}.png"></a>')
    page(run/'phase2_report.html','Protocol D v2 · 12 人修复后零调参回归复核',parts)
    print('PHASE2_REPORT_COMPLETE',flush=True)
