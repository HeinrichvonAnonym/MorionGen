"""Gate 1 evidence, including honest failures and syscall access accounting."""
from pathlib import Path
import html
import json
import re
import os
import xml.etree.ElementTree as ET

from ..artifacts import asset, write_new, verify_asset
from ..core._io import read
from .access import forbidden,OUT,ROOT,PILOTS
from .anatomy import inspect_model
from .render_full import neutral as render_neutral


def audit_access(run):
    active=os.environ.get('PDV2_TRACE');traces=[];bad=[];writes=[];lines=0;opened=set()
    for path in sorted((run/'logs').glob('syscalls_*.trace')):
        if str(path)==active:continue
        for line in path.open():
            lines+=1
            strings=re.findall(r'"([^"\n]*)"',line)
            candidates=[s for s in strings if s.startswith('/')]
            candidates+=re.findall(r'<(/[^<>]*)>',line)
            for s in candidates:
                if forbidden(s):bad.append(dict(trace=path.name,line=line.strip()[:1500],path=s))
            if re.search(r'\bopen(?:at|at2)?\(',line) and re.search(r'\bO_(?:WRONLY|RDWR|CREAT|TRUNC)\b',line):
                for s in candidates:
                    if s not in ('/dev/null','/dev/tty') and not s.startswith(str(OUT)+'/'):
                        writes.append(dict(trace=path.name,path=s,line=line.strip()[:1500]))
            if re.search(r'\bopen(?:at|at2)?\(',line):opened.update(candidates)
        traces.append(asset(path))
    roles=[];early=[]
    for actor in PILOTS:
        path=run/actor.replace('/','__')/'source_access.jsonl'
        if not path.exists():continue
        for line in path.open():
            row=json.loads(line);roles.append({k:row.get(k) for k in ('actor_id','motion_id','role','phase','kind')})
            if row.get('phase')=='calibration' and row.get('role')!='calibration':early.append(row)
    return dict(schema='protocol-d-v2-access-audit',traces=traces,syscall_lines=lines,forbidden_path_syscalls=bad,
        writes_outside_task_output=writes,validation_access_before_freeze=early,source_access_events=roles,
        checked_open_paths=len(opened),passed=not(bad or writes or early),
        scope='completed prepare/calibration/evaluation processes and children; currently executing report trace excluded to avoid self-reference',
        denied_path_inventory_reads=0,raw_heldout_reads=0 if not bad else None)


def report(run):
    reg=read(asset(run/'registration.json'));rows=[]
    for row in reg['actors']:
        actor=row['actor_id'];dest=run/actor.replace('/','__')
        verify_asset(row['old_model']);verify_asset(row['old_freeze'])
        entry=dict(actor_id=actor,calibration_motions=row['calibration_motions'],validation_motions_planned=row['validation_motions'])
        estimate=dest/'target/scale_estimation.json'
        if estimate.exists():
            est=read(asset(estimate));entry['scale_estimation']=asset(estimate)
            entry['scale_failures']={b:est['estimates'][b] for b in est['failures']}
        result=dest/'evaluation_result.json'
        if result.exists():
            ev=read(asset(result));anatomy=read(ev['anatomy']);entry.update(status='EVALUATED',evaluation=asset(result),anatomy=anatomy,views=ev['views'])
            entry['K_comparisons']=[read(r) for r in ev['records']]
            new=anatomy['new'];ok=anatomy['native_agreement']['passed'] and not new['contract_issues'] and new['torso_COM_minus_shoulder_m']<0
            ok &= read(anatomy['scaling_audit'])['passed'] and all(b['inertia_valid'] for b in anatomy['MX']['bodies'])
            ok &= anatomy['height_acceptance']['status']!='FAIL'
            entry['structural_gate_passed']=bool(ok)
        else:
            entry['status']='FAIL_CALIBRATION' if entry.get('scale_failures') else 'INCOMPLETE'
            entry['structural_gate_passed']=False;entry['validation_frames_read']=0
            failure_refs=sorted(dest.glob('*_failure_*.json'))
            entry['failures']=[read(asset(p)) for p in failure_refs]
            base=dest/'target/registered_base.osim'
            if base.exists():
                source_reg=read(row['registration']);domain=read(source_reg['model_contract'])
                audit=dest/'failed_calibration_audit';audit.mkdir(exist_ok=False)
                anatomy=dict(template=inspect_model(asset(base),domain),old=inspect_model(row['old_model'],domain),new=None)
                entry['anatomy']=anatomy;write_new(audit/'anatomy.json',anatomy)
                entry['views']=render_neutral(audit,[('Template',asset(base)),('Old Protocol D — v2 calibration FAIL',row['old_model'])],domain)
        rows.append(entry)
    access=audit_access(run);access_ref=write_new(run/'access_audit.json',access)
    summary=dict(schema='protocol-d-v2-gate1',gate='GATE_1',decision='FAIL_DO_NOT_ADVANCE' if not all(r['structural_gate_passed'] for r in rows) or not access['passed'] else 'PENDING_WRITTEN_REVIEW',
        actors=rows,access_audit=access_ref,phase1_executed=False,heldout_executed=False,
        limitations=['Source marker/joint-center proxies are not independent anatomical truth.',
            'Revision r3 uses shared pelvis/torso vertical cross-joint anatomical rulers; no pairwise squared-scale inversion, stature fitting, or validation feedback.',
            'Phase 0 successful pilots use frozen causal K on native input; the full B/C eight-representation experiment is Phase 1 behind Gate 1.',
            'Han measured-force closure reruns old and new MX on matched source force gates. Complete Phase 1 B/C and J/L experiments remain behind Gate 1.'])
    summary_ref=write_new(run/'gate1_summary.json',summary)
    parts=['<!doctype html><meta charset="utf-8"><title>Protocol D v2 — Gate 1</title>',
        '<style>body{font:16px/1.55 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#17232d}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{padding:9px;border:1px solid #ccd5dc;text-align:left}img{max-width:100%}code{background:#f0f3f5;padding:3px} .fail{color:#b4222b}small{color:#4e6071}</style>',
        '<h1>Protocol D v2 — Gate 1</h1>',f'<p class="fail"><b>{summary["decision"]}</b>。Phase 1 与 Held-out 均未执行。</p>',
        '<p>已隔离修复物理关节/观测框架混用、原生体段缩放及 M_X 重复缩放。本次 r3 使用统一骨盆—躯干垂直尺度、左右对称长骨尺度及 v3 非脚 Wahba；脚部维持 v1。没有以身高或 validation 反调。</p>',
        '<p>分支 <code>codex/protocol-d-v2</code>；基线 <code>d48872d2</code>。质量属性仅代表模板缩放模型，不提升解剖、肌肉或动力学资格。</p>']
    parts.append('<table><tr><th>Actor</th><th>结果</th><th>失败体段</th><th>Validation</th></tr>')
    for r in rows:parts.append(f'<tr><td>{r["actor_id"]}</td><td>{r["status"]}</td><td>{", ".join(r.get("scale_failures",{})) or "—"}</td><td>{"未读取" if r["status"]!="EVALUATED" else "冻结后执行"}</td></tr>')
    parts.append('</table>')
    for r in rows:
        parts.append(f'<h2>{r["actor_id"]}</h2>')
        if r.get('scale_failures'):
            parts.append('<p class="fail">拒绝导出 M_K/M_X；拒绝读取该 actor validation。尺度平方失败值：</p><ul>')
            for b,d in r['scale_failures'].items():parts.append(f'<li>{b}: {html.escape(str(d["squared_scales"]))}；SVD rank={d["rank"]}</li>')
            parts.append('</ul>')
        a=r.get('anatomy',{})
        parts.append('<table><tr><th>模型</th><th>back [x,y,z] cm</th><th>torso COM − 肩高 cm</th><th>整人体 COM 相对骨盆 [x,y,z] cm</th><th>网格身高 m</th></tr>')
        for label in ('template','old','new','MX'):
            v=a.get(label)
            if not v:continue
            fmt=lambda x:', '.join(f'{z*100:.2f}' for z in x)
            parts.append(f'<tr><td>{label}</td><td>{fmt(v["back_parent_m"])}</td><td>{v["torso_COM_minus_shoulder_m"]*100:.2f}</td><td>{fmt(v["whole_COM_pelvis_m"])}</td><td>{v["mesh_height_m"]:.4f}</td></tr>')
        parts.append('</table>')
        for c in r.get('K_comparisons',[]):
            n,o=c['new_K'],c['old_K']
            parts.append(f'<p>{html.escape(c["motion_id"])}：位置 RMS {o["position_m"]["rms"]*100:.2f} → {n["position_m"]["rms"]*100:.2f} cm；旋转 RMS {o["rotation_deg"]["rms"]:.2f} → {n["rotation_deg"]["rms"]:.2f}°；收敛帧 {o["solver_converged_frames"]} → {n["solver_converged_frames"]} / {n["total_frames"]}。没有按残差删帧。</p>')
            parts.append('<pre>'+html.escape(json.dumps(dict(joint_angles_deg_old=o['joint_angles_deg'],joint_angles_deg_new=n['joint_angles_deg']),ensure_ascii=False,indent=2))+'</pre>')
            if c.get('measured_closure'):
                parts.append('<h3>Han matched measured-force closure</h3><table><tr><th>Branch</th><th>Old/New valid frames</th><th>Old/New force RMS BW</th><th>Old/New torque RMS BWH</th></tr>')
                oldc=read(c['measured_closure']['old']);newc=read(c['measured_closure']['new'])
                for label,nb in newc['branches'].items():
                    ob=oldc['branches'][label]
                    values=lambda b:(b['valid_frames'],b['metrics']['force_norm_bw']['rms'],b['metrics']['torque_norm_bwh']['rms'])
                    ov,nv=values(ob),values(nb)
                    parts.append(f'<tr><td>{label}</td><td>{ov[0]} / {nv[0]}</td><td>{ov[1]} / {nv[1]}</td><td>{ov[2]} / {nv[2]}</td></tr>')
                parts.append('</table><p>Independent registered stature is used only for post-freeze load normalization. No X qualification is promoted.</p>')
            if c['animation']:parts.append(f'<img src="{Path(c["animation"]["path"]).relative_to(run)}" alt="Native actual mesh motion comparison">')
        if a.get('height_acceptance'):
            parts.append('<p>Independent height check: '+html.escape(json.dumps(a['height_acceptance'],ensure_ascii=False))+'</p>')
        if r.get('scale_estimation'):
            est=read(r['scale_estimation'])
            parts.append('<details><summary>All body scales and provenance</summary><pre>'+html.escape(json.dumps(est,ensure_ascii=False,indent=2))+'</pre></details>')
        for view in r.get('views',[]):parts.append(f'<img src="{Path(view["path"]).relative_to(run)}" alt="Same-scale native mesh and muscle comparison">')
    parts.append(f'<h2>访问与复现</h2><p>已审计 {access["syscall_lines"]} 行系统调用，禁区调用 {len(access["forbidden_path_syscalls"])}，输出越界 {len(access["writes_outside_task_output"])}，冻结前 validation 访问 {len(access["validation_access_before_freeze"])}。</p>')
    parts.append('<p>结构门禁与下列 K/X 诊断均须人工审阅。本次 Gate 1 按用户条件检查，只有全部条件满足才进入全 Dev。任何后续方法变更须新建运行版本，从 calibration 开始，不能用 validation 或已知身高选择尺度。</p>')
    parts.append('<p><a href="gate1_summary.json">完整结果 JSON</a> · <a href="access_audit.json">访问审计</a> · <a href="artifact_manifest.json">资产清单</a></p>')
    path=run/'gate1_report.html'
    with path.open('x') as h:h.write('\n'.join(parts))
    # Runtime logs are bound by access_audit; omit active log files and this
    # self-referential manifest. All scientific assets are immutable here.
    refs=[asset(p) for p in sorted(run.rglob('*')) if p.is_file() and 'logs' not in p.relative_to(run).parts and 'tmp' not in p.relative_to(run).parts and p.name!='artifact_manifest.json']
    write_new(run/'artifact_manifest.json',dict(schema='protocol-d-v2-artifacts',assets=refs,access_audit=access_ref,summary=summary_ref))
    print('GATE_1',summary['decision'],str(path),flush=True)
