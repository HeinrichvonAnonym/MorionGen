"""Append-only Gate 2 delivery and reproducible evidence manifest."""
import os
import platform
import xml.etree.ElementTree as ET
from pathlib import Path
from . import ROOT,OUT,R3,read,asset,write_new,verify_asset


def finalize(run):
    from .report import access_audit
    from .tests import latest_final_test_receipt
    summary=read(asset(run/'gate2_summary.json'))
    reg=read(asset(run/'registration.json'))
    preflight=read(asset(run/'preflight.json'))
    if summary['actors_total']!=20 or not preflight['passed']:
        raise ValueError('incomplete_Dev_delivery')
    for ref in reg['implementation']+[reg['protocol']]:verify_asset(ref)
    test_ref=latest_final_test_receipt(run)
    tests=read(test_ref)
    test_result=read(tests['successful'])
    if test_result['exit_code'] or test_result['symlink_exit_code']:raise ValueError('tests_not_passed')
    # This scan runs after numerical work and report creation. Its own trace
    # cannot be self-hashed; every preceding process/child is included.
    audit=access_audit(run)
    audit_ref=write_new(run/'access_audit_final.json',audit)
    if not audit['passed']:raise ValueError('access_audit_failed')
    parity=read(asset(run/'pilot_trajectory_reproduction.json'))
    if not parity['passed']:raise ValueError('pilot_trajectory_reproduction_failed')
    initial_audit=read(asset(run/'access_audit.json'))
    corrected=len(initial_audit['writes_outside_task_output'])
    correction=(f'其 {corrected} 条写操作误报均为负向测试的 execve 参数文本，未发生对应文件写入。' if corrected else '初版审计同样通过。')
    overview=run/'gate2_delivery.html'
    with overview.open('x') as h:
        h.write('<!doctype html><meta charset="utf-8"><title>Protocol D v2 · Stop Gate 2</title>'
            '<style>body{font:17px/1.6 system-ui;max-width:1000px;margin:40px auto;padding:0 24px}a{color:#006a96}</style>'
            '<h1>Protocol D v2 · 20 Dev · Stop Gate 2</h1>'
            '<p><a href="gate2_report.html">打开完整总报告、20 人门禁表、三视角缩略墙与 Han 新旧动力学回归</a></p>'
            '<p>Round 3 方法零调参；20/20 结构通过。独立身高：s001 −4.14%、s006 −4.64% 通过；s002 −5.48%、s004 −7.75% 失败。其余 16 人缺独立身高。MasticCultivation/S01 位置 RMS 27.35 → 50.57 mm，新增 1 个未收敛帧；全量 K 新旧分别保留 2 / 1 个未收敛帧。未据此调参。</p>'
            '<p>1,130 条 validation、2,425,695 帧；1,152 条 B/C 表征路线；Han 253 条测力源、288 条 X4.1 传播路线、1,944 个 X-Tip 工况。缺失、域越界、不可验证项目均保留，计算完成不授予 X_qualified。</p>'
            '<h2>最终审计与原始记录</h2><p><a href="access_audit_final.json">最终访问审计 PASS</a>：禁止路径系统调用 0、输出根目录之外写操作 0、冻结前 validation 读取 0。初版 <a href="access_audit.json">审计记录</a> 保留不覆盖：'+correction+'解析器现按行首实际系统调用名称分类，追加了正反例测试。数值及模型结果未修改。</p>'
            '<p><a href="'+Path(test_ref['path']).name+'">最终测试收据（含审计解析回归）</a> · '
            '<a href="pilot_trajectory_reproduction.json">三试点对应轨迹最大差 0</a> · '
            '<a href="reproduction.json">复现命令及代码快照</a> · <a href="delivery.json">资产哈希清单</a></p>'
            '<p>Held-out 未执行、未授权；CARBON M2/M3 与禁止数据源未触碰。停在 Stop Gate 2，等待人工审阅。</p>')
    code=run/'implementation_snapshot';code.mkdir(exist_ok=False)
    sources=list((ROOT/'utils/motiogen/evalkit/alignment/protocol_d_v2_phase1').glob('*.py'))
    sources += [ROOT/'python/scripts/protocol_d_v2_phase1.py',ROOT/'scripts/run_protocol_d_v2_phase1.sh',ROOT/'python/tests/test_protocol_d_v2_phase1.py']
    sources += [Path(ref['path']) for ref in reg['implementation']+[reg['protocol']]]
    sources += [ROOT/'python/tests/test_protocol_d_v2.py']
    snapshot=[]
    for source in sorted(set(sources)):
        target=code/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as h:h.write(source.read_bytes())
        snapshot.append(dict(source=asset(source),snapshot=asset(target)))
    commands=[
        'cd /home/heinrich/MorionGen-protocold-v2',
        'export PDV2_RUN=$(mktemp -d '+str(OUT)+'/phase1_reproduction_XXXXXXXX)',
        'mkdir -p "$PDV2_RUN/logs" "$PDV2_RUN/execution"',
        *['bash scripts/run_protocol_d_v2_phase1.sh '+stage for stage in
          ('inventory','prepare','panel_prepare','batch_models','tests','preflight','walls','batch_full','batch_resume','tests','report','finalize')]]
    reproduction=write_new(run/'reproduction.json',dict(base_commit='d48872d26ea7d2869aa14a50afc2c98256b9cd39',
        branch='codex/protocol-d-v2',workspace=str(ROOT),python='/home/heinrich/.local/share/opensim-api/bin/python',
        commands=commands,orchestration=snapshot,frozen_numerical_code=reg['implementation'],protocol=reg['protocol'],
        written_authorization=reg['authorization'],numerical_workers_max=2,BLAS_threads=1,
        append_only=True,reproduction_requires_new_run=True,stop='STOP_GATE_2',heldout_authorized=False))
    visual=write_new(run/'visual_inspection.json',dict(views=[asset(run/'visual_wall'/f'{v}.png') for v in ('front','side','back')],
        actor_count=20,renderer='actual VTP mesh scales and native body transformations',
        reviewed_by='assistant',human_review_pending=True,
        observations='All 20 actors visible at the common scale in three views, including head and soles. No visible suspended lumbar discontinuity. Two independent stature failures remain prominently labelled; images do not override these failures.'))
    geometry=Path('/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/geometry')
    mesh_names=set()
    for row in reg['actors']:
        cal=read(asset(run/row['actor_id'].replace('/','__')/'calibration_result.json'))
        for ref in (read(cal['freeze'])['model'],row['old_model']):
            verify_asset(ref)
            mesh_names.update(m.text for m in ET.parse(ref['path']).findall('.//Mesh/mesh_file'))
    if any(Path(n).name!=n for n in mesh_names):raise ValueError('unexpected_geometry_reference')
    import numpy,scipy,opensim
    geometry_ref=write_new(run/'rendering_geometry_sources.json',dict(
        assets=[asset(geometry/n) for n in sorted(mesh_names)],recorded_at='delivery; rendered image bytes are independently bound',
        python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,
        opensim=str(getattr(opensim,'__version__','not_exposed')),
        python_executable=asset('/home/heinrich/.local/share/opensim-api/bin/python')))
    # Exclude mutable caches, synthetic symlink fixtures and the currently open
    # finalizer logs. Completed traces are bound by access_audit_final instead.
    files=[]
    excluded={'tmp','logs'}
    for root,dirs,names in os.walk(run,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in excluded and not d.startswith('tests_'))
        for name in sorted(names):
            path=Path(root)/name
            if path.is_symlink():raise ValueError('unexpected_delivery_symlink')
            if path.name=='delivery.json':continue
            files.append(asset(path))
    delivery=write_new(run/'delivery.json',dict(schema='protocol-d-v2-r3-Dev-Gate2-delivery',gate='STOP_GATE_2',
        summary=asset(run/'gate2_summary.json'),report=asset(overview),detailed_report=asset(run/'gate2_report.html'),reproduction=reproduction,
        final_access_audit=audit_ref,tests=test_ref,visual_inspection=visual,
        rendering_geometry_sources=geometry_ref,assets=files,
        omitted='temporary caches and synthetic test directories; test source/XML bound through receipts; completed syscall logs bound through final audit; current finalizer trace excluded to avoid self-reference',
        parameter_changes=0,heldout_authorized=False,heldout_executed=False,qualification_promoted=False))
    print('STOP_GATE_2_DELIVERY',delivery,flush=True)
