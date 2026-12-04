"""Append-only regression delivery; the data-analysis traces are all sealed."""
import os,json,time,platform,xml.etree.ElementTree as ET
from pathlib import Path
from . import *
from .report import access_audit


def finalize(run):
    summary=read(asset(run/'phase2_summary.json'));reg=read(asset(run/'registration.json'))
    if summary['actors_total']!=12 or summary['completed_K_fits']!=669:raise ValueError('incomplete_regression')
    for ref in reg['implementation']+[reg['protocol']]+reg['frozen_phase1_code']:verify_asset(ref)
    tests=[read(read(asset(p))) for p in sorted(run.glob('test_receipt_*.json'))]
    if not tests or tests[-1]['exit_code']:raise ValueError('tests_not_passed')
    audit=access_audit(run)
    write_new(run/('access_audit_attempt_'+str(time.time_ns())+'.json'),audit)
    if not audit['passed']:raise ValueError('access_audit_failed')
    audit_ref=write_new(run/'access_audit_final.json',audit)
    resource=[]
    for path in sorted((run/'execution').glob('resource_*.jsonl')):
        if path.name=='resource_'+os.environ.get('PDV2_RESOURCE_STAMP','')+'.jsonl':continue
        count=0;peak=0;events={}
        for line in path.open():
            r=json.loads(line);count+=1
            if r['memory.max']=='max' or int(r['memory.max'])>6000000000 or r['memory.swap.max']!='0':raise ValueError('memory_cap_not_enforced')
            peak=max(peak,int(r['memory.current']))
            for k,v in (s.split() for s in r['memory.events'].splitlines()):events[k]=max(events.get(k,0),int(v))
        resource.append(dict(log=asset(path),samples=count,sampled_peak_bytes=peak,events=events))
    resource_ref=write_new(run/'resource_audit.json',dict(aggregate_memory_max_bytes=6000000000,swap_max_bytes=0,
        workers_max=2,BLAS_threads=1,monitors=resource,
        per_stage_cgroup_receipts=[asset(p) for p in sorted((run/'execution').glob('memory_*.json'))],
        peak_policy='1-second sampled memory.current is a lower bound on peak; kernel memory.max enforces the aggregate cap',
        abandoned_run='phase2_gk1v78ss',old_run_assets_reused=False))
    geometry=read(asset(DEV_RUN/'rendering_geometry_sources.json'))
    for ref in geometry['assets']:verify_asset(ref)
    write_new(run/'rendering_geometry_sources.json',geometry)
    code=run/'implementation_snapshot';code.mkdir(exist_ok=False)
    sources=list((ROOT/'utils/motiogen/evalkit/alignment/protocol_d_v2_phase2').glob('*.py'))
    sources += [ROOT/'python/scripts/protocol_d_v2_phase2.py',ROOT/'python/tests/test_protocol_d_v2_phase2.py',
        ROOT/'scripts/run_protocol_d_v2_phase2.sh',ROOT/'scripts/run_protocol_d_v2_phase2_limited.sh']
    sources += [Path(r['path']) for r in reg['frozen_phase1_code']+reg['implementation']+[reg['protocol']]]
    from .relocation import identities
    sources += [Path(r['path']) for r in identities().values()]
    snapshot=[]
    for source in sorted(set(sources)):
        target=code/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as h:h.write(source.read_bytes())
        snapshot.append(dict(source=asset(source),snapshot=asset(target)))
    reproduction=write_new(run/'reproduction.json',dict(label=LABEL,base_frozen_commit='29636538',workspace=str(ROOT),
        python='/home/heinrich/.local/share/opensim-api/bin/python',source_snapshot=snapshot,
        commands=['cd '+str(ROOT),'export PDV2_RUN=$(mktemp -d '+str(OUT)+'/phase2_XXXXXXXX)',
            'PDV2_WORKERS=1 bash scripts/run_protocol_d_v2_phase2_limited.sh inventory prepare panel_prepare xtip_prepare xtip_scoring_prepare solver_preflight tests batch_models walls batch_full tests report finalize'],
        resource_policy='One aggregate cgroup; hard 6 GB, swap disabled, maximum two numerical workers; BLAS single thread',
        append_only=True,parameter_changes=0,second_blind_test_claim=False,stop='AWAIT_FINAL_REVIEW'))
    files=[]
    for root,dirs,names in os.walk(run,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in ('tmp','logs') and not d.startswith('tests_'))
        for name in sorted(names):
            p=Path(root)/name
            if p.is_symlink():raise ValueError('unexpected_delivery_symlink')
            if p.name=='delivery.json' or p.name.startswith('resource_') and p.suffix=='.jsonl':continue
            files.append(asset(p))
    delivery=write_new(run/'delivery.json',dict(schema='protocol-d-v2-phase2-regression-delivery',label=LABEL,
        summary=asset(run/'phase2_summary.json'),report=asset(run/'phase2_report.html'),final_access_audit=audit_ref,
        resources=resource_ref,tests=tests[-1],reproduction=reproduction,assets=files,
        omitted='Temporary caches; completed strace files bound by final audit; current audit trace excluded to avoid self-reference; current finalizer resource monitor excluded; all completed numerical monitor logs bound',
        parameter_changes=0,second_blind_test_claim=False,qualification_promoted=False,stop='AWAIT_FINAL_REVIEW'))
    print('PHASE2_FINAL_REVIEW_DELIVERY',delivery,flush=True)
