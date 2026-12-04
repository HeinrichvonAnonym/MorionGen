"""Explicit user-pause checkpoints; reuse only hash-verified completed records."""
import json,time
from pathlib import Path
from . import *
from .access import require_actor


def references(value):
    if isinstance(value,dict):
        if set(value)=={'path','sha256'}:yield value
        else:
            for item in value.values():yield from references(item)
    elif isinstance(value,list):
        for item in value:yield from references(item)


def verified_outputs(run,refs):
    seen={}
    def visit(ref):
        path=Path(ref['path'])
        if not path.is_relative_to(run):return
        if str(path) in seen:
            if seen[str(path)]!=ref:raise ValueError('checkpoint_conflicting_identity')
            return
        verify_asset(ref);seen[str(path)]=ref
        if path.suffix=='.json':
            for child in references(read(ref)):visit(child)
    for ref in refs:visit(ref)
    return list(seen.values())


def save_checkpoint(run):
    reg=read(asset(run/'registration.json'));actors=[];all_refs=[]
    stages=('calibration','model_audit','native','stress','forces','qualified_closure','propagation','xtip','proxy')
    for row in reg['actors']:
        actor=row['actor_id'];dest=run/require_actor(actor)
        completed={stage:asset(dest/(stage+'_result.json')) for stage in stages if (dest/(stage+'_result.json')).exists()}
        partial={}
        for stage,pattern in [('forces','forces*/record_*/result.json'),('closure','qualified_X3_closure*/record_*/result.json')]:
            if ('qualified_closure' if stage=='closure' else stage) in completed:continue
            records={}
            for path in sorted(dest.glob(pattern)):
                try:record=json.loads(path.read_text())
                except json.JSONDecodeError:continue
                if record.get('actor_id')!=actor:raise ValueError('checkpoint_actor_mismatch')
                if set(record.get('branches',{}))!={'old','new'}:raise ValueError('checkpoint_incomplete_record')
                records[record['motion_id']]=asset(path)
            partial[stage]=records
        refs=list(completed.values())+[r for records in partial.values() for r in records.values()]
        all_refs.extend(refs)
        actors.append(dict(actor_id=actor,completed_stages=completed,partial_records=partial))
    assets=verified_outputs(run,all_refs)
    doc=dict(schema='protocol-d-v2-phase2-user-pause-v1',state='PAUSED_USER_SHUTDOWN',resume_requires_user_continue=True,
        registration=asset(run/'registration.json'),frozen_commit='29636538',actors=actors,verified_output_assets=assets,
        parameter_changes=0,partial_record_directories_reused=False,
        resume='PDV2_WORKERS=2 bash scripts/run_protocol_d_v2_phase2_limited.sh batch_resume',
        post_batch='PDV2_WORKERS=1 bash scripts/run_protocol_d_v2_phase2_limited.sh tests report finalize')
    ref=write_new(run/('shutdown_checkpoint_'+str(time.time_ns())+'.json'),doc)
    print('SHUTDOWN_CHECKPOINT',ref,'verified_assets',len(assets),flush=True)
    return ref


def resume_records(run,actor,stage):
    require_actor(actor);paths=sorted(run.glob('shutdown_checkpoint_*.json'))
    if not paths:return {}
    checkpoint=read(asset(paths[-1]))
    if checkpoint['registration']!=asset(run/'registration.json'):raise ValueError('checkpoint_registration_changed')
    row=next(r for r in checkpoint['actors'] if r['actor_id']==actor)
    records=row['partial_records'].get(stage,{})
    verified_outputs(run,records.values())
    if records:print(actor,'RESUME_VERIFIED_RECORDS',stage,len(records),flush=True)
    return records
