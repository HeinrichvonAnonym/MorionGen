from . import *
from .access import require_actor


def execute(run,stage,actor):
    if stage=='checkpoint':
        from .checkpoint import save_checkpoint
        return save_checkpoint(run)
    if stage=='xtip_scoring_prepare':
        from .xtip_statistics import scoring_registration
        return scoring_registration(run)
    if stage=='solver_preflight':
        from .relocation import preflight
        return preflight(run)
    if stage=='inventory':return inventory(run)
    if stage=='tests':
        from .tests import run_tests
        return run_tests(run)
    if stage=='prepare':
        from .models import prepare
        return prepare(run)
    if stage=='panel_prepare':
        from .panel import prepare_panel
        return prepare_panel(run)
    if stage=='xtip_prepare':
        from .xtip_registration import prepare
        return prepare(run)
    if stage=='xtip':
        from .xtip import xtip_actor
        return xtip_actor(run,actor)
    if stage in ('walls','report','finalize'):
        if stage=='walls':
            from .visuals import walls
            return walls(run)
        if stage=='report':
            from .report import report
            return report(run)
        from .delivery import finalize
        return finalize(run)
    if stage=='models':
        from .models import calibrate_actor
        return calibrate_actor(run,actor)
    if stage in ('native','stress','proxy'):
        from .models import numerical_stage
        return numerical_stage(run,actor,stage)
    if stage in ('forces','closure'):
        from .forces import forces_actor,ensure_qualified_closure
        return (forces_actor if stage=='forces' else ensure_qualified_closure)(run,actor)
    if stage=='propagation':
        from .propagation import propagation_actor
        return propagation_actor(run,actor)
    if stage.startswith('batch_'):
        from .schedule import batch
        return batch(run,stage.removeprefix('batch_'))
    raise ValueError(stage)


def inventory(run):
    # A new written authorization is registered before actor metadata is read.
    auth=write_new(run/'authorization.json',dict(schema='protocol-d-v2-phase2-authorization',approved=True,
        approved_date='2026-12-03',scope=list(ACTORS),label=LABEL,second_blind_test_claim=False,
        frozen_commit='29636538',Dev_delivery=asset(DEV_RUN/'delivery.json'),parameter_changes=0,
        text='正式批准 Phase 2：KX2-B 三人和 KX2-A 九人，修复后零调参回归复核，完成后等待终审。',
        permanently_sealed=['Benchmark 8-baseline held-out task rows','Grouvel','LAAS','CARBON M2/M3']))
    rows=[]
    for track,root in [('A',LEGACY_A),('B',LEGACY_B)]:
        ref=asset(root/'registration.json');reg=read(ref)
        print('TRACK',track,'keys',list(reg),flush=True)
        for a in reg['actors']:
            actor=a['actor_id'];require_actor(actor)
            row=dict(actor_id=actor,track=track,registration=ref,keys=list(a),
                calibration=[m['motion_id'] for m in a['motions'] if m['role']=='calibration'],
                validation_motions=sum(m['role']=='validation' for m in a['motions']),
                validation_frames=sum(m['expected_frames'] for m in a['motions'] if m['role']=='validation'))
            rows.append(row);print(row,flush=True)
        # Exact historical metadata filenames only; no source-tree inventory.
        for name in ('capabilities.json','panel.json','conversion_gate.json','force/registration.json','force/model_registry.json'):
            p=root/name
            if p.exists():
                doc=read(asset(p));print('META',track,name,'keys',list(doc),flush=True)
    if {r['actor_id'] for r in rows}!=set(ACTORS):raise PermissionError('exact_twelve_roster_mismatch')
    write_new(run/'inventory.json',dict(authorization=auth,actors=rows,label=LABEL))
