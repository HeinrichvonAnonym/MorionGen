"""Orchestration only; scientific Protocol D v2 r3 stays byte-frozen."""
from pathlib import Path
import json
from ..artifacts import asset,write_new,verify_asset
from ..core._io import read
from ..protocol_d_v2.access import ROOT,OUT,dev_actors,require_actor

R3=OUT/'phase0_iIVL6nlc'
HISTORY=OUT.parent


def run_stage(stage,run,actor=None):
    if stage=='tests':
        from .tests import run_tests
        return run_tests(run)
    if stage=='walls':
        from .visuals import walls
        return walls(run)
    if stage.startswith('batch_'):
        from .schedule import batch
        return batch(run,stage.removeprefix('batch_'))
    if stage=='inventory':return inventory(run)
    if stage=='prepare':
        from .models import prepare
        return prepare(run)
    if stage=='models':
        from .models import calibrate_actor,anatomy_actor
        calibrate_actor(run,actor)
        return anatomy_actor(run,actor)
    if stage=='native':
        from .kinematics import native_actor
        return native_actor(run,actor)
    if stage=='panel_prepare':
        from .panel import prepare_panel
        return prepare_panel(run)
    if stage=='stress':
        from .stress import stress_actor
        return stress_actor(run,actor)
    if stage=='forces':
        from .forces import forces_actor
        return forces_actor(run,actor)
    if stage=='proxy':
        from .proxy import proxy_actor
        return proxy_actor(run,actor)
    if stage=='xtip':
        from .experiments import xtip_actor
        return xtip_actor(run,actor)
    if stage=='propagation':
        from .experiments import propagation_actor
        return propagation_actor(run,actor)
    if stage=='report':
        from .report import report
        return report(run)
    if stage=='preflight':
        from .preflight import run_preflight
        return run_preflight(run)
    if stage=='finalize':
        from .delivery import finalize
        return finalize(run)
    raise ValueError(stage)


def inventory(run):
    """Only allowlisted registration metadata; no actor payload traversal."""
    roster=dev_actors()
    frozen=read(asset(R3/'registration.json'))
    for ref in frozen['implementation']:verify_asset(ref)
    verify_asset(frozen['protocol'])
    rows=[]
    for label,folder in [('dev','20261128_s6_16dev_actor_projection'),('han','20261129_s8_prep_han_kxdev_and_k2_stress')]:
        regref=asset(HISTORY/folder/'registration.json');reg=read(regref)
        for a in reg['actors']:
            if a['actor_id'] not in roster:continue
            require_actor(a['actor_id'],phase='dev')
            rows.append(dict(actor=a['actor_id'],keys=list(a),motions=len(a['motions']),
                calibration=[m['motion_id'] for m in a['motions'] if m['role']=='calibration'],
                validation_motions=sum(m['role']=='validation' for m in a['motions']),
                validation_frames=sum(m['expected_frames'] for m in a['motions'] if m['role']=='validation'),
                motion_example=a['motions'][0],registration=regref))
    panels={}
    for filename in ('s7_development_panel_v2.json','s8_prep_part2_han_k2_stress_v1.json','s7_k2_fixed_actor_v2.json'):
        d=read(asset(ROOT/'config/evalkit_osim_alignment_v1'/filename))
        panels[filename]=dict(keys=list(d),sample={k:(v[:1] if isinstance(v,list) else v) for k,v in d.items() if k in ('windows','actors','methods','output_root','panel','routes')})
    x=read(asset(HISTORY/'20261129_s8_core1_han_force_audit_and_closure/registration.json'))
    han=[{k:a[k] for k in ('actor_id','mass_kg','height_m')} for a in x['actors'] if a['actor_id'] in roster]
    result=dict(actors=rows,panels=panels,han=han,frozen_implementation_verified=True)
    write_new(run/'inventory.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
