"""Explicit written-approval Phase 1 entry; never opens held-out actors."""
import argparse
import time
from pathlib import Path
from motiogen.evalkit.alignment.protocol_d_v2.access import OUT, require_actor, install_guard
from motiogen.evalkit.alignment.protocol_d_v2.sandbox import install_write_sandbox


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--run',required=True)
    parser.add_argument('--actor')
    args=parser.parse_args()
    run=Path(args.run)
    if not run.is_relative_to(OUT) or not run.name.startswith('phase1_'):
        raise PermissionError('new_phase1_run_required')
    if args.actor:require_actor(args.actor,phase='dev')
    install_write_sandbox(OUT)
    guard=install_guard(run/'logs'/('python_'+args.stage+'_'+str(time.time_ns())+'.jsonl'))
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import osim
    osim()
    from motiogen.evalkit.alignment.protocol_d_v2.access import ROOT
    from motiogen.evalkit.alignment.artifacts import asset,write_new
    stamp=str(time.time_ns())
    sources=list((ROOT/'utils/motiogen/evalkit/alignment/protocol_d_v2_phase1').glob('*.py'))
    sources += [Path(__file__),ROOT/'scripts/run_protocol_d_v2_phase1.sh']
    write_new(run/'execution'/('implementation_'+args.stage+'_'+stamp+'.json'),dict(stage=args.stage,actor=args.actor,
        code=[asset(p) for p in sorted(sources)],frozen_numerical_modules='r3 registration implementation checked separately before actor execution'))
    from motiogen.evalkit.alignment.protocol_d_v2_phase1 import run_stage
    run_stage(args.stage,run,args.actor)
    if args.stage in ('xtip','proxy'):
        from motiogen.evalkit.alignment.protocol_d_v2_phase1.recovery import drain_one
        drain_one(run)
    if guard['denied']:raise PermissionError('unexpected_denied_access')


if __name__=='__main__':main()
