"""Explicitly authorized post-bugfix regression, never a second blind test."""
import argparse,time,os
from pathlib import Path
from motiogen.evalkit.alignment.protocol_d_v2_phase2 import OUT,ROOT,ACTORS,read,asset,write_new,DEV_RUN,LABEL
from motiogen.evalkit.alignment.protocol_d_v2_phase2.access import require_actor,install_guard
from motiogen.evalkit.alignment.protocol_d_v2.sandbox import install_write_sandbox


def main():
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--run',required=True);p.add_argument('--actor');a=p.parse_args()
    run=Path(a.run)
    if not run.is_relative_to(OUT) or not run.name.startswith('phase2_'):raise PermissionError('new_phase2_run_required')
    if a.actor:require_actor(a.actor)
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
    limit=(cg/'memory.max').read_text().strip()
    if limit=='max' or int(limit)>6000000000 or (cg/'memory.swap.max').read_text().strip()!='0':
        raise RuntimeError('Phase2_requires_aggregate_cgroup_memory_max_6GB_and_swap_zero')
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')):
        raise RuntimeError('BLAS_single_thread_required')
    install_write_sandbox(OUT);guard=install_guard(run/'logs'/('python_'+a.stage+'_'+str(time.time_ns())+'.jsonl'))
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import osim
    osim()
    write_new(run/'execution'/('memory_'+a.stage+'_'+str(time.time_ns())+'.json'),dict(
        stage=a.stage,actor=a.actor,cgroup=str(cg),memory_max_bytes=int(limit),swap_max_bytes=0,
        memory_high_bytes=int((cg/'memory.high').read_text()),
        memory_current_bytes=int((cg/'memory.current').read_text()),memory_events=(cg/'memory.events').read_text()))
    sources=sorted((ROOT/'utils/motiogen/evalkit/alignment/protocol_d_v2_phase2').glob('*.py'))+[Path(__file__),ROOT/'scripts/run_protocol_d_v2_phase2.sh',ROOT/'scripts/run_protocol_d_v2_phase2_limited.sh']
    write_new(run/'execution'/('code_'+a.stage+'_'+str(time.time_ns())+'.json'),dict(stage=a.stage,actor=a.actor,code=[asset(f) for f in sources],label=LABEL))
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.runtime import execute
    from motiogen.evalkit.alignment.protocol_d_v2_phase2.relocation import install
    install(run)
    try:
        execute(run,a.stage,a.actor)
    finally:
        write_new(run/'execution'/('guard_'+a.stage+'_'+str(time.time_ns())+'.json'),dict(stage=a.stage,actor=a.actor,**guard))
    if guard['denied']:raise PermissionError('unexpected_denied_access')


if __name__=='__main__':main()
