#!/usr/bin/env bash
set -euo pipefail
task_root=/home/heinrich/MorionGen-k2-handoff
task_out=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_kx1_full_chain_freeze_and_dashboard
if [[ "${KX1_TRACED:-0}" != 1 ]]; then
    task_trace=$(mktemp "$task_out/logs/fullpath_XXXXXXXX.trace")
    exec strace -f -s 4096 -yy -e trace=%file,getdents64 -o "$task_trace" env KX1_TRACED=1 X4_TRACED=1 X4_CURRENT_TRACE="${task_trace##*/}" bash "$0" "$@"
fi
export KX1_MODE=production
if [[ "${1:-}" == --regression ]]; then
    shift
    export KX1_MODE=regression X4_OPENCAP_REGRESSION=1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 X4_PROCESS_GUARD=1
export PYTHONPATH="$task_root/python/kx1_bootstrap:$task_root/utils:$task_root/utils/motiogen:$task_root/python/tests"
export TMPDIR="$task_out/tmp" MPLCONFIGDIR="$task_out/tmp/matplotlib"
cd "$task_out"
task_log=$(mktemp "$task_out/logs/process_XXXXXXXX.log")
exec > >(tee "$task_log") 2>&1
exec /home/heinrich/.local/share/opensim-api/bin/python -B "$@"
