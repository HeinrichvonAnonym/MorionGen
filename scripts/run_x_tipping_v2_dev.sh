#!/usr/bin/env bash
set -euo pipefail
task_root=/home/heinrich/MorionGen-k2-handoff
task_out=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261201_x_tipping_v2_rigid_dev
if [[ "${X_TIP_V2_TRACED:-0}" != 1 ]]; then
  task_trace=$(mktemp "$task_out/logs/fullpath_XXXXXXXX.trace")
  exec strace -f -s 4096 -yy -e trace=%file,getdents64 -o "$task_trace" env X_TIP_V2_TRACED=1 X4_CURRENT_TRACE="${task_trace##*/}" bash "$0" "$@"
fi
if [[ "${1:-}" == --regression ]]; then
  shift
  if [[ "${1:-}" != "$task_root/python/scripts/x_tipping_v2_regression.py" ]]; then exit 64; fi
  export X_TIP_V2_HISTORICAL_REGRESSION=1 X4_OPENCAP_REGRESSION=1 X5_GC_REGRESSION=1
  export X4_PROCESS_GUARD=1 X4_TRACED=1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export PYTHONPATH="$task_root/python/x_tipping_v2_bootstrap:$task_root/utils:$task_root/utils/motiogen:$task_root/python/tests:$task_root/python/scripts"
export TMPDIR="$task_out/tmp" MPLCONFIGDIR="$task_out/tmp/matplotlib"
cd "$task_out"
task_log=$(mktemp "$task_out/logs/process_XXXXXXXX.log")
exec > >(tee "$task_log") 2>&1
exec /home/heinrich/.local/share/opensim-api/bin/python -B "$@"
