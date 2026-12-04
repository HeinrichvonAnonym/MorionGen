#!/usr/bin/env bash
set -euo pipefail
task_stage="${1:-review}"
[[ "$task_stage" == review || "$task_stage" == gate ]]
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_output=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2
task_run="${PDV2_RUN:?Set PDV2_RUN to the completed phase0 run}"
[[ "$task_run" == "$task_output"/phase0_* && -f "$task_run/gate1_summary.json" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$task_root/utils:$task_root/utils/motiogen" TMPDIR="$task_run/tmp"
task_trace=$(mktemp "$task_run/logs/syscalls_review_XXXXXXXX.trace")
task_log=$(mktemp "$task_run/logs/review_XXXXXXXX.log")
export PDV2_TRACE="$task_trace"
cd "$task_run"
strace -f -s 4096 -yy -e trace=%file,getdents64 -o "$task_trace" \
 /home/heinrich/.local/share/opensim-api/bin/python -B -m motiogen.evalkit.alignment.protocol_d_v2."$task_stage" --run "$task_run" 2>&1 | tee "$task_log"
