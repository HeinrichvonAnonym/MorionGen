#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$task_root/utils:$task_root/utils/motiogen:$task_root/python/tests${PYTHONPATH:+:$PYTHONPATH}"
exec /home/heinrich/.local/share/opensim-api/bin/python -B "$@"
