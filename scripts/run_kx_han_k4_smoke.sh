#!/usr/bin/env bash
set -euo pipefail

task_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task_python=${KX_CONTROLLER_PYTHON:-/home/heinrich/anaconda3/bin/python}
task_run=${KX_HAN_RUN_ROOT:-/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/kx_han_k4_smoke_20261122}
task_phase=${1:-all}

export PYTHONNOUSERSITE=1
exec nice -n "${KX_NICE:-10}" "$task_python" \
  "$task_root/python/scripts/kx_han_k4_pilot.py" "$task_phase" \
  --run "$task_run" --workers 2
