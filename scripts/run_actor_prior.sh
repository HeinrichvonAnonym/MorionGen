#!/usr/bin/env bash
# Usage: scripts/run_actor_prior.sh <registration.json> <output_dir> [workers]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${OSIM_PYTHON:-/home/heinrich/.local/share/opensim-api/bin/python}"
REG="${1:?registration json}"
OUT="${2:?output directory on data disk}"
WORKERS="${3:-4}"
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" -u "$ROOT/python/scripts/actor_prior_run.py" run \
  --registration "$REG" --output "$OUT" --workers "$WORKERS" \
  >"$OUT/controller.log" 2>&1
