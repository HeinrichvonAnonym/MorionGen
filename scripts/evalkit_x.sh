#!/usr/bin/env bash
set -euo pipefail
X_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MORIONGEN_DATA_ROOT:?Set MORIONGEN_DATA_ROOT to the mounted external data volume}"
X_COMMAND="${1:---help}"
case "$X_COMMAND" in
  inventory-han|export-han|export-han-model|audit-han-force) X_PYTHON="${MORIONGEN_NIMBLE_PYTHON:-$MORIONGEN_DATA_ROOT/envs/motiogen-addb/bin/python}" ;;
  *) X_PYTHON="${MORIONGEN_X_PYTHON:-$MORIONGEN_DATA_ROOT/envs/motiogen-x/bin/python}" ;;
esac
if [[ ! -x "$X_PYTHON" ]]; then
  echo "Configured X environment is missing: $X_PYTHON" >&2
  exit 2
fi
X_RUN_DIR="${MORIONGEN_X_RUN_DIR:-$X_REPO_ROOT/develop_logs/test_runs/20261122_x_v1}"
mkdir -p "$X_RUN_DIR"
cd "$X_RUN_DIR"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$X_PYTHON" "$X_REPO_ROOT/python/scripts/evalkit_x.py" --data-root "$MORIONGEN_DATA_ROOT" "$@"
