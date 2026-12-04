#!/usr/bin/env bash
set -euo pipefail

POLICY="${1:-analyzetool_iir10}"
NUM_SHARDS="${2:-8}"
ROOT="/home/heinrich/MorionGen-k2-handoff"
OUT_PILOT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m1_opencap_pilot"
PY="/home/heinrich/.local/share/opensim-api/bin/python"
PYTEST="/home/heinrich/.local/share/opensim-api/bin/pytest"

mkdir -p "$OUT_PILOT/logs"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="utils:python/scripts"

echo "=== [1/4] Launching $NUM_SHARDS independent strace-wrapped M1 Dev worker shards (policy=$POLICY) ==="
pids=()
for ((k = 0; k < NUM_SHARDS; k++)); do
  trace_file="$OUT_PILOT/logs/phase2_03_dev_shard_${k}.trace"
  rm -f "$trace_file"
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$trace_file" \
    "$PY" -B python/scripts/m1_opencap_run_dev.py \
    --shard-index "$k" --num-shards "$NUM_SHARDS" --coord-filter-policy "$POLICY" &
  pids+=("$!")
done

fail_flag=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail_flag=1
  fi
done
if [[ "$fail_flag" -ne 0 ]]; then
  echo "ERROR: One or more M1 Dev worker shards failed!" >&2
  exit 1
fi

echo "=== [2/4] Aggregating 282 Dev runs (Metrics A, B, C, D) under strace ==="
rm -f "$OUT_PILOT/logs/phase2_04_aggregate.trace"
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$OUT_PILOT/logs/phase2_04_aggregate.trace" \
  "$PY" -B python/scripts/m1_opencap_run_dev.py \
  --aggregate-only --coord-filter-policy "$POLICY"

echo "=== [3/4] Running pytest M1 unit test suite under strace ==="
rm -f "$OUT_PILOT/logs/phase2_05_pytest_final.trace"
PYTHONDONTWRITEBYTECODE=1 M1_ALLOW_TMP_WRITE=1 strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$OUT_PILOT/logs/phase2_05_pytest_final.trace" \
  "$PYTEST" -q -o cache_dir="$OUT_PILOT/pytest_cache" python/tests/test_m1_opencap_pilot.py

echo "=== [4/4] Running whole-process strace + ZIP member + SHA-256 preservation audit ==="
"$PY" -B python/scripts/m1_opencap_access_audit.py --receipt access_acceptance.json
echo "=== ALL PHASE 2 STEPS COMPLETED WITH ZERO VIOLATIONS ==="
