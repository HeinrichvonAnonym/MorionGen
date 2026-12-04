#!/usr/bin/env bash
set -euo pipefail

NUM_SHARDS="${1:-8}"
MODE="${2:-full}"
ROOT="/home/heinrich/MorionGen-k2-handoff"
OUT_HELDOUT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m1_opencap_heldout"
PY="/home/heinrich/.local/share/opensim-api/bin/python"
PYTEST="/home/heinrich/.local/share/opensim-api/bin/pytest"

mkdir -p "$OUT_HELDOUT/logs"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="utils:python/scripts"
export PYTHONDONTWRITEBYTECODE=1

if [[ "$MODE" != "--from-aggregate" ]]; then
  echo "=== [1/4] Launching $NUM_SHARDS independent strace-wrapped M1 Held-out worker shards (141 primary PhysON + 18 DJ PhysOFF ref) ==="
  pids=()
  for ((k = 0; k < NUM_SHARDS; k++)); do
    trace_file="$OUT_HELDOUT/logs/phase3_02_heldout_shard_${k}.trace"
    rm -f "$trace_file"
    strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$trace_file" \
      "$PY" -B python/scripts/m1_opencap_heldout_run.py \
      --shard-index "$k" --num-shards "$NUM_SHARDS" &
    pids+=("$!")
  done

  fail_flag=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail_flag=1
    fi
  done
  if [[ "$fail_flag" -ne 0 ]]; then
    echo "ERROR: One or more M1 Held-out worker shards failed!" >&2
    exit 1
  fi
else
  echo "=== [1/4] Preserving existing $NUM_SHARDS full-execution shard straces and resuming at [2/4] ==="
fi

echo "=== [2/4] Aggregating Held-out runs (Dual-reported Metrics A, B, C, D + Dev comparison) under strace ==="
rm -f "$OUT_HELDOUT/logs/phase3_03_aggregate.trace"
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$OUT_HELDOUT/logs/phase3_03_aggregate.trace" \
  "$PY" -B python/scripts/m1_opencap_heldout_run.py --aggregate-only

echo "=== [3/4] Running Phase 3 Held-out pytest suite under strace ==="
rm -f "$OUT_HELDOUT/logs/phase3_04_pytest_final.trace"
M1_ALLOW_TMP_WRITE=1 strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "$OUT_HELDOUT/logs/phase3_04_pytest_final.trace" \
  "$PYTEST" -q -o cache_dir="$OUT_HELDOUT/pytest_cache" python/tests/test_m1_opencap_heldout.py

echo "=== [4/4] Running whole-process strace + ZIP member + SHA-256 preservation audit ==="
rm -f "$OUT_HELDOUT/access_acceptance_step1.json"
"$PY" -B python/scripts/m1_opencap_heldout_audit.py --receipt access_acceptance.json
echo "=== ALL PHASE 3 HELD-OUT STEPS COMPLETED WITH ZERO VIOLATIONS ==="
