#!/usr/bin/env bash
set -euo pipefail

cd /home/heinrich/MorionGen-k2-handoff

NUM_SHARDS="${1:-8}"

OUT_HELDOUT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation/heldout_phase3"
LOG_DIR="${OUT_HELDOUT}/logs"
mkdir -p "${LOG_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="utils:python/scripts"

PY="/home/heinrich/.local/share/opensim-api/bin/python"

echo "[M3-HELDOUT] Stage 1/2: Prebuilding cached HYOID actor models..."
M2_M3_ACTIVE_TRACE_NAME="phase3_m3_prep_models.trace" \
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase3_m3_prep_models.trace" \
  "${PY}" -B python/scripts/m3_hyoid_heldout_worker.py \
    --stage prep_models \
    > "${LOG_DIR}/phase3_m3_prep_models.out" 2>&1

echo "[M3-HELDOUT] Stage 2/2: Running 28-window Exp1+Exp2+Exp3 across ${NUM_SHARDS} shards..."
pids=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  shard_tag=$(printf "%02d" "${s}")
  trace_name="phase3_m3_heldout_shard_${shard_tag}.trace"
  trace_file="${LOG_DIR}/${trace_name}"
  stdout_file="${LOG_DIR}/phase3_m3_heldout_shard_${shard_tag}.out"
  M2_M3_ACTIVE_TRACE_NAME="${trace_name}" \
    strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${trace_file}" \
    "${PY}" -B python/scripts/m3_hyoid_heldout_worker.py \
      --stage shard \
      --shard-id "${s}" \
      --num-shards "${NUM_SHARDS}" \
      > "${stdout_file}" 2>&1 &
  pids+=("$!")
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    fail=1
  fi
done

if [[ "${fail}" -ne 0 ]]; then
  echo "[M3-HELDOUT] At least one shard failed!" >&2
  exit 1
fi
echo "[M3-HELDOUT] All ${NUM_SHARDS} shards completed cleanly."
