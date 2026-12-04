#!/usr/bin/env bash
set -euo pipefail

cd /home/heinrich/MorionGen-k2-handoff

STAGE="${1:-all}"
NUM_SHARDS="${2:-4}"
BATCH_TAG="${3:-}"
MAX_NEW_FRAMES="${4:-0}"

if [[ "${NUM_SHARDS}" -gt 6 || "${NUM_SHARDS}" -lt 1 ]]; then
  echo "[M2-HELDOUT] ERROR: NUM_SHARDS=${NUM_SHARDS} violates hard memory cap (must be 1..6, recommended 4)!" >&2
  exit 2
fi

OUT_HELDOUT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation/heldout_phase3"
LOG_DIR="${OUT_HELDOUT}/logs"
mkdir -p "${LOG_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=65536
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="utils:python/scripts"

PY="/home/heinrich/.local/share/opensim-api/bin/python"

run_sharded_stage() {
  local stg="$1"
  local tag_suffix=""
  local extra_args=()
  if [[ -n "${BATCH_TAG}" ]]; then
    tag_suffix="_${BATCH_TAG}"
    extra_args+=(--batch-tag "${BATCH_TAG}")
  fi
  if [[ "${MAX_NEW_FRAMES}" -gt 0 ]]; then
    extra_args+=(--max-new-frames "${MAX_NEW_FRAMES}")
  fi
  echo "[M2-HELDOUT] Running stage '${stg}${tag_suffix}' across ${NUM_SHARDS} shards (max_new_frames=${MAX_NEW_FRAMES})..."
  local pids=()
  for ((s = 0; s < NUM_SHARDS; s++)); do
    local shard_tag
    shard_tag=$(printf "%02d" "${s}")
    local trace_name="phase3_m2_${stg}${tag_suffix}_shard_${shard_tag}.trace"
    local trace_file="${LOG_DIR}/${trace_name}"
    local stdout_file="${LOG_DIR}/phase3_m2_${stg}${tag_suffix}_shard_${shard_tag}.out"
    M2_M3_ACTIVE_TRACE_NAME="${trace_name}" \
      strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${trace_file}" \
      "${PY}" -B python/scripts/m2_fbls_heldout_worker.py \
        --stage "${stg}" \
        --shard-id "${s}" \
        --num-shards "${NUM_SHARDS}" \
        "${extra_args[@]}" \
        > "${stdout_file}" 2>&1 &
    pids+=("$!")
  done

  local fail=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      fail=1
    fi
  done
  if [[ "${fail}" -ne 0 ]]; then
    echo "[M2-HELDOUT] Stage '${stg}' failed!" >&2
    exit 1
  fi
  echo "[M2-HELDOUT] Stage '${stg}' completed cleanly."
}

if [[ "${STAGE}" == "prep_actors" || "${STAGE}" == "all" ]]; then
  echo "[M2-HELDOUT] Stage: prep_actors..."
  M2_M3_ACTIVE_TRACE_NAME="phase3_m2_prep_actors.trace" \
    strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase3_m2_prep_actors.trace" \
    "${PY}" -B python/scripts/m2_fbls_heldout_worker.py \
      --stage prep_actors \
      > "${LOG_DIR}/phase3_m2_prep_actors.out" 2>&1
fi

if [[ "${STAGE}" == "ik_all" || "${STAGE}" == "all" ]]; then
  run_sharded_stage "ik_all"
fi

if [[ "${STAGE}" == "solve_exp1" || "${STAGE}" == "all" ]]; then
  run_sharded_stage "solve_exp1"
fi

if [[ "${STAGE}" == "solve_exp2" || "${STAGE}" == "all" ]]; then
  run_sharded_stage "solve_exp2"
fi
