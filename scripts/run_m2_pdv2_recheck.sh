#!/usr/bin/env bash
set -euo pipefail

COHORT="${1:?Usage: $0 <dev|heldout|all> [num_shards<=4] [batch_tag]}"
NUM_SHARDS="${2:-4}"
BATCH_TAG="${3:-b1}"

if [[ ! "${NUM_SHARDS}" =~ ^[1-4]$ ]]; then
  echo "[ERROR] NUM_SHARDS=${NUM_SHARDS} violates hard memory cap (must be 1..4)." >&2
  exit 2
fi

REPO_ROOT="/home/heinrich/MorionGen-k2-handoff"
PY_BIN="/home/heinrich/.local/share/opensim-api/bin/python"
OUT_RECHECK="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation/m2_protocol_d_v2_j_recheck"
LOG_DIR="${OUT_RECHECK}/logs"
mkdir -p "${LOG_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH="utils:python/scripts"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

pids=()
for (( s=0; s<NUM_SHARDS; s++ )); do
  s_tag=$(printf "%02d" "${s}")
  trace_file="${LOG_DIR}/recheck_${COHORT}_${BATCH_TAG}_shard_${s_tag}.trace"
  stdout_log="${LOG_DIR}/recheck_${COHORT}_${BATCH_TAG}_shard_${s_tag}.stdout.log"
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${trace_file}" \
    "${PY_BIN}" python/scripts/m2_pdv2_recheck_worker.py \
      --cohort "${COHORT}" \
      --shard-id "${s}" \
      --num-shards "${NUM_SHARDS}" \
    > "${stdout_log}" 2>&1 &
  pids+=("$!")
done

rc_any=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    rc_any=1
  fi
done

if [[ "${rc_any}" -ne 0 ]]; then
  echo "[ERROR] One or more shards failed for cohort=${COHORT} batch=${BATCH_TAG}." >&2
  exit 1
fi
echo "[OK] Completed M2 Protocol D v2 J recheck cohort=${COHORT} batch=${BATCH_TAG} (${NUM_SHARDS} shards)."
