#!/usr/bin/env bash
set -euo pipefail

cd /home/heinrich/MorionGen-k2-handoff

SO_HZ="${1:-10.0}"
COORD_CUTOFF_HZ="${2:-10.0}"
PELVIS_MODE="${3:-uniform_1000}"
EXP2_PHYS_ON="${4:-1}"
NUM_SHARDS="${5:-8}"

OUT_ROOT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="utils:python/scripts"

PY="/home/heinrich/.local/share/opensim-api/bin/python"

echo "[M2-DEV] Stage 1/3: Preparing 4 scaled FBLS actor models..."
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_prep_actors.trace" \
  "${PY}" -B python/scripts/m2_fbls_dev_worker.py \
    --stage prep_actors \
    --so-hz "${SO_HZ}" \
    --coord-cutoff-hz "${COORD_CUTOFF_HZ}" \
    --pelvis-mode "${PELVIS_MODE}" \
  > "${LOG_DIR}/phase2_m2_prep_actors.out" 2>&1

echo "[M2-DEV] Stage 2/3: Solving 171 FBLS IK trajectories across ${NUM_SHARDS} shards..."
pids_ik=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  shard_tag=$(printf "%02d" "${s}")
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_ik_shard_${shard_tag}.trace" \
    "${PY}" -B python/scripts/m2_fbls_dev_worker.py \
      --stage ik_all \
      --shard-id "${s}" \
      --num-shards "${NUM_SHARDS}" \
      > "${LOG_DIR}/phase2_m2_ik_shard_${shard_tag}.out" 2>&1 &
  pids_ik+=("$!")
done

fail_ik=0
for pid in "${pids_ik[@]}"; do
  if ! wait "${pid}"; then
    fail_ik=1
  fi
done
if [[ "${fail_ik}" -ne 0 ]]; then
  echo "[M2-DEV] IK shard failure!" >&2
  exit 1
fi

echo "[M2-DEV] Stage 3/3: Solving 306 FBLS ID+SO+JRF cells across ${NUM_SHARDS} shards..."
pids_so=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  shard_tag=$(printf "%02d" "${s}")
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_solve_shard_${shard_tag}.trace" \
    "${PY}" -B python/scripts/m2_fbls_dev_worker.py \
      --stage solve_all \
      --shard-id "${s}" \
      --num-shards "${NUM_SHARDS}" \
      --so-hz "${SO_HZ}" \
      --coord-cutoff-hz "${COORD_CUTOFF_HZ}" \
      --pelvis-mode "${PELVIS_MODE}" \
      --exp2-phys-on "${EXP2_PHYS_ON}" \
      > "${LOG_DIR}/phase2_m2_solve_shard_${shard_tag}.out" 2>&1 &
  pids_so+=("$!")
done

fail_so=0
for pid in "${pids_so[@]}"; do
  if ! wait "${pid}"; then
    fail_so=1
  fi
done
if [[ "${fail_so}" -ne 0 ]]; then
  echo "[M2-DEV] Solve shard failure!" >&2
  exit 1
fi

echo "[M2-DEV] All stages and ${NUM_SHARDS} shards completed cleanly."
