#!/usr/bin/env bash
set -euo pipefail

cd /home/heinrich/MorionGen-k2-handoff

SO_HZ="${1:-25.0}"
PRIMARY_CUTOFF_HZ="${2:-6.0}"
ALT_CUTOFF_HZ="${3:-10.0}"
W_RHYTHM="${4:-0.05}"
NECK_RESERVE_NM="${5:-0.1}"
PRIMARY_PHYS_ON="${6:-1}"
NUM_SHARDS="${7:-8}"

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

echo "[M3-DEV] Stage 1/2: Prebuilding cached HYOID actor models..."
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m3_prep_models.trace" \
  "${PY}" -B python/scripts/m3_hyoid_dev_worker.py \
    --stage prep_models \
    --neck-reserve-nm "${NECK_RESERVE_NM}" \
    > "${LOG_DIR}/phase2_m3_prep_models.out" 2>&1

echo "[M3-DEV] Stage 2/2: Running 48-window Exp1+Exp2+Exp3 across ${NUM_SHARDS} shards..."
pids=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  shard_tag=$(printf "%02d" "${s}")
  trace_file="${LOG_DIR}/phase2_m3_dev_shard_${shard_tag}.trace"
  stdout_file="${LOG_DIR}/phase2_m3_dev_shard_${shard_tag}.out"
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${trace_file}" \
    "${PY}" -B python/scripts/m3_hyoid_dev_worker.py \
      --stage shard \
      --shard-id "${s}" \
      --num-shards "${NUM_SHARDS}" \
      --so-hz "${SO_HZ}" \
      --primary-cutoff-hz "${PRIMARY_CUTOFF_HZ}" \
      --alt-cutoff-hz "${ALT_CUTOFF_HZ}" \
      --w-rhythm "${W_RHYTHM}" \
      --neck-reserve-nm "${NECK_RESERVE_NM}" \
      --primary-phys-on "${PRIMARY_PHYS_ON}" \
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
  echo "[M3-DEV] At least one shard failed!" >&2
  exit 1
fi
echo "[M3-DEV] All ${NUM_SHARDS} shards completed cleanly."
