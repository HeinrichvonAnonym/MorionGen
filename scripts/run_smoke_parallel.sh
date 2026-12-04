#!/usr/bin/env bash
set -euo pipefail

cd /home/heinrich/MorionGen-k2-handoff
chmod +x scripts/run_m3_hyoid_dev.sh scripts/run_m2_fbls_dev.sh

OUT_ROOT="/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation"
LOG_DIR="${OUT_ROOT}/logs"
rm -f "${LOG_DIR}/phase2_m2_smoke"*.trace* "${LOG_DIR}/phase2_m3_smoke"*.trace*
rm -rf "${OUT_ROOT}/m2_fbls/smoke" "${OUT_ROOT}/m3_hyoid/smoke"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="utils:python/scripts"
PY="/home/heinrich/.local/share/opensim-api/bin/python"

echo "[SMOKE] 1/3 Prep M2 & M3 smoke caches..."
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_smoke_prep.trace" \
  "${PY}" -B python/scripts/m2_fbls_smoke.py --stage prep
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m3_smoke_prep.trace" \
  "${PY}" -B python/scripts/m3_hyoid_smoke.py --stage prep

echo "[SMOKE] 2/3 Running 8-shard M2 + M3 smoke solves..."
pids=()
for ((s = 0; s < 8; s++)); do
  st=$(printf "%02d" "${s}")
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_smoke_s${st}.trace" \
    "${PY}" -B python/scripts/m2_fbls_smoke.py --stage shard --shard-id "${s}" --num-shards 8 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

pids=()
for ((s = 0; s < 8; s++)); do
  st=$(printf "%02d" "${s}")
  strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m3_smoke_s${st}.trace" \
    "${PY}" -B python/scripts/m3_hyoid_smoke.py --stage shard --shard-id "${s}" --num-shards 8 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}"; done

echo "[SMOKE] 3/3 Finalizing M2 & M3 smoke summaries..."
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m2_smoke_fin.trace" \
  "${PY}" -B python/scripts/m2_fbls_smoke.py --stage finalize
strace -f -s 4096 -yy -e trace=%file,chdir,fchdir -o "${LOG_DIR}/phase2_m3_smoke_fin.trace" \
  "${PY}" -B python/scripts/m3_hyoid_smoke.py --stage finalize
echo "[SMOKE] ALL SMOKE TESTS COMPLETED CLEANLY."
