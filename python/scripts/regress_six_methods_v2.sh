#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
kind=$1
stage=$2/$kind
mkdir "$stage"
disk=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen
checkout=/home/heinrich/MorionGen-k2-handoff
py=/home/heinrich/.local/share/opensim-api/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cmd=(bwrap --ro-bind / / --unshare-net --dev /dev --proc /proc --tmpfs /tmp --tmpfs "$disk/datasets" --tmpfs "$disk/batch_runs" --tmpfs "$disk/eval_runs" --bind "$stage" "$stage")
case "$kind" in
optical)
 exec "$py" -B python/scripts/six_methods_optical_regression.py "$stage"
;;
wrapper)
 export PYTHONPATH="$PWD/packages/kineload/src:$PWD/utils:$PWD/python/scripts"
 exec "$py" -B -m pytest -q -p no:cacheprovider packages/kineload/tests python/tests/test_six_methods_reporting.py python/tests/test_benchmark_8baselines_phase0.py > "$stage/tests.log" 2>&1
;;
s7)
 files=("$checkout"/python/tests/test_s7*.py)
;;
pd)
 checkout=/home/heinrich/MorionGen-protocold-v2
 files=("$checkout"/python/tests/test_protocol_d_v2.py)
;;
kx2a|kx2b)
 track=${kind:3}
 export X4_TRACED=1 X4_PROCESS_GUARD=1 PYTHONSAFEPATH=1
 export "KX2${track^^}_MODE=preflight"
 if [[ $kind == kx2a ]]; then dest=$disk/outputs/20261130_kx2a_k_heldout_blind; else dest=$disk/outputs/20261130_kx2b_han_kxtest_blind; fi
 mkdir -p "$stage/work/logs" "$stage/work/protocol"
 cp "$dest/protocol/preregistration.json" "$stage/work/protocol/"
 cmd+=(--bind "$stage/work" "$dest" --chdir "$dest")
 export TMPDIR="$dest" X4_CURRENT_TRACE="$dest/logs/regression.trace"
 files=("$checkout/python/tests/test_$kind.py")
;;
*) echo "unknown suite: $kind" >&2; exit 2;;
esac
export PYTHONPATH="$checkout/utils:$checkout/utils/motiogen:$checkout/python/scripts"
if [[ $kind == kx2* ]]; then export PYTHONPATH="$checkout/python/${kind}_bootstrap:$PYTHONPATH"; else cmd+=(--chdir "$stage"); fi
if [[ $kind == pd ]]; then
 # Landlock regression explicitly installs permissions for its registered output root.
 dest=$disk/outputs/20261202_protocol_d_v2; mkdir -p "$stage/work"; cmd+=(--bind "$stage/work" "$dest/tests_r3_CrBuBSaS"); export TMPDIR="$dest/tests_r3_CrBuBSaS"
fi
for part in utils python/scripts python/tests config; do cmd+=(--ro-bind "$PWD/$part" "$checkout/$part"); done
exec strace -f -yy -e trace=%file -o "$stage/regression.trace" "${cmd[@]}" "$py" -B -m pytest -q -p no:cacheprovider "${files[@]}" > "$stage/tests.log" 2>&1
