#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_output=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2
task_run="${PDV2_RUN:?Set PDV2_RUN to the new Phase 2 run}"
[[ "$task_run" == "$task_output"/phase2_* && -d "$task_run" ]]
mkdir -p "$task_run/logs" "$task_run/tmp/fontconfig" "$task_run/execution"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export PYTHONPATH="$task_root/utils:$task_root/utils/motiogen:$task_root/python/scripts"
export TMPDIR="$task_run/tmp" MPLCONFIGDIR="$task_run/tmp/matplotlib" XDG_CACHE_HOME="$task_run/tmp/cache"
task_fonts=$(mktemp "$task_run/tmp/fonts_XXXXXXXX.conf")
cat > "$task_fonts" <<EOF
<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig><dir>/usr/share/fonts</dir><cachedir>$task_run/tmp/fontconfig</cachedir></fontconfig>
EOF
export FONTCONFIG_FILE="$task_fonts" FONTCONFIG_PATH="$task_run/tmp"
task_trace=$(mktemp "$task_run/logs/syscalls_XXXXXXXX.trace")
task_log=$(mktemp "$task_run/logs/process_XXXXXXXX.log")
export PDV2_TRACE="$task_trace"
cd "$task_run"
strace -f -s 4096 -yy -e trace=%file,getdents64 -o "$task_trace" \
 /home/heinrich/.local/share/opensim-api/bin/python -B "$task_root/python/scripts/protocol_d_v2_phase2.py" "$@" --run "$task_run" 2>&1 | tee "$task_log"
