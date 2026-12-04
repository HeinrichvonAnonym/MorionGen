#!/usr/bin/env bash
# The complete process tree (including strace and both workers) shares 6 GB.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_run="${PDV2_RUN:?Set PDV2_RUN to a newly created phase2_* directory}"
task_output=/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_protocol_d_v2
[[ "$task_run" == "$task_output"/phase2_* && -d "$task_run" && $# -gt 0 ]]
task_workers="${PDV2_WORKERS:-1}"
[[ "$task_workers" == 1 || "$task_workers" == 2 ]]
if [[ "${PDV2_INSIDE_LIMIT:-0}" != 1 ]]; then
  task_stamp="$(date +%s%N)"
  task_unit="pdv2-${task_run##*/}-$task_stamp"
  systemd-run --user --unit="$task_unit" -p MemoryAccounting=yes \
    -p MemoryMax=6000000000 -p MemoryHigh=5500000000 -p MemorySwapMax=0 \
    -p "StandardOutput=append:$task_run/service_$task_stamp.log" \
    -p "StandardError=append:$task_run/service_$task_stamp.log" \
    --setenv="PDV2_RUN=$task_run" --setenv="PDV2_WORKERS=$task_workers" \
    --setenv=PDV2_INSIDE_LIMIT=1 --setenv="PDV2_RESOURCE_STAMP=$task_stamp" \
    /bin/bash "$task_root/scripts/run_protocol_d_v2_phase2_limited.sh" "$@"
  printf '%s\n' "$task_unit.service"
  exit
fi
cd "$task_root"
mkdir -p "$task_run/execution"
/usr/bin/python3 -B - "$task_run" "$PDV2_RESOURCE_STAMP" <<'PY' &
import json,sys,time
from pathlib import Path
cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
with (Path(sys.argv[1])/'execution'/('resource_'+sys.argv[2]+'.jsonl')).open('x',buffering=1) as h:
    while True:
        d=dict(time_ns=time.time_ns(),cgroup=str(cg))
        for name in ('memory.current','memory.max','memory.high','memory.swap.current','memory.swap.max','memory.events'):
            d[name]=(cg/name).read_text().strip()
        h.write(json.dumps(d)+'\n');time.sleep(1)
PY
task_monitor=$!
trap 'kill "$task_monitor" 2>/dev/null || true; wait "$task_monitor" 2>/dev/null || true' EXIT
for task_stage in "$@"; do
  bash scripts/run_protocol_d_v2_phase2.sh "$task_stage"
done
