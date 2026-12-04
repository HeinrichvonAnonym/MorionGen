#!/usr/bin/env bash
# Usage: scripts/run_capped.sh <memory_max, e.g. 2G> <command...>
# Runs the command in a transient systemd user scope with a hard memory cap and no swap, so an overrun
# kills only this command.  Refuses to start when MemAvailable minus the cap would drop below
# RESERVE_GIB (default 4; a convention, not derived) so the desktop session keeps headroom.
set -euo pipefail
CAP="${1:?memory cap, e.g. 2G}"; shift
[ "$#" -gt 0 ] || { echo "run_capped: no command" >&2; exit 2; }
RESERVE_GIB="${RESERVE_GIB:-4}"
to_kib() { numfmt --from=iec "${1}" | awk '{printf "%d", $1/1024}'; }
avail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
cap_kib=$(to_kib "$CAP")
need_kib=$((cap_kib + RESERVE_GIB * 1024 * 1024))
if [ "$avail_kib" -lt "$need_kib" ]; then
  echo "run_capped: MemAvailable $((avail_kib / 1024)) MiB < cap $CAP + reserve ${RESERVE_GIB} GiB; not starting" >&2
  exit 75
fi
exec systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 -- "$@"
