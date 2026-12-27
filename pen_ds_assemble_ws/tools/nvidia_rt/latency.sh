#!/bin/bash
# Real-time latency without ("idle") and with GPU work ("gpu"): ./latency.sh idle|gpu [SECONDS]   Robots off for "gpu".
# Twice: at priority 90 (Franka's loop) and 49 (below everything of the robots; compare it with idle, no limit there)
cd "$(dirname "$(readlink -f "$0")")" || exit 1
W=$(readlink -f ../..); S=${2:-60}; B=$W/third_party/nvidia_rt; LOG=$B/latency.txt; mkdir -p "$B"
PY=${NVRT_PYTHON:-$W/third_party/curobo_env/bin/python}
[ "${1:-}" = idle ] || [ "${1:-}" = gpu ] || { sed -n 2,3p latency.sh; exit 2; }
gcc -O2 -Wall -o "$B/rtlat" rtlat.c -lpthread || exit 2
T=$(mktemp -d); G=
trap 'touch "$T/on.stop"; [ -z "$G" ] || wait $G; rm -rf "$T"' EXIT
if [ "$1" = gpu ]; then
    ./nvrt.sh robots_off || exit 2
    [ "$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader)" = Enabled ] || { echo "driver not loaded, or no persistence mode"; exit 2; }
    "$PY" -s gpu_load.py "$T/on" & G=$!
    for _ in $(seq 120); do [ -e "$T/on" ] && break; kill -0 $G 2>/dev/null || break; sleep 1; done
    [ -e "$T/on" ] || { echo "the GPU load did not start: no result"; kill $G 2>/dev/null; exit 2; }
fi
"$B/rtlat" "$S" 90 > "$T/a"; r=$?; "$B/rtlat" "$S" 49 > "$T/b"; q=$?
ok="$1"
if [ -n "$G" ]; then
    kill -0 $G 2>/dev/null || ok="gpu LOAD DIED, NOT VALID"
    touch "$T/on.stop"; wait $G || ok="gpu LOAD FAILED, NOT VALID"; G=
    ./nvrt.sh status || ok="gpu KERNEL PROBLEMS, NOT VALID"
fi
{ echo "== $(date '+%F %T') $(uname -r) $ok"; cat "$T/a"; echo " (for comparison only)"; sed 's/^PASS\|^FAIL/    /' "$T/b"; } | tee -a "$LOG"
[ "$ok" = "$1" ] && [ $r -eq 0 ] && [ $q -le 1 ]
