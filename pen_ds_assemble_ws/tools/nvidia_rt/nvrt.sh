#!/bin/bash
# NVIDIA compute driver (CUDA only) for the running real-time kernel. Not supported by NVIDIA.
#   ./nvrt.sh build      compile the modules (no root), into third_party/nvidia_rt/<kernel>
#   ./nvrt.sh check      is everything ready to load? changes nothing (no root)
#   sudo ./nvrt.sh load  load them until the next reboot. Robots off! Nothing is installed, the screen keeps its driver
#   ./nvrt.sh status     kernel problems since then? (no root) After the first cuRobo runs, before the robots
#   sudo ./nvrt.sh unload  Robots off! A reboot does the same and is safer
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
K=$(uname -r)
OUT=$(readlink -f ../..)/third_party/nvidia_rt/$K
LIB=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.[0-9]*.* 2>/dev/null | head -1); LIB=${LIB##*libcuda.so.}
die() { echo "STOP: $*" >&2; exit 1; }

build() {
    [ "$EUID" -ne 0 ] || die "build without sudo"
    local src=/usr/src/nvidia-$LIB tmp
    [ -d "$src" ] || die "no driver source $src (package nvidia-kernel-source-*-open)"
    [ -d "/lib/modules/$K/build" ] || die "no headers for $K"
    tmp=$(mktemp -d) && cp -r "$src" "$tmp/src" || die "copy failed"
    if ! IGNORE_PREEMPT_RT_PRESENCE=1 nice -n 19 make -C "$tmp/src" -j6 KERNEL_UNAME="$K" IGNORE_CC_MISMATCH=1 modules > "$tmp/log" 2>&1; then
        tail -20 "$tmp/log"; die "build failed, log: $tmp/log"
    fi
    mkdir -p "$OUT" && cp "$tmp/src/nvidia.ko" "$tmp/src/nvidia-uvm.ko" "$OUT/" || die "copy failed"
    rm -rf "$tmp"; echo "built $LIB for $K in $OUT"
}

robots_off() {
    local p
    # the program itself, or what python, ros2, a shell ... was told to run; not folder names given to an editor
    p=$(ps -eo pid=,args= | awk '
        BEGIN { R = "ros2_control_node|franka_control|franka_gripper_node|pick_assemble|pen_pick|move_group|servo_node" }
        { n = $2; sub(/.*\//, "", n); hit = n ~ R
          if ($3 != "-c" && n ~ /^(python[0-9.]*|ros2|bash|sh|sudo|nice|taskset|chrt|timeout|nohup|setsid|env|stdbuf|gdb|xterm)$/)
              for (i = 3; i <= NF; i++) { w = $i; sub(/.*\//, "", w); if (w ~ R) hit = 1 }
          if (hit && n !~ /^awk$/) print }')
    [ -z "$p" ] || { echo "$p" | cut -c1-120; die "robot programs are running: a crash of the PC would leave the arms without control"; }
}

check() {
    local m v
    [ "$(cat /sys/kernel/realtime 2>/dev/null)" = 1 ] || die "not a real-time kernel: the normal kernel has its own driver"
    [ -n "$LIB" ] || die "libcuda not found"
    for m in nvidia nvidia-uvm; do
        [ -f "$OUT/$m.ko" ] || die "$m.ko missing: run ./nvrt.sh build"
        v=$(modinfo -F version "$OUT/$m.ko"); [ "$v" = "$LIB" ] || die "$m.ko is $v, the libraries are $LIB: build again"
        case "$(modinfo -F vermagic "$OUT/$m.ko")" in "$K "*) ;; *) die "$m.ko is for another kernel: build again" ;; esac
    done
    [ -f "/lib/firmware/nvidia/$LIB/gsp_tu10x.bin" ] || die "GPU firmware $LIB missing"
    lsmod | grep -qE '^(nvidia|nouveau)' && die "a GPU driver is already loaded (sudo ./nvrt.sh unload)"
    robots_off
    echo "ready: $LIB for $K"
}

BAD='BUG|scheduling while atomic|sleeping function|WARNING: CPU|Xid|self-detected stall|detected stalls|general protection|Call Trace|\[#[0-9]+\]|nobody cared|blocked for more than|LOCKUP|lockup|RT throttling|Oops|Unknown symbol|RmInitAdapter failed|fallen off the bus|NVRM:.*([Ee]rror|ERROR|[Ff]ail(ed|ure|ing)?)'

status() {      # kernel messages since the last load; fails when one looks bad
    local log
    log=$(journalctl -k -b -o cat --no-pager 2>/dev/null | tac | sed '/^nvrt-load-/q' | tac)
    [ -n "$log" ] || die "the kernel log cannot be read by this user"
    # 2026-12-28, new PC: there the system loads its own driver, so there is no mark: check everything since the start
    case "$log" in nvrt-load-*) ;; *)
        lsmod | grep -q '^nvidia ' || die "no GPU driver is loaded"
        echo "driver loaded by the system: checking the kernel log since the PC was started" ;; esac
    if grep -E "$BAD" <<< "$log"; then die "kernel problems above: do not start the robots, reboot"; fi
    echo "no kernel problems since the driver was loaded"
}

try() {         # a command that may hang inside the kernel, where no signal ends it
    local p k
    "$@" & p=$!
    for k in $(seq 60); do kill -0 $p 2>/dev/null || { wait $p; return; }; sleep 1; done
    dmesg | tail -20
    die "the driver hangs ($*): do not start the robots, reboot"
}

load() {
    [ "$EUID" -eq 0 ] || die "needs sudo"
    check
    local d t R=/run/udev/rules.d
    # NVIDIA's udev rules would make gdm open a login screen over the running session. Switched off until the next reboot.
    { mkdir -p $R && echo "# off: nvrt.sh" > $R/71-nvidia.rules && udevadm control --reload; } || die "udev rules not changed"
    echo "nvrt-load-$(date +%s)" > /dev/kmsg || die "cannot mark the kernel log"
    sync
    for d in $(modinfo -F depends "$OUT/nvidia.ko" | tr , ' '); do modprobe "$d" || die "cannot load $d"; done
    insmod "$OUT/nvidia.ko" NVreg_DynamicPowerManagement=0 || { dmesg | tail -20; die "nvidia.ko refused"; }
    insmod "$OUT/nvidia-uvm.ko" || { dmesg | tail -20; rmmod nvidia; die "nvidia-uvm.ko refused"; }
    try /usr/sbin/ub-device-create
    try nvidia-smi -pm 1 || die "persistence mode not set: every start of cuRobo would start the GPU anew. Reboot"
    try nvidia-smi || { dmesg | tail -20; die "the GPU does not answer: reboot"; }
    # its interrupt threads get 50 like the robots' network card and HEAL's loop: put them below
    for t in $(ps -eLo tid=,comm= | awk '$2 ~ /^irq\/.*nvid/ {print $1}'); do chrt -f -p 40 "$t" || die "priority of an interrupt thread not changed"; done
    ps -eLo tid,rtprio,psr,comm | grep -E 'irq/.*nvid' || echo "note: no NVIDIA interrupt thread found"
    sleep 3
    status || exit 1
    echo "loaded until the next reboot. Next: ./latency.sh gpu"
}

unload() {
    [ "$EUID" -eq 0 ] || die "needs sudo"
    robots_off
    systemctl stop nvidia-persistenced 2>/dev/null
    if lsmod | grep -q '^nvidia_uvm'; then rmmod nvidia-uvm || die "still in use (stop the cuRobo server), or reboot"; fi
    if lsmod | grep -q '^nvidia '; then try nvidia-smi -pm 0; rmmod nvidia || die "still in use, or reboot"; fi
    echo unloaded
}

case "${1:-}" in build|check|load|unload|status|robots_off) "$1" ;; *) sed -n 2,8p nvrt.sh ;; esac
