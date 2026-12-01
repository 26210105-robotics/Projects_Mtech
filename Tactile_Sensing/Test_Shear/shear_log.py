#!/usr/bin/env python3
"""
shear_logger.py  -  tactile + F/T logger for the shear calibration (runs on the LAPTOP)
======================================================================================
Works on its own: the Franka PC does NOT need to be connected to the laptop.
Start this first, run the Franka press/shear script, stop this when done.

  1. CHECK   The F/T driver is launched and continuous output switched ON,
             the ESP32 is opened, and live readings + a checklist are shown.
             Nothing is written yet.
  2. RECORD  ENTER starts writing to the CSV. The F/T (and tactile) zero is
             taken at that moment, so start with the arm in FREE AIR.
  3. PAUSE   p or SPACE stops writing. Sensors keep being read and shown.
     PLAY    p or SPACE again re-checks both sensors (reopens the ESP32 port /
             relaunches the F/T driver if they dropped out) and then continues
             in the SAME CSV with the segment number + 1.
  4. STOP    q (twice) or Ctrl+C: CSV saved, F/T continuous output OFF, driver
             stopped (if this script started it), summary printed.

Keys:  ENTER start | p / SPACE pause-play | m marker | z zero | q stop

Files (in ./shear_logs, created when recording starts):
  shear_<date>_<time>.csv          one row per tactile sample (~1 kHz) with the
                                   latest F/T reading next to it
  shear_<date>_<time>_events.csv   start, pause/resume, zero, markers, presses,
                                   sensor dropouts and recoveries

Live ROS 2 topics (rqt_plot / PlotJuggler / ros2 topic echo), on this laptop:
  /tactile/mlx1, /tactile/mlx2   geometry_msgs/Vector3Stamped   raw counts
  /tactile/futek                 std_msgs/Float32               N
  /RFT_FORCE1_net                geometry_msgs/WrenchStamped    F/T minus zero
  /shear_logger/status           std_msgs/String (JSON)         state, rows, rates

Every time (from any folder - the files are written in the current folder):
    pkill -INT -f rft_sensor_serial; sleep 2       # stop any old F/T driver
    source /opt/ros/humble/setup.bash
    python3 shear_log.py

Ports: ESP32_PORT and FT_PORT below are the fixed /dev/serial/by-id names of the
two USB adapters, so the /dev/ttyUSB numbers (which change with plug-in order)
do not matter. The RFT driver is set to /dev/ttyUSB0 in its params.yaml; when
that is not the F/T, the driver is started on FT_PORT instead, with a copy of
params.yaml (rft_params_used.yaml) - the driver's own files are not changed.
The RFT workspace (FT_WS) is sourced by the script itself.

Make the terminal at least 80 x 24.
"""

import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

try:
    import termios
    import tty
except ImportError:
    termios = tty = None

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is missing:  pip install pyserial")

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Vector3Stamped, WrenchStamped
    from std_msgs.msg import Float32, String
    from std_srvs.srv import SetBool
except ImportError as e:
    sys.exit(f"ROS 2 not found ({e}). Source it first:\n"
             "  source /opt/ros/humble/setup.bash\n"
             "  source ./install/setup.bash")


# ============================================================
# SETTINGS
# ============================================================

# USB adapters by their fixed names (ls -l /dev/serial/by-id/)
ESP32_PORT = ("/dev/serial/by-id/"
              "usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0")  # --port
FT_PORT = "/dev/serial/by-id/usb-FTDI_FT230X_Basic_UART_DO01QQ52-if00-port0"         # --ft-port

ESP32_BAUD = 460800
INVALID = -9999                  # ESP32 marker for a failed MLX read

FT_TOPIC = "/RFT_FORCE1"
FT_SERVICE = "/Ft_continuous"
FT_WS = "~/Documents/Mtech/ME_698/Pramath/FT_sensor_Testing"   # RFT driver workspace (--ft-ws)
FT_LAUNCH_CMD = ["ros2", "launch", "rft_sensor_serial", "rft_sensor_launch.py"]
FT_PARAMS = "install/rft_sensor_serial/share/rft_sensor_serial/config/params.yaml"  # in FT_WS
FT_PARAMS_USED = "rft_params_used.yaml"   # copy with the right port (current folder)
FT_DRIVER_LOG = "rft_launch.log"
FT_WAIT_S = 30                   # s   wait for the driver's service

LOG_DIR = "shear_logs"

# live topics
TOPIC_MLX = ("/tactile/mlx1", "/tactile/mlx2")
TOPIC_FUTEK = "/tactile/futek"
TOPIC_FT_NET = "/RFT_FORCE1_net"
TOPIC_STATUS = "/shear_logger/status"
PUB_HZ = 200                     # tactile topic rate (--pub-hz; 0 = no topics)

# sensor checks
WINDOW_S = 1.0                   # rates, read errors and noise: last second
SHOW_AVG_S = 0.1                 # panel values are averaged over this
MIN_TAC_HZ = 100
MIN_FT_HZ = 100
MAX_ERR_FRAC = 0.05              # MLX counts as OK below 5 % failed reads
STALE_S = 0.5                    # sensor "not streaming" after this
DEAD_S = 1.0                     # ... and counted as a dropout after this
ESP32_REOPEN_S = 3.0             # reopen the ESP32 port after this long silent
FT_RETRY_S = 5.0                 # first F/T recovery retry interval (doubles)
RESUME_SETTLE_S = 0.5            # PLAY: both sensors must deliver fresh data
RESUME_FRESH_S = 0.2             #       (newer than this) at least this long after
RESUME_TIMEOUT_S = 15.0          # PLAY gives up (stays paused) after this
AUTOSTART_OK_S = 1.0             # --autostart: checks must pass this long

# zero + contact detection (from the F/T)
TARE_WINDOW_S = 0.5              # zero = average of the last 0.5 s
FT_SMOOTH_TAU_S = 0.05           # smoothing for contact detection only
CONTACT_ON_N = 1.0               # contact when smoothed |F net| > this (--contact-n)
CONTACT_OFF_FRAC = 0.5           # ... ends below this fraction of it
CONTACT_ON_HOLD_S = 0.05
CONTACT_OFF_HOLD_S = 0.3
LONG_CONTACT_S = 60.0            # warn: probably F/T drift, re-zero

# housekeeping
PANEL_PERIOD = 0.25
STATS_PERIOD = 0.1
FLUSH_PERIOD = 1.0
FSYNC_PERIOD = 10.0
STATUS_PERIOD = 0.5
PLAIN_STATUS_PERIOD = 2.0
DISK_PERIOD = 5.0
LOW_DISK_MB = 500
CONFIRM_S = 3.0                  # second key press needed within this

CSV_HEADER = [
    "t_unix", "t_s", "segment", "press_id", "marker",
    "x1", "y1", "z1", "x2", "y2", "z2", "futek_N",
    "ft_n", "fx", "fy", "fz", "tx", "ty", "tz", "ft_age_ms",
    "fx_net", "fy_net", "fz_net", "tx_net", "ty_net", "tz_net",
]


class SetupError(Exception):
    """Startup problem with a clear message (no traceback needed)."""


# ============================================================
# SMALL HELPERS
# ============================================================

def parse_line(raw):
    """b'x1,y1,z1,x2,y2,z2,force' -> ([6 ints], float), or None if not a data line."""
    try:
        parts = raw.decode("ascii").strip().split(",")
        if len(parts) != 7:
            return None
        return [int(p) for p in parts[:6]], float(parts[6])
    except (UnicodeDecodeError, ValueError):
        return None


def mean(values):
    return sum(values) / len(values)


def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def hms(seconds):
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def num(value, width, decimals, sign=False):
    if value is None:
        return "-".rjust(width)
    return format(value, ("+" if sign else "") + f"{width}.{decimals}f")


class Style:
    """ANSI colours, switched off when the output is not a terminal."""

    def __init__(self, on):
        self.on = on

    def __call__(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.on else text


GREEN, RED, YELLOW, BOLD, DIM = "32", "31", "33", "1", "2"
ESC_SEQ = re.compile(r"\x1b(\[[0-9;?]*[ -/]*[@-~]|O.|.)")
SGR = re.compile(r"\x1b\[[0-9;]*m")


def clip(text, width):
    """Cut a line to `width` visible characters (colour codes do not count)."""
    out, n, i = [], 0, 0
    while i < len(text):
        m = SGR.match(text, i)
        if m:
            out.append(m.group())
            i = m.end()
            continue
        if n >= width:
            out.append("\033[0m")
            break
        out.append(text[i])
        n += 1
        i += 1
    return "".join(out)


# ============================================================
# EVENT LOG (panel + *_events.csv)
# ============================================================

class EventLog:

    def __init__(self, echo):
        self.lock = threading.Lock()
        self.echo = echo                       # print events (no live panel)
        self.recent = collections.deque(maxlen=40)
        self.path = None
        self._f = None
        self._w = None
        self._t0 = None

    def open(self, path, t0_mono):
        with self.lock:
            self._f = open(path, "w", newline="")
            self._w = csv.writer(self._f)
            self._w.writerow(["t_unix", "t_s", "event", "detail"])
            self._t0 = t0_mono
            self.path = path

    def add(self, event, detail=""):
        t_unix, t_mono = time.time(), time.monotonic()
        text = f"{datetime.now():%H:%M:%S}  {event}" + (f"  {detail}" if detail else "")
        with self.lock:
            self.recent.append(text)
            if self._w is not None:
                self._w.writerow([f"{t_unix:.6f}", f"{t_mono - self._t0:.6f}", event, detail])
                self._f.flush()
        if self.echo:
            print(text, flush=True)

    def lines(self, n):
        with self.lock:
            return list(self.recent)[-n:] if n > 0 else []

    def close(self):
        with self.lock:
            if self._f is not None:
                self._f.close()
            self._f = self._w = None


# ============================================================
# SHARED STATE (ESP32 thread, F/T callback, UI thread)
# ============================================================

class Shared:

    def __init__(self, contact_on):

        self.lock = threading.Lock()

        self.state = "CHECK"                  # CHECK, REC, PAUSED, RESUMING, STOPPED
        self.segment = 0
        self.t_rec0 = None
        self.rows = 0
        self.marker = ""                      # goes on the next written row

        # tactile
        self.tac_hist = collections.deque(maxlen=4000)   # (t, vals6, futek, ok1, ok2)
        self.tac_t = None
        self.tac_n = 0
        self.bad_lines = 0
        self.rec_bad_lines = 0
        self.rec_mlx_err = [0, 0]
        self.tare_tac = None                  # ([6 values], futek)

        # F/T
        self.ft = None
        self.ft_t = None
        self.ft_n = 0
        self.ft_hist = collections.deque(maxlen=1000)    # (t, vals6)
        self.ema = None
        self.ema_t = None
        self.resid_hist = collections.deque(maxlen=400)  # (t, raw - smoothed) Fx Fy Fz
        self.tare_ft = None

        # contact / presses
        self.contact_on = contact_on
        self.contact_off = contact_on * CONTACT_OFF_FRAC
        self.contact_mag = 0.0
        self.press = None
        self.press_count = 0
        self.presses = []
        self.above_since = None
        self.below_since = None

    # ---------- F/T (ROS callback) ----------
    def on_ft(self, vals):
        """Returns (net or None, [events])."""

        now = time.monotonic()
        with self.lock:
            self.ft, self.ft_t = vals, now
            self.ft_n += 1
            self.ft_hist.append((now, vals))

            if self.ema is None:
                self.ema = list(vals)
            else:
                a = 1.0 - math.exp(-max(now - self.ema_t, 0.0) / FT_SMOOTH_TAU_S)
                self.ema = [e + a * (v - e) for e, v in zip(self.ema, vals)]
            self.ema_t = now
            self.resid_hist.append((now, vals[0] - self.ema[0], vals[1] - self.ema[1],
                                    vals[2] - self.ema[2]))

            if self.tare_ft is None:
                return None, []

            net = [v - z for v, z in zip(vals, self.tare_ft)]
            smooth = [e - z for e, z in zip(self.ema[:3], self.tare_ft[:3])]
            return net, self._contact(now, smooth)

    def _contact(self, now, sm):

        mag = math.sqrt(sm[0] ** 2 + sm[1] ** 2 + sm[2] ** 2)
        fxy = math.hypot(sm[0], sm[1])
        self.contact_mag = mag
        p = self.press

        if p is None:
            if mag <= self.contact_on:
                self.above_since = None
                return []
            if self.above_since is None:
                self.above_since = now
            if now - self.above_since < CONTACT_ON_HOLD_S:
                return []
            self.press_count += 1
            self.press = {"id": self.press_count, "t0": self.above_since,
                          "peak_f": mag, "peak_fz": abs(sm[2]), "peak_fxy": fxy,
                          "recorded": self.state == "REC", "long": False}
            self.below_since = None
            return [("contact_start", f"press {self.press_count}")]

        p["peak_f"] = max(p["peak_f"], mag)
        p["peak_fz"] = max(p["peak_fz"], abs(sm[2]))
        p["peak_fxy"] = max(p["peak_fxy"], fxy)

        if mag < self.contact_off:
            if self.below_since is None:
                self.below_since = now
            if now - self.below_since >= CONTACT_OFF_HOLD_S:
                return [self._end_press(self.below_since)]
            return []

        self.below_since = None
        if not p["long"] and now - p["t0"] > LONG_CONTACT_S:
            p["long"] = True
            return [("long_contact", f"press {p['id']} in contact for {LONG_CONTACT_S:.0f} s - "
                                     "if the arm is in free air the F/T has drifted: press z")]
        return []

    def _end_press(self, t_end, note=""):

        p = self.press
        p["dur"] = max(0.0, t_end - p["t0"])
        p["note"] = note
        self.presses.append(p)
        self.press = None
        self.above_since = self.below_since = None
        extra = "" if p["recorded"] else "  (not recording)"
        if note:
            extra += f"  ({note})"
        return ("contact_end",
                f"press {p['id']}: {p['dur']:.2f} s, peak |F| {p['peak_f']:.2f} N, "
                f"|Fz| {p['peak_fz']:.2f} N, |Fxy| {p['peak_fxy']:.2f} N{extra}")

    # ---------- tactile (ESP32 thread) -> CSV row or None ----------
    def on_tactile(self, vals, futek, t_unix, t_mono):

        ok1 = INVALID not in vals[:3]
        ok2 = INVALID not in vals[3:]

        with self.lock:

            self.tac_n += 1
            self.tac_t = t_mono
            self.tac_hist.append((t_mono, vals, futek, ok1, ok2))

            if self.state != "REC":
                return None

            self.rec_mlx_err[0] += not ok1
            self.rec_mlx_err[1] += not ok2
            self.rows += 1

            row = [f"{t_unix:.6f}", f"{t_mono - self.t_rec0:.6f}", self.segment,
                   self.press["id"] if self.press else 0, self.marker,
                   *vals, f"{futek:.3f}"]
            self.marker = ""

            if self.ft is None:
                return row + [""] * 14

            # an old F/T value is left empty (the F/T stopped) - not repeated
            age = max(0.0, t_mono - self.ft_t)
            fresh = age <= STALE_S
            row += [self.ft_n, *((f"{v:.4f}" for v in self.ft) if fresh else [""] * 6),
                    f"{age * 1000.0:.1f}"]

            if fresh and self.tare_ft is not None:
                row += [f"{v - z:.4f}" for v, z in zip(self.ft, self.tare_ft)]
            else:
                row += [""] * 6

            return row

    def bad_line(self):
        with self.lock:
            self.bad_lines += 1
            if self.state == "REC":
                self.rec_bad_lines += 1

    # ---------- zero ----------
    def tare(self, now, use_ft):
        """Zero on the last TARE_WINDOW_S. Returns (ft_zero, tac_zero, [events]);
        a part that had too little data is None (and keeps its old zero)."""

        with self.lock:

            ft = [v for t, v in self.ft_hist if now - t <= TARE_WINDOW_S]
            tac = [(v, f) for t, v, f, ok1, ok2 in self.tac_hist
                   if now - t <= TARE_WINDOW_S and ok1 and ok2]

            ft_zero = tac_zero = None
            events = []

            if use_ft and len(ft) >= 10:
                ft_zero = [mean([s[k] for s in ft]) for k in range(6)]
                self.tare_ft = ft_zero
                if self.press is not None:
                    events.append(self._end_press(now, "ended by zero"))
                self.above_since = self.below_since = None

            if len(tac) >= 10:
                tac_zero = ([mean([s[0][k] for s in tac]) for k in range(6)],
                            mean([s[1] for s in tac]))
                self.tare_tac = tac_zero

            return ft_zero, tac_zero, events

    # ---------- state ----------
    def in_contact(self):
        with self.lock:
            return self.press is not None

    def set_state(self, state):
        with self.lock:
            self.state = state

    def start_recording(self, now):
        with self.lock:
            self.t_rec0 = now
            self.segment = 1
            self.rows = 0
            self.marker = "START"
            self.rec_bad_lines = 0
            self.rec_mlx_err = [0, 0]
            self.presses = []
            if self.press is not None:          # already in contact: that is press 1
                self.press["id"] = 1
                self.press["recorded"] = True
                self.press_count = 1
            else:
                self.press_count = 0
            self.state = "REC"

    def resume(self):
        with self.lock:
            self.segment += 1
            self.state = "REC"
            return self.segment

    def add_marker(self, label):
        with self.lock:
            self.marker = f"{self.marker};{label}" if self.marker else label


# ============================================================
# CSV WRITER
# ============================================================

class Recorder:

    def __init__(self):
        self.lock = threading.Lock()
        self.path = None
        self._f = None
        self._w = None

    def open(self, path):
        with self.lock:
            self._f = open(path, "w", newline="")
            self._w = csv.writer(self._f)
            self._w.writerow(CSV_HEADER)
            self.path = path

    def write(self, row):
        with self.lock:
            if self._w is not None:
                self._w.writerow(row)

    def flush(self, fsync=False):
        with self.lock:
            if self._f is not None:
                self._f.flush()
                if fsync:
                    os.fsync(self._f.fileno())

    def size_mb(self):
        try:
            return os.path.getsize(self.path) / 1e6 if self.path else 0.0
        except OSError:
            return 0.0

    def close(self):
        with self.lock:
            if self._f is not None:
                self._f.flush()
                os.fsync(self._f.fileno())
                self._f.close()
            self._f = self._w = None


# ============================================================
# ROS 2 NODE: F/T subscriber, service client, live topics
# ============================================================

class LoggerNode(Node):

    def __init__(self, shared, events, use_ft, pub_hz):

        super().__init__("shear_logger")
        self.shared = shared
        self.events = events
        self.cli = None
        self.pub_period = (1.0 / pub_hz) if pub_hz > 0 else None
        self._last_tac_pub = 0.0
        self.p_net = None

        if use_ft:
            self.create_subscription(WrenchStamped, FT_TOPIC, self._ft_cb, qos_profile_sensor_data)
            self.cli = self.create_client(SetBool, FT_SERVICE)

        if self.pub_period:
            self.p_mlx = [self.create_publisher(Vector3Stamped, t, 10) for t in TOPIC_MLX]
            self.p_futek = self.create_publisher(Float32, TOPIC_FUTEK, 10)
            self.p_status = self.create_publisher(String, TOPIC_STATUS, 10)
            if use_ft:
                self.p_net = self.create_publisher(WrenchStamped, TOPIC_FT_NET, 10)

    def _ft_cb(self, msg):

        f = msg.wrench.force
        t = msg.wrench.torque
        net, evs = self.shared.on_ft((f.x, f.y, f.z, t.x, t.y, t.z))
        for e in evs:
            self.events.add(*e)

        if net is not None and self.p_net is not None:
            m = WrenchStamped()
            m.header.stamp = msg.header.stamp
            m.header.frame_id = msg.header.frame_id
            m.wrench.force.x, m.wrench.force.y, m.wrench.force.z = (float(v) for v in net[:3])
            m.wrench.torque.x, m.wrench.torque.y, m.wrench.torque.z = (float(v) for v in net[3:])
            self.p_net.publish(m)

    def publish_tactile(self, vals, futek, ok1, ok2, t_mono):

        if self.pub_period is None or t_mono - self._last_tac_pub < self.pub_period:
            return
        self._last_tac_pub = t_mono

        stamp = self.get_clock().now().to_msg()
        for k, ok in enumerate((ok1, ok2)):
            if not ok:
                continue
            m = Vector3Stamped()
            m.header.stamp = stamp
            m.header.frame_id = f"mlx{k + 1}"
            m.vector.x, m.vector.y, m.vector.z = (float(v) for v in vals[3 * k:3 * k + 3])
            self.p_mlx[k].publish(m)

        m = Float32()
        m.data = float(futek)
        self.p_futek.publish(m)

    def publish_status(self, status):
        if self.pub_period:
            m = String()
            m.data = json.dumps(status)
            self.p_status.publish(m)


# ============================================================
# F/T DRIVER
# ============================================================

def set_continuous(node, on, timeout=10.0):

    if not node.cli.wait_for_service(timeout_sec=2.0):
        return False, f"{FT_SERVICE} not available"

    req = SetBool.Request()
    req.data = bool(on)
    future = node.cli.call_async(req)

    t_end = time.monotonic() + timeout
    while not future.done():
        if time.monotonic() > t_end:
            return False, "no response"
        time.sleep(0.01)

    res = future.result()
    if res is None:
        return False, "no response"
    return bool(res.success), res.message


class FTDriver:
    """The rft_sensor_serial launch, in its own process group, so Ctrl+C here
    does not kill it before continuous output has been switched off."""

    def __init__(self, ws, ft_port):
        self.proc = None
        self.log_path = os.path.abspath(FT_DRIVER_LOG)
        self._log = None
        self.closing = False
        root = os.path.expanduser(ws)
        self.setup = os.path.join(root, "install", "setup.bash")
        self.params = os.path.join(root, FT_PARAMS)
        self.ft_port = ft_port
        self.note = ""

    def configured_port(self):
        """The serial device written in the driver's params.yaml (if exactly one)."""
        try:
            with open(self.params) as f:
                text = f.read()
        except OSError:
            return None, None
        devs = sorted(set(re.findall(r"/dev/[A-Za-z0-9_./:-]+", text)))
        return (devs[0] if len(devs) == 1 else None), text

    def command(self):
        """Source the RFT workspace inside the launch, so this script works from
        any folder with only /opt/ros/humble sourced. If params.yaml names a
        port that is not the F/T sensor, run the driver node on FT_PORT with a
        copy of params.yaml (the same node and parameters the launch file uses)."""

        self.note = ""
        if not os.path.isfile(self.setup):
            return FT_LAUNCH_CMD
        source = f'source "{self.setup}" && '

        dev, text = self.configured_port()
        if (self.ft_port and os.path.exists(self.ft_port) and dev
                and os.path.realpath(dev) != os.path.realpath(self.ft_port)):
            # the driver cannot open the long /dev/serial/by-id/... name, so give
            # it the short /dev/ttyUSBn that the name points to right now
            real = os.path.realpath(self.ft_port)
            used = os.path.abspath(FT_PARAMS_USED)
            with open(used, "w") as f:
                f.write(text.replace(dev, real))
            self.note = (f"driver is set to {dev}, but the F/T sensor is {real} - "
                         f"starting it there (parameters: {FT_PARAMS_USED})")
            return ["bash", "-c", source
                    + f'(setserial "{real}" low_latency || true) && exec ros2 run '
                    f'rft_sensor_serial rft_sensor_serial --ros-args -r __node:=rft_sensor_serial '
                    f'--params-file "{used}"']

        return ["bash", "-c", source + "exec " + " ".join(FT_LAUNCH_CMD)]

    def start(self, append=False):
        if self.closing:
            return
        if self._log is not None:
            self._log.close()
        self._log = open(self.log_path, "a" if append else "w")
        self.proc = subprocess.Popen(self.command(), stdout=self._log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def tail(self, n=15):
        try:
            with open(self.log_path) as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""

    def stop(self):
        if self.proc is None:
            return
        for sig, wait in ((signal.SIGINT, 10.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            if self.proc.poll() is not None:
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
        if self._log is not None:
            self._log.close()
            self._log = None


def find_procs(word):
    """[(pid, command line)] of other processes whose command line contains `word`."""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="ignore").strip()
        except OSError:
            continue
        if word in cmd:
            out.append((int(pid), cmd))
    return out


def driver_hint(log):
    """Plain-language fix for the usual reasons the RFT driver dies at start."""

    if "not found" in log and "Package 'rft_sensor_serial'" in log:
        return ("\n\nThe RFT driver package is not visible. Point --ft-ws at the folder that "
                "contains its install/ folder, e.g.\n"
                "    --ft-ws ~/Documents/Mtech/ME_698/Pramath/FT_sensor_Testing")

    m = (re.search(r"Failed to open interface: (\S+)", log)
         or re.search(r"(/dev/\S+): No such file or directory", log))
    if not m:
        return ""
    dev = m.group(1)

    if "Permission denied" in log:
        return (f"\n\nNo permission to open {dev}. Run once:\n"
                "    sudo usermod -aG dialout $USER\nthen log out and back in.")

    ports = ports_text()
    if not os.path.exists(dev):
        return (f"\n\nThe F/T driver is set to {dev}, which does not exist right now.\n"
                f"USB serial ports now:\n{ports}\n"
                "Linux numbers USB serial ports in plug-in order, and a port that was still open "
                "when its cable came out\nkeeps its number blocked. Fix: unplug the F/T sensor's "
                f"USB, wait 2 s, plug it back in (it comes back as {dev}),\ncheck with "
                "'ls -l /dev/serial/by-id/', then run this script again.")
    return (f"\n\n{dev} exists but the F/T driver could not open it - another program may be "
            f"using it, or it is the ESP32.\nUSB serial ports now:\n{ports}")


def ft_arrives(shared, seconds):
    """True if new F/T messages arrive within `seconds`."""
    n0 = shared.ft_n
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        if shared.ft_n > n0:
            return True
        time.sleep(0.05)
    return False


def start_ft(node, driver, shared):

    print("[FT] Looking for the RFT driver ...")

    external = node.cli.wait_for_service(timeout_sec=2.0)

    if external:
        procs = find_procs("rft_sensor")
        where = ", ".join(f"pid {p}" for p, _ in procs) or "no driver process found"
        print(f"[FT] A driver is already running ({where}) - using it; it is left running at exit.")
        if ft_arrives(shared, 1.5):
            print(f"[FT] {FT_TOPIC} is already streaming.")
            return
    else:
        if driver.ft_port and not os.path.exists(driver.ft_port):
            raise SetupError(f"F/T sensor not found: {driver.ft_port}\nUSB serial ports now:\n"
                             f"{ports_text()}\nPlug in the F/T sensor's USB (or set its port with "
                             "--ft-port; --ft-port '' uses the driver's own setting).")
        if os.path.isfile(driver.setup):
            print(f"[FT] RFT workspace: {driver.setup}")
        elif shutil.which("ros2") is None:
            raise SetupError("'ros2' not found - run: source /opt/ros/humble/setup.bash")
        else:
            print(f"[FT] WARNING: {driver.setup} not found - using whatever is sourced "
                  "(set the RFT workspace folder with --ft-ws)")
        print(f"[FT] Launching rft_sensor_serial (driver log: {driver.log_path}) ...")
        driver.start()
        if driver.note:
            print(f"[FT] Note: {driver.note}")

        t_end = time.monotonic() + FT_WAIT_S
        while not node.cli.wait_for_service(timeout_sec=1.0):
            if not driver.alive():
                raise SetupError("F/T driver stopped. Last lines of its log:\n" + driver.tail()
                                 + driver_hint(driver.tail(60)))
            if time.monotonic() > t_end:
                raise SetupError(f"{FT_SERVICE} did not appear within {FT_WAIT_S} s. "
                                 "Last lines of the driver log:\n" + driver.tail())
        time.sleep(2.0)                     # let the sensor finish initialising

    ok, msg = set_continuous(node, True)
    if ft_arrives(shared, 3.0):
        print("[FT] Continuous output ON." if ok else
              f"[FT] Continuous-ON request: {msg} - but data is arriving, continuing.")
        print(f"[FT] Receiving {FT_TOPIC}.")
        return

    if external and find_procs("rft_sensor"):
        raise SetupError(
            f"an RFT driver is already running but does not answer ({msg}) and sends no data.\n"
            "It is left over from an earlier run or open in another terminal. Stop it with\n"
            "    pkill -INT -f rft_sensor_serial\n"
            "wait 2 s, and start this script again (it then launches its own driver).")
    if external:
        raise SetupError(
            f"{FT_SERVICE} is listed but no driver process is running - an old entry from a "
            "driver that was killed.\nWait 30 s and start this script again.")
    raise SetupError(f"switching continuous output ON failed ({msg}) and no data on {FT_TOPIC}.\n"
                     f"Driver log: {driver.log_path}")


def recover_ft(node, driver, events, busy):
    """Background: bring the F/T back (relaunch driver if needed, continuous ON)."""

    try:
        if not node.cli.wait_for_service(timeout_sec=1.0):
            if driver.alive():
                events.add("ft_restart", "driver running but its service is gone - restarting it")
                driver.stop()
            else:
                events.add("ft_relaunch", "F/T driver not running - launching it again")
            driver.start(append=True)

            t_end = time.monotonic() + FT_WAIT_S
            while not node.cli.wait_for_service(timeout_sec=1.0):
                if not driver.alive() or time.monotonic() > t_end:
                    last = driver.tail(1).strip()[-100:]
                    events.add("ft_relaunch_failed", last or "service did not appear")
                    return
            time.sleep(2.0)

        ok, msg = set_continuous(node, True)
        events.add("ft_continuous_on" if ok else "ft_continuous_failed", str(msg))

    except Exception as e:                          # never kill the logger
        events.add("ft_recovery_error", repr(e)[:100])
    finally:
        busy.clear()


# ============================================================
# ESP32 (tactile sensor)
# ============================================================

def port_users(dev):
    """Other processes that have this serial device open, as [(pid, name)].
    (Linux /proc; finds the F/T driver, which runs as the same user.)"""

    try:
        real = os.path.realpath(dev)
        pids = [p for p in os.listdir("/proc") if p.isdigit() and int(p) != os.getpid()]
    except OSError:
        return []

    users = []
    for pid in pids:
        fd_dir = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(os.path.join(fd_dir, fd)) != real:
                    continue
                with open(f"/proc/{pid}/comm") as f:
                    users.append((int(pid), f.read().strip()))
                break
            except OSError:
                continue
    return users


def port_list():
    """[(device, description, /dev/serial/by-id path, users)] for every serial port."""
    by_id = {os.path.realpath(p): p for p in glob.glob("/dev/serial/by-id/*")}
    return [(p.device, p.description, by_id.get(os.path.realpath(p.device), ""),
             port_users(p.device))
            for p in sorted(list_ports.comports(), key=lambda p: p.device)
            if re.match(r"/dev/tty(USB|ACM)", p.device) or os.path.realpath(p.device) in by_id]


def ports_text(ports=None, numbered=False):
    ports = port_list() if ports is None else ports
    if not ports:
        return "  (no USB serial ports found - is the ESP32 plugged in?)"
    known = {}
    for path, what in ((FT_PORT, "F/T sensor"), (ESP32_PORT, "ESP32")):
        if path and os.path.exists(path):
            known[os.path.realpath(path)] = what
    lines = []
    for k, (dev, desc, byid, users) in enumerate(ports, 1):
        tag = f"{k}. " if numbered else "- "
        what = known.get(os.path.realpath(dev))
        use = f"   <- {what}" if what else ""
        if users:
            use += f"   (in use by '{users[0][1]}', pid {users[0][0]})"
        lines.append(f"  {tag}{dev:<14s} {desc}{use}")
        if byid:
            lines.append(f"       {byid}")
    return "\n".join(lines)


def choose_port(port):

    if port:
        return port

    ports = port_list()
    if not ports:
        raise SetupError("no USB serial ports found - is the ESP32 plugged in?")

    print("\nSerial ports on this laptop - pick the ESP32:")
    print(ports_text(ports, numbered=True))
    print("  Tip: unplug the ESP32 and run again - the port that disappears is the ESP32.")

    while True:
        try:
            answer = input("ESP32 port number: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SetupError("no port chosen")
        if not (answer.isdigit() and 1 <= int(answer) <= len(ports)):
            continue
        dev, _, byid, users = ports[int(answer) - 1]
        if users:
            print(f"  {dev} is in use by '{users[0][1]}' (the F/T sensor) - pick another one.")
            continue
        print(f"  Next time you can skip this question with:  --port {byid or dev}\n")
        return dev


def open_esp32(port, baud):

    print(f"[ESP32] Opening {port} @ {baud} ...")

    if not os.path.exists(port):
        raise SetupError(f"{port} does not exist. Serial ports on this laptop:\n{ports_text()}\n"
                         "Run again with --port <ESP32 port>, or without --port to pick from a list.")

    users = port_users(port)
    if users:
        raise SetupError(f"{port} is already open in '{users[0][1]}' (pid {users[0][0]}) - that is "
                         f"the F/T sensor's port, not the ESP32.\nSerial ports on this laptop:\n"
                         f"{ports_text()}")

    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except (serial.SerialException, OSError, ValueError) as e:
        raise SetupError(f"cannot open {port}: {e}")

    print("[ESP32] Waiting for tactile data (the board may reboot when the port opens) ...")

    buf = bytearray()
    t_end = time.monotonic() + 6.0
    try:
        while time.monotonic() < t_end:
            buf += ser.read(max(1, ser.in_waiting))
            *lines, rest = buf.split(b"\n")
            buf = bytearray(rest)
            if any(parse_line(ln) for ln in lines):
                print("[ESP32] Receiving tactile data.")
                return ser
    except (serial.SerialException, OSError) as e:
        ser.close()
        raise SetupError(f"lost {port} while reading ({e}).\nAnother program may be using it (the "
                         f"F/T driver?) or the cable came out. Serial ports:\n{ports_text()}")

    ser.close()
    raise SetupError(f"no 'x1,y1,z1,x2,y2,z2,force' lines on {port} - wrong port, baud rate or "
                     f"firmware? Serial ports:\n{ports_text()}")


class Esp32Reader(threading.Thread):
    """Reads the ESP32, writes CSV rows, publishes topics. Reopens the port by
    itself if it errors (cable bump / USB reset) or stays silent."""

    def __init__(self, ser, port, baud, shared, recorder, node, events, stop):
        super().__init__(daemon=True)
        self.ser = ser
        self.port = port
        self.baud = baud
        self.shared = shared
        self.recorder = recorder
        self.node = node
        self.events = events
        self.stop = stop
        self.connected = True
        self.reopens = 0

    def _close(self):
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.connected = False

    def run(self):

        buf = bytearray()
        last_data = time.monotonic()
        last_try = 0.0

        while not self.stop.is_set():

            if self.ser is None:
                now = time.monotonic()
                if now - last_try < 1.0:
                    time.sleep(0.05)
                    continue
                last_try = now
                try:
                    self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
                except (serial.SerialException, OSError, ValueError):
                    continue
                self.connected = True
                self.reopens += 1
                buf.clear()
                last_data = time.monotonic()
                self.events.add("esp32_port_open", f"{self.port} opened again (the board may "
                                "reboot; its Futek zero is retaken in the first ~1 s)")
                continue

            try:
                chunk = self.ser.read(max(1, self.ser.in_waiting))
            except (serial.SerialException, OSError, TypeError, AttributeError) as e:
                self.events.add("esp32_port_error", str(e)[:90])
                self._close()
                continue

            t_unix, t_mono = time.time(), time.monotonic()

            if chunk:
                buf += chunk
                while True:
                    i = buf.find(b"\n")
                    if i < 0:
                        break
                    line = bytes(buf[:i])
                    del buf[:i + 1]
                    parsed = parse_line(line)
                    if parsed is None:
                        if line.strip():
                            self.shared.bad_line()
                        continue
                    last_data = t_mono
                    vals, futek = parsed
                    row = self.shared.on_tactile(vals, futek, t_unix, t_mono)
                    if row is not None:
                        self.recorder.write(row)
                    self.node.publish_tactile(vals, futek, INVALID not in vals[:3],
                                              INVALID not in vals[3:], t_mono)
                if len(buf) > 1024:              # no newline in 1 kB: garbage
                    buf.clear()

            if t_mono - last_data > ESP32_REOPEN_S:
                self.events.add("esp32_reopen", f"no data for {ESP32_REOPEN_S:.0f} s - "
                                f"closing and reopening {self.port}")
                self._close()
                last_data = t_mono

        if self.ser is not None:
            self._close()


# ============================================================
# LIVE STATISTICS (for checks, panel, status topic)
# ============================================================

def compute_stats(sh, now, use_ft):

    with sh.lock:
        tac = list(sh.tac_hist)
        ft = list(sh.ft_hist)
        resid = list(sh.resid_hist)
        st = {
            "state": sh.state, "segment": sh.segment, "rows": sh.rows, "t_rec0": sh.t_rec0,
            "tac_t": sh.tac_t, "ft_t": sh.ft_t, "bad_lines": sh.bad_lines,
            "tare_ft": list(sh.tare_ft) if sh.tare_ft else None, "tare_tac": sh.tare_tac,
            "contact_mag": sh.contact_mag, "contact_on": sh.contact_on,
            "contact_off": sh.contact_off,
            "press": dict(sh.press) if sh.press else None, "press_count": sh.press_count,
            "last_press": dict(sh.presses[-1]) if sh.presses else None,
        }

    st["tac_age"] = now - st["tac_t"] if st["tac_t"] is not None else math.inf
    st["ft_age"] = now - st["ft_t"] if st["ft_t"] is not None else math.inf

    # ---------- tactile ----------
    tw = [s for s in tac if now - s[0] <= WINDOW_S]
    show = [s for s in tw if now - s[0] <= SHOW_AVG_S]
    st["tac_hz"] = len(tw) / WINDOW_S
    tare_tac = st["tare_tac"]

    st["mlx"] = []
    for k in (0, 1):
        valid = [s[1][3 * k:3 * k + 3] for s in tw if s[3 + k]]
        errs = len(tw) - len(valid)
        frozen = len(valid) >= 20 and all(len(set(axis)) == 1 for axis in zip(*valid))
        recent = [s[1][3 * k:3 * k + 3] for s in show if s[3 + k]]
        avg = [mean(axis) for axis in zip(*recent)] if recent else None
        delta = ([a - z for a, z in zip(avg, tare_tac[0][3 * k:3 * k + 3])]
                 if avg and tare_tac else None)
        if not tw:
            ok, detail = False, "no data"
        elif frozen:
            ok, detail = False, "frozen"
        elif errs > MAX_ERR_FRAC * len(tw):
            ok, detail = False, f"{errs} err/s"
        else:
            ok, detail = True, (f"{errs} err/s" if errs else "ok")
        st["mlx"].append({"avg": avg, "delta": delta, "ok": ok, "detail": detail, "errs": errs})

    st["futek"] = mean([s[2] for s in show]) if show else None
    st["dfutek"] = (st["futek"] - tare_tac[1]) if (st["futek"] is not None and tare_tac) else None

    # ---------- F/T ----------
    fw = [s for s in ft if now - s[0] <= WINDOW_S]
    st["ft_hz"] = len(fw) / WINDOW_S
    fshow = [v for t, v in fw if now - t <= SHOW_AVG_S]
    st["ft_avg"] = [mean(axis) for axis in zip(*fshow)] if fshow else None
    st["ft_net"] = ([a - z for a, z in zip(st["ft_avg"], st["tare_ft"])]
                    if st["ft_avg"] and st["tare_ft"] else None)
    # noise = scatter of the raw force around its smoothed value (a press or a
    # slide is slow compared with the 50 ms smoothing, so it hardly counts)
    rw = [s for s in resid if now - s[0] <= WINDOW_S]
    st["noise"] = (math.sqrt(sum(std([s[k] for s in rw]) ** 2 for k in (1, 2, 3)))
                   if len(rw) >= 10 else None)

    # ---------- checks ----------
    checks = [("ESP32", st["tac_hz"] >= MIN_TAC_HZ and st["tac_age"] < STALE_S,
               f"{st['tac_hz']:.0f} Hz"),
              ("MLX1", st["mlx"][0]["ok"], st["mlx"][0]["detail"]),
              ("MLX2", st["mlx"][1]["ok"], st["mlx"][1]["detail"])]
    if use_ft:
        checks.append(("F/T", st["ft_hz"] >= MIN_FT_HZ and st["ft_age"] < STALE_S,
                       f"{st['ft_hz']:.0f} Hz"))
    st["checks"] = checks
    st["all_ok"] = all(c[1] for c in checks)
    st["failing"] = ", ".join(f"{c[0]} {c[2]}" for c in checks if not c[1])
    return st


# ============================================================
# USER INTERFACE (live panel + keys)
# ============================================================

class UI:

    def __init__(self, args, port, shared, events, recorder, node, driver, reader):

        self.args = args
        self.port = port
        self.shared = shared
        self.events = events
        self.recorder = recorder
        self.node = node
        self.driver = driver
        self.reader = reader
        self.use_ft = not args.no_ft

        self.interactive = (termios is not None and sys.stdin.isatty() and sys.stdout.isatty())
        self.autostart = args.autostart or not self.interactive
        self.style = Style(self.interactive)
        self.term_open = False
        self.fd = None
        self.old_tty = None

        self.stats = None
        self.notice = ("", 0.0)
        self.confirm = {}
        self.ok_since = None
        self.resume_t0 = None
        self.provisional_zero = False

        self.marker_n = 0
        self.markers = []
        self.n_pauses = 0
        self.tac_down = False
        self.tac_down_t = 0.0
        self.tac_dropouts = 0
        self.ft_down = False
        self.ft_down_t = 0.0
        self.ft_dropouts = 0
        self.ft_busy = threading.Event()
        self.ft_tries = 0
        self.last_ft_try = -math.inf
        self.disk_free_mb = None

        self.next = collections.defaultdict(float)     # periodic jobs

    # ---------- terminal ----------
    def open_terminal(self):
        self.fd = sys.stdin.fileno()
        self.old_tty = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        sys.stdout.write("\033[?1049h\033[?25l\033[2J")
        sys.stdout.flush()
        self.term_open = True

    def close_terminal(self):
        if not self.term_open:
            return
        self.term_open = False
        try:
            sys.stdout.write("\033[0m\033[?25h\033[?1049l")
            sys.stdout.flush()
        except Exception:
            pass
        try:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_tty)
        except Exception:
            pass

    def read_keys(self, timeout):
        if not self.term_open:
            time.sleep(timeout)
            return ""
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return ""
        try:
            data = os.read(self.fd, 64).decode(errors="ignore")
        except OSError:
            return ""
        return ESC_SEQ.sub("", data)                 # drop arrow / function keys

    # ---------- main loop ----------
    def run(self):

        if self.interactive:
            self.open_terminal()
        else:
            print("[LOG] No terminal for keys: recording starts by itself when all "
                  "checks pass; stop with Ctrl+C.")

        self.stats = compute_stats(self.shared, time.monotonic(), self.use_ft)

        try:
            while True:
                keys = self.read_keys(0.05)
                now = time.monotonic()

                if now >= self.next["stats"] or keys:
                    self.stats = compute_stats(self.shared, now, self.use_ft)
                    self.next["stats"] = now + STATS_PERIOD

                for k in keys:
                    if self.on_key(k, now):
                        return

                self.watchdogs(now)
                self.state_machine(now)
                self.housekeeping(now)

                if self.interactive and now >= self.next["panel"]:
                    self.draw(now)
                    self.next["panel"] = now + PANEL_PERIOD
        finally:
            self.close_terminal()

    def notify(self, text):
        self.notice = (text, time.monotonic() + 6.0)
        if not self.interactive:
            print(text, flush=True)

    def confirmed(self, name, now):
        t = self.confirm.pop(name, None)
        if t is not None and now - t <= CONFIRM_S:
            return True
        self.confirm[name] = now
        return False

    # ---------- keys ----------
    def on_key(self, k, now):
        """Returns True to quit."""

        state = self.shared.state

        if k in ("\n", "\r"):
            if state == "CHECK":
                self.try_start(now)
            elif state == "PAUSED":
                self.notify("Paused - press p or SPACE to play.")

        elif k in ("p", "P", " "):
            if state == "REC":
                self.pause()
            elif state == "PAUSED":
                self.request_resume(now)
            elif state == "RESUMING":
                self.shared.set_state("PAUSED")
                self.events.add("resume_cancelled")
            else:
                self.notify("Not recording yet - press ENTER to start.")

        elif k in ("m", "M"):
            self.add_marker(now)

        elif k in ("z", "Z"):
            self.zero(now, "key")

        elif k in ("q", "Q"):
            if state in ("REC", "PAUSED", "RESUMING") and not self.confirmed("quit", now):
                self.notify("Press q again within 3 s to stop and save.")
                return False
            return True

        return False

    def try_start(self, now):
        st = self.stats
        if not st["all_ok"] and not self.confirmed("start", now):
            self.notify(f"Not ready: {st['failing']}. Press ENTER again within 3 s "
                        "to record anyway.")
            return
        self.start(now, "" if st["all_ok"] else st["failing"])

    def start(self, now, failing):

        os.makedirs(self.args.out, exist_ok=True)
        stem = datetime.now().strftime("shear_%Y%m%d_%H%M%S")
        if self.args.name:
            stem += "_" + self.args.name
        path = os.path.abspath(os.path.join(self.args.out, stem + ".csv"))

        self.recorder.open(path)
        self.events.open(path[:-4] + "_events.csv", now)

        if self.shared.in_contact() and self.shared.tare_ft is not None:
            self.events.add("zero_kept", "arm in contact at start - kept the earlier zero")
        else:
            self.zero(now, "start")

        self.shared.start_recording(now)
        self.tac_dropouts = self.ft_dropouts = 0

        st = self.stats
        self.events.add("recording_started", os.path.basename(path))
        self.events.add("settings", f"ESP32 {self.port} @ {self.args.baud}, F/T "
                        f"{'on' if self.use_ft else 'off'}, contact > {self.args.contact_n:.2f} N, "
                        f"topics {self.args.pub_hz} Hz")
        detail = (f"ESP32 {st['tac_hz']:.0f} Hz, MLX1 {st['mlx'][0]['detail']}, "
                  f"MLX2 {st['mlx'][1]['detail']}")
        if self.use_ft:
            detail += f", F/T {st['ft_hz']:.0f} Hz, noise {num(st['noise'], 1, 3)} N"
        self.events.add("checks", detail)
        if failing:
            self.events.add("started_with_failing_checks", failing)

    def pause(self):
        self.shared.set_state("PAUSED")
        self.recorder.flush(fsync=True)
        self.n_pauses += 1
        self.events.add("paused", f"segment {self.shared.segment}, {self.shared.rows:,} rows so far")

    def request_resume(self, now):
        self.shared.set_state("RESUMING")
        self.resume_t0 = now
        self.events.add("resume_requested", "checking sensors")

    def add_marker(self, now):
        state = self.shared.state
        if state == "CHECK":
            self.notify("Markers go into the CSV - start recording first (ENTER).")
            return
        self.marker_n += 1
        label = f"M{self.marker_n}"
        if state == "REC":
            self.shared.add_marker(label)
            self.events.add("marker", label)
        else:
            self.events.add("marker", f"{label} (paused - not in the CSV)")
        self.markers.append((label, now - self.shared.t_rec0, state == "REC"))
        self.notify(f"Marker {label} added.")

    def zero(self, now, why):

        if why == "key" and self.shared.in_contact() and not self.confirmed("zero", now):
            self.notify("In contact! Zero only in free air. Press z again within 3 s "
                        "to zero anyway.")
            return False

        ft_zero, tac_zero, evs = self.shared.tare(now, self.use_ft)
        for e in evs:
            self.events.add(*e)

        if ft_zero is None and tac_zero is None:
            self.events.add("zero_failed", "not enough sensor data in the last 0.5 s")
            return False

        parts = [f"({why})"]
        if ft_zero:
            parts.append("F/T F=({:+.2f}, {:+.2f}, {:+.2f}) N  T=({:+.3f}, {:+.3f}, {:+.3f}) Nm"
                         .format(*ft_zero))
        if tac_zero:
            parts.append("MLX1=({:.0f}, {:.0f}, {:.0f})  MLX2=({:.0f}, {:.0f}, {:.0f})"
                         .format(*tac_zero[0]) + f"  Futek={tac_zero[1]:.2f} N")
        self.events.add("zero", "  ".join(parts))

        if self.shared.state == "REC":
            self.shared.add_marker("ZERO")
        return True

    # ---------- sensor dropouts / recovery ----------
    def watchdogs(self, now):

        st = self.stats

        if st["tac_age"] > DEAD_S:
            if not self.tac_down:
                self.tac_down, self.tac_down_t = True, now
                self.tac_dropouts += 1
                self.events.add("esp32_lost", f"no tactile data for {DEAD_S:.0f} s")
        elif self.tac_down:
            self.tac_down = False
            self.events.add("esp32_back", f"tactile data again after {now - self.tac_down_t:.1f} s")

        if not self.use_ft:
            return

        if st["ft_age"] > DEAD_S:
            if not self.ft_down:
                self.ft_down, self.ft_down_t = True, now
                self.ft_dropouts += 1
                self.events.add("ft_lost", f"no {FT_TOPIC} for {DEAD_S:.0f} s - recovering")
            retry = FT_RETRY_S * min(2 ** self.ft_tries, 12)
            if not self.ft_busy.is_set() and now - self.last_ft_try >= retry:
                self.last_ft_try = now
                self.ft_tries += 1
                self.ft_busy.set()
                threading.Thread(target=recover_ft, daemon=True,
                                 args=(self.node, self.driver, self.events, self.ft_busy)).start()
        elif self.ft_down:
            self.ft_down = False
            self.ft_tries = 0
            self.last_ft_try = -math.inf
            self.events.add("ft_back", f"F/T data again after {now - self.ft_down_t:.1f} s")

    def state_machine(self, now):

        st = self.stats
        state = self.shared.state            # live state (stats can be 0.1 s old)

        if state == "CHECK":
            if not self.provisional_zero and st["all_ok"]:
                self.provisional_zero = self.zero(now, "auto, for the live view")
            if self.autostart:
                if st["all_ok"]:
                    self.ok_since = self.ok_since or now
                    if now - self.ok_since >= AUTOSTART_OK_S:
                        self.start(now, "")
                else:
                    self.ok_since = None

        elif state == "RESUMING":
            if now - self.resume_t0 < RESUME_SETTLE_S:
                return
            st = self.stats = compute_stats(self.shared, now, self.use_ft)
            tac_ok = self.reader.connected and st["tac_age"] < RESUME_FRESH_S
            ft_ok = (not self.use_ft) or st["ft_age"] < RESUME_FRESH_S
            if tac_ok and ft_ok:
                seg = self.shared.resume()
                self.events.add("recording_resumed", f"segment {seg}")
            elif now - self.resume_t0 > RESUME_TIMEOUT_S:
                self.shared.set_state("PAUSED")
                why = ", ".join(n for n, ok in (("ESP32", tac_ok), ("F/T", ft_ok)) if not ok)
                self.events.add("resume_failed", f"{why} not streaming after "
                                f"{RESUME_TIMEOUT_S:.0f} s - still paused")
                self.notify(f"Could not resume: {why} not streaming. Check the cable, "
                            "then press p to try again.")

    def housekeeping(self, now):

        if now >= self.next["flush"]:
            fsync = now >= self.next["fsync"]
            self.recorder.flush(fsync=fsync)
            if fsync:
                self.next["fsync"] = now + FSYNC_PERIOD
            self.next["flush"] = now + FLUSH_PERIOD

        if now >= self.next["disk"]:
            try:
                where = self.args.out if os.path.isdir(self.args.out) else "."
                self.disk_free_mb = shutil.disk_usage(where).free / 1e6
            except OSError:
                self.disk_free_mb = None
            self.next["disk"] = now + DISK_PERIOD

        st = self.stats
        if now >= self.next["status"]:
            self.node.publish_status({
                "state": st["state"], "segment": st["segment"], "rows": st["rows"],
                "file": os.path.basename(self.recorder.path or ""),
                "tac_hz": round(st["tac_hz"]), "ft_hz": round(st["ft_hz"]),
                "checks_ok": st["all_ok"], "in_contact": st["press"] is not None,
                "presses": st["press_count"],
            })
            self.next["status"] = now + STATUS_PERIOD

        if not self.interactive and now >= self.next["plain"]:
            net = st["ft_net"]
            f = ("F net ({:+.2f}, {:+.2f}, {:+.2f}) N".format(*net[:3]) if net else "F net -")
            checks = "checks OK" if st["all_ok"] else f"NOT READY: {st['failing']}"
            print(f"[{self.shared.state}] {checks} | tac {st['tac_hz']:.0f} Hz | "
                  f"F/T {st['ft_hz']:.0f} Hz | {f} | presses {st['press_count']} | "
                  f"rows {st['rows']:,}", flush=True)
            self.next["plain"] = now + PLAIN_STATUS_PERIOD

    # ---------- panel ----------
    def draw(self, now):

        s = self.style
        st = self.stats
        state = self.shared.state
        rule = s("─" * 79, DIM)
        out = []

        badge = {
            "CHECK": s(" CHECKING SENSORS - not recording ", "30;43"),
            "REC": s(" ● RECORDING ", "1;97;41"),
            "PAUSED": s(" ❚❚ PAUSED - not writing ", "30;43"),
            "RESUMING": s(f" RESUMING - checking sensors {now - (self.resume_t0 or now):.0f} s ",
                          "30;46"),
        }.get(state, state)
        head = s("SHEAR LOGGER", BOLD) + "  " + badge
        if st["t_rec0"] is not None:
            head += (f"  seg {st['segment']}  {hms(now - st['t_rec0'])}  "
                     f"{st['rows']:,} rows  {self.recorder.size_mb():.1f} MB")
        out.append(head)

        fname = (os.path.relpath(self.recorder.path) if self.recorder.path
                 else "(created when recording starts)")
        disk = ""
        if self.disk_free_mb is not None:
            disk = f"   disk free {self.disk_free_mb / 1000:.1f} GB"
            if self.disk_free_mb < LOW_DISK_MB:
                disk = s(disk + "  LOW!", "1;31")
        out.append(f"file  {fname}{disk}")
        out.append(rule)

        # ---------- tactile ----------
        port = "" if self.reader.connected else s("   PORT CLOSED - reopening", "1;31")
        out.append(s("TACTILE", BOLD) + f"  {self.port}   {st['tac_hz']:.0f} Hz   "
                   f"bad lines {st['bad_lines']}{port}")
        out.append(" " * 7 + "".join(h.rjust(9) for h in ("x", "y", "z")) + "  |"
                   + "".join(h.rjust(9) for h in ("Δx", "Δy", "Δz")))
        for k, m in enumerate(st["mlx"]):
            a = m["avg"] or [None] * 3
            d = m["delta"] or [None] * 3
            tag = s(m["detail"], GREEN if m["ok"] else "1;31")
            out.append(f"  MLX{k + 1} " + "".join(num(v, 9, 0) for v in a) + "  |"
                       + "".join(num(v, 9, 0, True) for v in d) + f"   {tag}")
        out.append("  Futek" + num(st["futek"], 9, 2) + " N" + " " * 16 + "  |"
                   + num(st["dfutek"], 9, 2, True) + " N")

        # ---------- F/T ----------
        if self.use_ft:
            age = "-" if st["ft_age"] == math.inf else f"{st['ft_age'] * 1000:.0f} ms ago"
            noise = st["noise"]
            ntxt = f"noise ±{noise:.2f} N" if noise is not None else "noise -"
            if noise is not None and noise > st["contact_on"]:
                ntxt = s(ntxt + " - raise --contact-n", YELLOW)
            out.append(s("F/T", BOLD) + f"  {FT_TOPIC}   {st['ft_hz']:.0f} Hz   last {age}   {ntxt}")
            out.append(" " * 7 + "".join(h.rjust(9) for h in ("Fx", "Fy", "Fz")) + "  |"
                       + "".join(h.rjust(9) for h in ("Tx", "Ty", "Tz")))
            raw = st["ft_avg"] or [None] * 6
            out.append("  raw  " + "".join(num(v, 9, 2, True) for v in raw[:3]) + "  |"
                       + "".join(num(v, 9, 3, True) for v in raw[3:]))
            if st["ft_net"]:
                net = st["ft_net"]
                out.append("  net  " + "".join(num(v, 9, 2, True) for v in net[:3]) + "  |"
                           + "".join(num(v, 9, 3, True) for v in net[3:]))
            else:
                out.append("  net    (not zeroed yet - press z with the arm in free air)")

            if st["tare_ft"] is None:
                contact = "-"
            elif st["press"]:
                p = st["press"]
                contact = s(f"YES  press {p['id']}  {now - p['t0']:.1f} s", "1;31")
            else:
                contact = s("no", GREEN)
            line = (f"CONTACT  {contact}   |F| {st['contact_mag']:.2f} N "
                    f"(> {st['contact_on']:.2f})   presses {st['press_count']}")
            lp = st["last_press"]
            if lp and not st["press"]:
                line += f"   last: {lp['dur']:.1f} s, peak {lp['peak_f']:.1f} N"
            out.append(line)

        out.append(rule)

        # ---------- checks / keys ----------
        parts = [s(("✓ " if ok else "✗ ") + f"{label} {detail}", GREEN if ok else "1;31")
                 for label, ok, detail in st["checks"]]
        verdict = s("ALL OK", "1;32") if st["all_ok"] else s("NOT READY", "1;31")
        out.append("CHECKS  " + "  ".join(parts) + "  → " + verdict)

        if state == "CHECK":
            if st["all_ok"]:
                out.append(s("Sensors OK. Arm in FREE AIR? Press ENTER to start recording "
                             "(zero is taken then).", "1;32"))
            else:
                out.append(s("Waiting for all checks to pass ...", YELLOW))
            keys = "[ENTER] start recording   [z] zero   [q] quit"
        elif state == "REC":
            keys = "[p]/[SPACE] pause   [m] marker   [z] zero   [q] stop & save"
        elif state == "PAUSED":
            keys = "[p]/[SPACE] PLAY   [m] marker   [z] zero   [q] stop & save"
        else:
            keys = "[p]/[SPACE] cancel   [q] stop & save"
        out.append(s("KEYS", BOLD) + "    " + keys)

        text, until = self.notice
        if text and now < until:
            out.append(s(text, "1;33"))

        out.append(s("─ events " + "─" * 70, DIM))
        cols, rows = shutil.get_terminal_size((80, 24))
        out += self.events.lines(rows - len(out) - 1)
        out = [clip(line, cols - 1) for line in out]

        sys.stdout.write("\033[H" + "\033[K\n".join(out) + "\033[K\033[J")
        sys.stdout.flush()


# ============================================================
# SUMMARY
# ============================================================

def print_summary(ui, shared, recorder, events, reader, contact_on, stopped_by):

    with shared.lock:
        t_rec0 = shared.t_rec0
        rows = shared.rows
        segment = shared.segment
        presses = [dict(p) for p in shared.presses]
        current = dict(shared.press) if shared.press else None
        mlx_err = list(shared.rec_mlx_err)
        bad = shared.rec_bad_lines

    if t_rec0 is None:
        print("[LOG] Recording was never started - no CSV written.")
        return

    dur = time.monotonic() - t_rec0
    bar = "=" * 74
    print("\n" + bar)
    print(" SHEAR LOGGER - SUMMARY")
    print(bar)
    print(f"  data    : {recorder.path}")
    print(f"            {rows:,} rows, {recorder.size_mb():.1f} MB")
    print(f"  events  : {events.path}")
    print(f"  time    : {hms(dur)} from start to stop, {segment} segment(s), "
          f"{ui.n_pauses if ui else 0} pause(s)   [stopped with {stopped_by}]")
    print(f"  tactile : failed reads MLX1 {mlx_err[0]}, MLX2 {mlx_err[1]}, bad lines {bad}, "
          f"dropouts {ui.tac_dropouts if ui else 0}, port reopens {reader.reopens if reader else 0}")
    if ui and ui.use_ft:
        print(f"  F/T     : dropouts {ui.ft_dropouts}")
        print(f"  presses : {len(presses) + (1 if current else 0)} detected "
              f"(smoothed |F net| > {contact_on:.2f} N)")
        if presses or current:
            print("     #   start_s    dur_s   peak|F|N  peak|Fz|N  peak|Fxy|N")
            for p in presses + ([current] if current else []):
                dur_p = p.get("dur")
                note = "" if p["recorded"] else "   not recording"
                if p.get("note"):
                    note += f"   {p['note']}"
                if dur_p is None:
                    note += "   still in contact at stop"
                print(f"  {p['id']:4d}  {p['t0'] - t_rec0:8.2f}  {num(dur_p, 7, 2)}  "
                      f"{p['peak_f']:9.2f}  {p['peak_fz']:9.2f}  {p['peak_fxy']:10.2f}{note}")
    if ui and ui.markers:
        print("  markers : " + ", ".join(f"{label} @ {t:.1f} s" + ("" if rec else " (paused)")
                                        for label, t, rec in ui.markers))
    print(bar)


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Tactile + F/T logger: sensor check, then record to CSV with pause/play.")
    ap.add_argument("--port", help="ESP32 serial port (default: ESP32_PORT if plugged in, "
                                   "else asked)")
    ap.add_argument("--ft-port", default=FT_PORT,
                    help="F/T sensor serial port; '' = use the driver's own setting "
                         "(default %(default)s)")
    ap.add_argument("--baud", type=int, default=ESP32_BAUD)
    ap.add_argument("--out", default=LOG_DIR, help="folder for the files (default %(default)s)")
    ap.add_argument("--name", default="", help="text added to the file name, e.g. trial3")
    ap.add_argument("--contact-n", type=float, default=CONTACT_ON_N,
                    help="contact threshold on |F net| in N (default %(default)s)")
    ap.add_argument("--pub-hz", type=float, default=PUB_HZ,
                    help="rate of the live tactile topics, 0 = no topics (default %(default)s)")
    ap.add_argument("--no-ft", action="store_true", help="tactile only (no F/T sensor)")
    ap.add_argument("--ft-ws", default=FT_WS,
                    help="folder of the RFT driver workspace (has install/setup.bash) "
                         "(default %(default)s)")
    ap.add_argument("--autostart", action="store_true",
                    help="start recording by itself once all checks pass")
    args = ap.parse_args()
    args.name = re.sub(r"[^A-Za-z0-9_-]+", "-", args.name).strip("-")
    port = args.port               # asked for after the F/T driver has its port
    if not port and ESP32_PORT and os.path.exists(ESP32_PORT):
        port = ESP32_PORT
    ui = None

    interactive = termios is not None and sys.stdin.isatty() and sys.stdout.isatty()
    events = EventLog(echo=not interactive)
    shared = Shared(args.contact_n)

    # No rclpy signal handlers: Ctrl+C must reach this script while ROS is still
    # up, so continuous output can be switched off cleanly.
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()

    node = LoggerNode(shared, events, not args.no_ft, args.pub_hz)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    # Own spin loop (not executor.spin) so it can be stopped and joined before
    # ROS is shut down - shutting ROS down under a spinning thread aborts Python.
    spin_stop = threading.Event()
    spin_errors = set()

    def spin():
        while not spin_stop.is_set():
            try:
                executor.spin_once(timeout_sec=0.1)
            except Exception as e:
                if spin_stop.is_set():
                    break
                if repr(e) not in spin_errors:
                    spin_errors.add(repr(e))
                    events.add("ros_error", repr(e)[:120])
                time.sleep(0.05)

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()

    def on_term(signum, frame):
        raise KeyboardInterrupt

    def on_hup(signum, frame):
        # terminal window closed: still save the CSV and stop the driver, but
        # write nothing more to the vanished terminal
        try:
            devnull = open(os.devnull, "w")
            sys.stdout = sys.stderr = devnull
        except OSError:
            pass
        if ui is not None:
            ui.interactive = False
            ui.term_open = False
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_hup)

    driver = FTDriver(args.ft_ws, args.ft_port)
    recorder = Recorder()
    stop = threading.Event()
    reader = None
    ui = None
    stopped_by = "q"
    exit_code = 0

    print("\nshear_logger - starting the sensors (nothing is written until recording starts)\n")

    try:
        if not args.no_ft:
            start_ft(node, driver, shared)
        port = choose_port(port)        # the F/T's port now shows as "in use"
        ser = open_esp32(port, args.baud)

        reader = Esp32Reader(ser, port, args.baud, shared, recorder, node, events, stop)
        reader.start()

        ui = UI(args, port, shared, events, recorder, node, driver, reader)
        ui.run()

    except KeyboardInterrupt:
        stopped_by = "Ctrl+C"
    except SetupError as e:
        stopped_by = "error"
        exit_code = 1
        print(f"\n[ERROR] {e}")
    except Exception:
        stopped_by = "error"
        exit_code = 1
        if ui is not None:
            ui.close_terminal()
        import traceback
        traceback.print_exc()

    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # finish cleanup even on a 2nd Ctrl+C
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        if ui is not None:
            ui.close_terminal()

        with shared.lock:
            was_recording = shared.t_rec0 is not None
            shared.state = "STOPPED"
            rows = shared.rows

        stop.set()
        if reader is not None:
            reader.join(timeout=2.0)

        if was_recording:
            events.add("recording_stopped", f"{rows:,} rows ({stopped_by})")
        recorder.close()

        # no new driver launches; let a running F/T recovery finish (max 5 s)
        driver.closing = True
        t_end = time.monotonic() + 5.0
        while ui is not None and ui.ft_busy.is_set() and time.monotonic() < t_end:
            time.sleep(0.05)

        if driver.proc is not None:
            if driver.alive():
                ok, msg = set_continuous(node, False, timeout=5.0)
                print("[FT] Continuous output OFF." if ok else
                      f"[FT] Could not switch continuous output off ({msg}).")
            print("[FT] Stopping the F/T driver ...")
            driver.stop()

        # stop spinning BEFORE shutting ROS down
        spin_stop.set()
        spin_thread.join(timeout=2.0)
        for action in (node.destroy_node, rclpy.shutdown):
            try:
                action()
            except Exception:
                pass

        print_summary(ui, shared, recorder, events, reader, args.contact_n, stopped_by)
        events.close()
        print("[LOG] Done.")

        # Everything is saved and closed. Exit right here so Python's own shutdown
        # cannot trip over ROS's C++ threads ("terminate called ... core dumped").
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


if __name__ == "__main__":
    main()
