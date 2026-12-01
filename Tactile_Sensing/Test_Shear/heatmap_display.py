"""
heatmap_display.py
===========================
Live tactile display: WHERE the touch is, HOW HARD (normal force) and WHICH
WAY it is being pushed sideways (shear in any direction: robot X and Y).

    python3 heatmap_display.py                       # live, ESP32 on USB_PORT
    python3 heatmap_display.py --port /dev/ttyUSB0
    python3 heatmap_display.py --replay shear_logs/shear_20261115_133817.csv
    python3 heatmap_display.py --replay <csv> --start 30 --speed 0.5

--replay plays a shear_log.py recording through exactly the same pipeline and
also draws what the F/T measured (dotted), so you can check the model
against the truth without the sensor connected.

Who does what
-------------
  IDW classifier (calibration_normal_force.json)    -> WHERE (row, col on the 3x6 grid)
                                                       + touch / no-touch gate
  Combined model (tactile_combined_mlp_model.joblib) -> normal force (N) and the shear
                                                       vector (shear_x, shear_y in N,
                                                       along robot X and Y)
  (train it with train_combined_model.py; the old 1-axis model still works with
   shear_heatmap_display.py)

Layout
------
  +--------------------------------------+---------------------------------+
  | HEATMAP  (pad, 30 x 14 mm)           | CELL READOUT (top right)        |
  |  colour  = normal force              |  3 x 6 tiles, one per cell:     |
  |  ---     = 3x6 normal grid           |  normal N, shear arrow, |shear| |
  |  - - -   = 2x4 shear grid, <> points +----------------+----------------+
  |  arrows  = shear per cell (any dir.) | SHEAR COMPASS  | |shear|, x, y  |
  |  ring    = touch location            +----------------+----------------+
  | colour bar                           | FORCE vs TIME (normal, x, y)    |
  | status: touch | normal | shear       |                                 |
  +--------------------------------------+---------------------------------+

How the 2x4 shear calibration maps onto the 3x6 heatmap
-------------------------------------------------------
The 8 shear points split the same 30 x 14 mm pad into 2 x 4 shear cells
(7.5 x 7 mm each, i.e. 1.5 x 1.5 normal cells). Their centres are listed in
SHEAR_POINTS_MM; change that list if your Franka waypoints sit elsewhere.
Shear is then spread over the 18 heatmap cells by convolution:
  * shear per cell  = predicted shear vector x the same Gaussian kernel the
                      normal force uses (a point load spread over neighbours)
  * coverage        = (union of the calibrated shear cells) convolved with a
                      Gaussian. Cells with low coverage are outside what the
                      Franka calibrated: their arrows and values are faded and
                      marked "~" (extrapolated).

Arrows show the direction the surface is being dragged (the way the probe or
your finger moved). Check once: drag a finger to the right - the arrows must
point right. If not, fix ROBOT_X_ON_SCREEN / ROBOT_Y_ON_SCREEN below.

Keys: r = re-baseline (hands off the sensor first), q = quit.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import deque

import joblib
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch
from scipy.ndimage import gaussian_filter

# Needed so joblib can unpickle the saved model (it references this class).
from force_model_wrapper import ScaledMLPRegressor  # noqa: F401

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# HARDWARE / FILES
# ============================================================================
USB_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0"
BAUD_RATE = 460800
NUM_SAMPLES = 2000            # samples averaged for the start-up baseline (~2.3 s, hands off)

CALIBRATION_FILE = os.path.join(SCRIPT_DIR, "calibration_normal_force.json")
MODEL_FILENAME = os.path.join(SCRIPT_DIR, "tactile_combined_mlp_model.joblib")

FEATURE_ORDER = ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]
MLX_INVALID = -9999           # ESP32: failed MLX read
MLX_EMPTY = -1                # ESP32: x,y,z all -1 = no new sample from that MLX on this line

PREDICT_INTERVAL_S = 1.0 / 30.0   # model is asked at most this often
PRED_EMA_ALPHA = 0.5              # smoothing on the model output (1 = none)

# ============================================================================
# NOISE FILTERING / TOUCH DETECTION (same meaning as the normal-force display)
# ============================================================================
EMA_ALPHA = 0.9               # smoothing on the delta used for WHERE (IDW)
# A touch starts when EITHER the model's normal force OR the raw magnetometer
# change is big enough. The model works in N, so it does not depend on how many
# counts a press gives on today's sensor (remounting the pad changes that a lot).
TOUCH_ON_N = 0.30             # model normal force above this starts a touch
TOUCH_OFF_N = 0.15            # ... and it ends below this
NO_TOUCH_THRESHOLD = 800      # |delta| (counts) above this also starts a touch (old rule)
TOUCH_OFF_FRACTION = 0.7      # ... and it ends below this fraction of it (hysteresis: no flicker
                              # on light presses that hover around the threshold)
GLOW_SIGMA = 1.2              # spread of a touch over neighbouring cells (in cells)

# ============================================================================
# ADAPTIVE BASELINE
# ============================================================================
REST_MAGNITUDE_LIMIT = NO_TOUCH_THRESHOLD * 0.5
REST_MAX_FORCE_N = 0.15       # ... and the model must see less than this: a light press held
                              # still is never zeroed away
REST_HOLD_SECONDS = 1.0
BASELINE_DRIFT_ALPHA = 0.01   # per sample, must be 0..1 (the old display had 2, which flips the
                              # baseline back and forth instead of blending it)
STALE_WINDOW_SECONDS = 5
STALE_FLATNESS_STD = 40.0
STALE_DRIFT_ALPHA = 0.01
STALE_MAX_FORCE_N = 0.3       # only re-zero a "stuck" reading if the model sees < this force,
                              # so a press held still for 5 s isn't zeroed away

# ============================================================================
# PAD GEOMETRY
# ============================================================================
PHYSICAL_WIDTH = 30.0         # mm (columns run along this)
PHYSICAL_HEIGHT = 14.0        # mm (rows run along this)

SHEAR_GRID_ROWS, SHEAR_GRID_COLS = 2, 4
SHEAR_CELL_MM = (PHYSICAL_WIDTH / SHEAR_GRID_COLS, PHYSICAL_HEIGHT / SHEAR_GRID_ROWS)
# Centres of the 8 calibrated shear points (x = along width, y = down from the top edge), mm.
# Listed in press order P1..P8. Default: evenly over the whole pad.
SHEAR_POINTS_MM = [((c + 0.5) * SHEAR_CELL_MM[0], (r + 0.5) * SHEAR_CELL_MM[1])
                   for r in range(SHEAR_GRID_ROWS) for c in range(SHEAR_GRID_COLS)]
COVERAGE_BLUR_MM = 2.5        # Gaussian used to fade shear confidence outside the calibrated cells
COVERAGE_FADE_BELOW = 0.6     # cells below this coverage are marked "~" (extrapolated)

# Which way robot +X and +Y point on screen: "right", "left", "up" or "down".
# Default from the press order: P1 -> P4 (left to right on screen) runs along
# robot -Y (y -40 -> -55 mm) and P1 -> P5 (top to bottom) along robot -X
# (x 566 -> 563 mm), so +Y = left and +X = up.
# Check once: drag a finger to the right across the pad - the arrows must point
# right; drag it up - they must point up. Swap the words here if not.
ROBOT_X_ON_SCREEN = "up"
ROBOT_Y_ON_SCREEN = "left"

# ============================================================================
# DISPLAY
# ============================================================================
HEAT_VMAX_N = None            # colour-bar top (N). None = from the training data
SHEAR_FULL_N = None           # shear at full arrow length / gauge end (N). None = from training data
SHEAR_DEADBAND_N = None       # shear below this shows as 0. None = from training
HISTORY_SECONDS = 6.0
FRAME_MS = 80
RASTER_MM = 0.2               # heatmap resolution
MIN_ARROW_FRAC = 0.10         # arrows shorter than this fraction of full length are hidden

BG, PANEL, EDGE = "#0F111A", "#161822", "#2B2D3A"
TXT, DIM = "#E6E8EF", "#7E8496"
C_NORMAL, C_SHEAR, C_GRID = "#FF9100", "#22D3EE", "#00E5FF"
C_SX, C_SY = "#22D3EE", "#C084FC"     # shear along robot X / Y (time plot, readout)

SCREEN_DIRS = {"right": (1.0, 0.0), "left": (-1.0, 0.0),     # in plot coordinates,
               "up": (0.0, -1.0), "down": (0.0, 1.0)}        # whose y axis points down
ARROWS8 = "→↗↑↖←↙↓↘"

# --- runtime state ---
data_queue = queue.Queue()
manual_rebaseline_requested = threading.Event()
cells, GRID_ROWS, GRID_COLS = {}, 0, 0
axis_std, axis_weight = np.ones(7), np.ones(7)
current_baseline = np.zeros(7)
model, info = None, {}


# ============================================================================
# MODEL + CALIBRATION
# ============================================================================
def allow_numpy2_pickles():
    """Let numpy 1.x load a model that was saved under numpy 2.x.

    numpy 2 pickles the MLP's random generator (and numpy scalars) in a form
    numpy 1 does not understand ("... MT19937 ... is not a known BitGenerator
    module" / "No module named numpy._core"). The generator is only used for
    training, so predictions are unaffected. Does nothing on numpy 2.
    """
    if int(np.__version__.split(".")[0]) >= 2:
        return
    import numpy.core
    if "numpy._core" not in sys.modules:                 # numpy < 1.26 has no numpy._core
        sys.modules["numpy._core"] = numpy.core
        for sub in ("multiarray", "numeric", "_multiarray_umath", "umath", "fromnumeric"):
            if hasattr(numpy.core, sub):
                sys.modules[f"numpy._core.{sub}"] = getattr(numpy.core, sub)
    import numpy.random._pickle as rp
    if getattr(rp, "_np2_compat", False):
        return
    old_bitgen = getattr(rp, "__bit_generator_ctor")
    subclasses = {}

    def bitgen(name="MT19937", *_):
        if not isinstance(name, type):
            return old_bitgen(name)
        if name not in subclasses:                       # numpy 2 also pickles the seed sequence
            def __setstate__(self, state):
                self.state = state[0] if isinstance(state, tuple) else state
            subclasses[name] = type(name.__name__, (name,), {"__setstate__": __setstate__})
        return subclasses[name]()

    def wrap(old, cls):
        def ctor(bg="MT19937", *_):
            if isinstance(bg, np.random.BitGenerator):
                return cls(bg)
            return old(bitgen(bg) if isinstance(bg, type) else bg)
        return ctor

    setattr(rp, "__bit_generator_ctor", bitgen)
    setattr(rp, "__randomstate_ctor", wrap(getattr(rp, "__randomstate_ctor"), np.random.RandomState))
    setattr(rp, "__generator_ctor", wrap(getattr(rp, "__generator_ctor"), np.random.Generator))
    rp._np2_compat = True


def load_shear_model(path):
    allow_numpy2_pickles()
    bundle = joblib.load(path)
    if not (isinstance(bundle, dict) and "model" in bundle):
        sys.exit(f"{path} is not a shear-model bundle - run train_shear_model.py first.")
    if bundle.get("feature_order") != FEATURE_ORDER:
        sys.exit(f"Feature order mismatch: model {bundle.get('feature_order')} vs {FEATURE_ORDER}")
    if bundle.get("outputs", [])[:3] != ["normal_N", "shear_x_N", "shear_y_N"]:
        sys.exit(f"{path} has outputs {bundle.get('outputs')} - this display needs the combined "
                 "model from train_combined_model.py (the old 1-axis model runs with "
                 "shear_heatmap_display.py).")
    return bundle["model"], bundle


def screen_matrix():
    """2x2 matrix: plot vector = M @ (shear_x, shear_y)."""
    try:
        ex, ey = (np.array(SCREEN_DIRS[d]) for d in (ROBOT_X_ON_SCREEN, ROBOT_Y_ON_SCREEN))
    except KeyError:
        sys.exit("ROBOT_X_ON_SCREEN / ROBOT_Y_ON_SCREEN must be right, left, up or down")
    if abs(ex @ ey) > 0.5:
        sys.exit("ROBOT_X_ON_SCREEN and ROBOT_Y_ON_SCREEN must be perpendicular "
                 "(one left/right, the other up/down)")
    return np.column_stack([ex, ey])


def glyph(u, v):
    """Arrow character for a plot-coordinate vector (y down)."""
    if u == 0 and v == 0:
        return ""
    a = np.degrees(np.arctan2(-v, u)) % 360
    return ARROWS8[int((a + 22.5) // 45) % 8]


def load_calibration(path):
    global cells, GRID_ROWS, GRID_COLS, axis_std, axis_weight
    with open(path) as f:
        calib = json.load(f)
    GRID_ROWS, GRID_COLS = calib["grid_rows"], calib["grid_cols"]
    cells = {tuple(map(int, k.split(","))): np.array(v) for k, v in calib["cells"].items()}
    if len(cells) >= 2:
        axis_std = np.std(np.stack(list(cells.values())), axis=0)
        axis_std[axis_std < 1e-6] = 1.0
    if "cell_noise" in calib and len(calib["cell_noise"]) >= 2:
        noise = np.mean(np.stack([np.array(v) for v in calib["cell_noise"].values()]), axis=0)
        noise[noise < 1e-6] = 1e-6
        snr = axis_std / noise
        axis_weight = snr / np.mean(snr)
    print(f"Loaded {len(cells)} calibrated cells ({GRID_ROWS}x{GRID_COLS} grid)")


# ============================================================================
# DATA SOURCES
# ============================================================================
class SerialSource:
    truth = None

    def __init__(self, port):
        import serial
        try:
            self.ser = serial.Serial(port, BAUD_RATE, timeout=1)
        except serial.SerialException as e:
            sys.exit(f"Error opening serial port {port}: {e}")
        self.ser.setDTR(False)
        self.ser.setRTS(False)
        time.sleep(1.5)

    def readline(self):
        return self.ser.readline()

    def flush(self):
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()


class ReplaySource:
    """Plays a shear_log.py CSV at real speed (x speed), with the F/T as truth."""

    def __init__(self, path, speed, start_s):
        import pandas as pd
        cols = ["t_s", "x1", "y1", "z1", "x2", "y2", "z2", "futek_N", "fx_net", "fy_net", "fz_net"]
        df = pd.read_csv(path, usecols=cols, low_memory=False)
        self.t = df["t_s"].to_numpy(float)
        mlx = df[cols[1:7]].fillna(MLX_INVALID).astype(int).astype(str)
        futek = df["futek_N"].fillna(0).map("{:.3f}".format)
        self.lines = (mlx.agg(",".join, axis=1) + "," + futek).str.encode("ascii").tolist()
        ux = info["shear_frame"]["x"]["ft_unit"]
        uy = info["shear_frame"]["y"]["ft_unit"]
        smooth = lambda v: v.rolling(87, center=True, min_periods=1).mean().to_numpy(float)  # ~0.1 s
        self.fn_true = smooth(info.get("normal_sign", -1.0) * df["fz_net"])
        self.sx_true = smooth(ux[0] * df["fx_net"] + ux[1] * df["fy_net"])
        self.sy_true = smooth(uy[0] * df["fx_net"] + uy[1] * df["fy_net"])
        self.speed, self.start_s = speed, start_s
        self.i, self.paced, self.truth = 0, False, None
        print(f"Replaying {os.path.basename(path)}: {len(self.t):,} rows, {self.t[-1]:.0f} s")

    def start_playback(self):
        self.i = int(np.searchsorted(self.t, self.start_s))
        self.paced = True
        self.t0_wall, self.t0_data = time.time(), self.t[min(self.i, len(self.t) - 1)]

    def readline(self):
        if self.i >= len(self.t):
            time.sleep(0.05)
            return b""
        if self.paced:
            wait = self.t0_wall + (self.t[self.i] - self.t0_data) / self.speed - time.time()
            if wait > 1.0:                      # pause in the recording: skip it
                self.t0_wall -= wait - 0.01
            elif wait > 0.0005:
                time.sleep(wait)
            self.truth = (self.fn_true[self.i], self.sx_true[self.i], self.sy_true[self.i])
        line = self.lines[self.i]
        self.i += 1
        return line

    def flush(self):
        pass

    def close(self):
        pass


def parse_line(raw, last):
    """b'x1,y1,z1,x2,y2,z2,force' -> 7-vector, holding each MLX's last good
    reading over -9999 (failed) and -1,-1,-1 (no new sample) lines."""
    parts = raw.decode("utf-8", errors="ignore").strip().split(",")
    if len(parts) < 7:
        return None
    try:
        v = [float(p) for p in parts[:7]]
    except ValueError:
        return None
    for k, s in enumerate((v[0:3], v[3:6])):
        if MLX_INVALID in s or all(x == MLX_EMPTY for x in s):
            continue
        last[k] = s
    if last[0] is None or last[1] is None:
        return None
    return np.array(last[0] + last[1] + [v[6]])


def capture_baseline(source, prompt):
    if prompt:
        input("Hands off the sensor, then press Enter to capture the baseline...")
    source.flush()
    last, readings = [None, None], []
    t0, n_lines, n_empty, examples = time.time(), 0, 0, []
    print("Capturing baseline...")
    while len(readings) < NUM_SAMPLES:
        raw = source.readline()
        if not raw:
            n_empty += 1
        else:
            n_lines += 1
            if len(examples) < 5:
                examples.append(raw)
        try:
            sample = parse_line(raw, last)
        except Exception:
            sample = None
        if sample is not None:
            readings.append(sample)
            if len(readings) % 500 == 0:
                print(f"  {len(readings)}/{NUM_SAMPLES}")
        if not readings and time.time() - t0 > 8:
            print(f"\n[!] No usable sensor data after 8 s: {n_lines} lines received, "
                  f"{n_empty} read timeouts.")
            if examples:
                print("    First lines received (expected 'x1,y1,z1,x2,y2,z2,force'):")
                for e in examples:
                    print("     ", e)
            else:
                print("    Nothing is arriving: wrong port, ESP32 not streaming, or another "
                      "program (shear_log.py / the old display) is reading this port.")
            sys.exit(1)
    base = np.mean(readings, axis=0)
    print("Baseline:", np.round(base, 1))
    return base


# ============================================================================
# SENSOR THREAD
# ============================================================================
def sensor_thread(source, baseline):
    """Smooths the stream, predicts forces, keeps the baseline zeroed and pushes
    (delta, normal_N, shear_x_N, shear_y_N, truth) to the plot."""
    global current_baseline
    current_baseline = baseline.copy()
    window = deque(maxlen=info.get("smooth_window", 15))
    last = [None, None]
    filtered_delta, rest_since = None, None
    mag_history = deque()
    last_predict, fn, sx, sy = 0.0, 0.0, 0.0, 0.0

    while True:
        try:
            sample = parse_line(source.readline(), last)
        except Exception:
            continue
        if sample is None:
            continue
        window.append(sample)
        if len(window) < window.maxlen:
            continue

        raw_avg = np.mean(window, axis=0)
        raw_delta = raw_avg - current_baseline
        filtered_delta = raw_delta if filtered_delta is None else (
            EMA_ALPHA * raw_delta + (1 - EMA_ALPHA) * filtered_delta)

        now = time.time()
        if now - last_predict >= PREDICT_INTERVAL_S:
            last_predict = now
            p = model.predict(raw_delta[:6].reshape(1, -1))[0]
            fn = PRED_EMA_ALPHA * float(p[0]) + (1 - PRED_EMA_ALPHA) * fn
            sx = PRED_EMA_ALPHA * float(p[1]) + (1 - PRED_EMA_ALPHA) * sx
            sy = PRED_EMA_ALPHA * float(p[2]) + (1 - PRED_EMA_ALPHA) * sy

        if manual_rebaseline_requested.is_set():
            current_baseline = raw_avg.copy()
            filtered_delta = np.zeros(7)
            rest_since = None
            mag_history.clear()
            manual_rebaseline_requested.clear()
            data_queue.put((filtered_delta.copy(), 0.0, 0.0, 0.0, source.truth))
            continue

        # adaptive re-zero while resting (small change AND the model sees no force)
        raw_mag = np.linalg.norm(raw_delta)
        if raw_mag < REST_MAGNITUDE_LIMIT and abs(fn) < REST_MAX_FORCE_N:
            if rest_since is None:
                rest_since = now
            elif now - rest_since >= REST_HOLD_SECONDS:
                current_baseline = (BASELINE_DRIFT_ALPHA * raw_avg +
                                    (1 - BASELINE_DRIFT_ALPHA) * current_baseline)
        else:
            rest_since = None

        # stuck-but-not-pressing fallback
        mag_history.append((now, raw_mag))
        while mag_history and now - mag_history[0][0] > STALE_WINDOW_SECONDS:
            mag_history.popleft()
        if (len(mag_history) > 100 and abs(fn) < STALE_MAX_FORCE_N and
                mag_history[0][0] <= now - STALE_WINDOW_SECONDS + 1.0 and
                np.std([m for _, m in mag_history]) < STALE_FLATNESS_STD):
            current_baseline = (STALE_DRIFT_ALPHA * raw_avg +
                                (1 - STALE_DRIFT_ALPHA) * current_baseline)

        data_queue.put((filtered_delta.copy(), fn, sx, sy, source.truth))


# ============================================================================
# WHERE: IDW classification (unchanged from the normal-force display)
# ============================================================================
def classify(delta, threshold=NO_TOUCH_THRESHOLD):
    mag = np.linalg.norm(delta)
    if mag < threshold or not cells:
        return None, mag
    scale = axis_weight / axis_std
    sd = delta * scale
    cand = sorted((np.linalg.norm(sd - vec * scale), pos) for pos, vec in cells.items())
    top = cand[:min(3, len(cand))]
    if top[0][0] < 1e-5:
        return (float(top[0][1][0]), float(top[0][1][1])), mag
    w = [1.0 / (d + 1e-6) for d, _ in top]
    row = sum(p[0] * wi for (_, p), wi in zip(top, w)) / sum(w)
    col = sum(p[1] * wi for (_, p), wi in zip(top, w)) / sum(w)
    return (row, col), mag


# ============================================================================
# SPATIAL SPREAD (convolution kernels)
# ============================================================================
def kernel(rows, cols, center):
    """Gaussian of a point load at center (row, col), in cell units."""
    return np.exp(-((rows - center[0]) ** 2 + (cols - center[1]) ** 2) / (2 * GLOW_SIGMA ** 2))


def shear_coverage(cell_r, cell_c, ras_x, ras_y):
    """Calibrated shear cells (mask) convolved with a Gaussian -> 0..1 confidence,
    sampled at the heatmap cell centres and on the raster."""
    mask = np.zeros(ras_x.shape)
    for px, py in SHEAR_POINTS_MM:
        mask[(np.abs(ras_x - px) <= SHEAR_CELL_MM[0] / 2) &
             (np.abs(ras_y - py) <= SHEAR_CELL_MM[1] / 2)] = 1.0
    cov = gaussian_filter(mask, COVERAGE_BLUR_MM / RASTER_MM, mode="nearest")
    cw, ch = PHYSICAL_WIDTH / GRID_COLS, PHYSICAL_HEIGHT / GRID_ROWS
    ix = np.clip(((cell_c + 0.5) * cw / RASTER_MM).astype(int), 0, cov.shape[1] - 1)
    iy = np.clip(((cell_r + 0.5) * ch / RASTER_MM).astype(int), 0, cov.shape[0] - 1)
    return np.clip(cov[iy, ix], 0, 1), np.clip(cov, 0, 1)


def nice_ceil(x, step):
    return max(step, np.ceil(x / step) * step)


# ============================================================================
# DASHBOARD
# ============================================================================
def build_dashboard(replay=False):
    heat_vmax = HEAT_VMAX_N or nice_ceil(info.get("normal_p99_N", 4.0) * 1.2, 0.5)
    shear_full = SHEAR_FULL_N or nice_ceil(info.get("shear_abs_p99_N", 1.2) * 1.1, 0.25)
    deadband = SHEAR_DEADBAND_N if SHEAR_DEADBAND_N is not None else info.get("shear_deadband_N", 0.1)
    M = screen_matrix()
    frame = info.get("shear_frame", {})

    W, H = PHYSICAL_WIDTH, PHYSICAL_HEIGHT
    cw, ch = W / GRID_COLS, H / GRID_ROWS
    cell_r, cell_c = np.meshgrid(np.arange(GRID_ROWS), np.arange(GRID_COLS), indexing="ij")
    ras_x, ras_y = np.meshgrid((np.arange(int(W / RASTER_MM)) + 0.5) * RASTER_MM,
                               (np.arange(int(H / RASTER_MM)) + 0.5) * RASTER_MM)
    ras_r, ras_c = ras_y / ch - 0.5, ras_x / cw - 0.5          # raster in cell units
    coverage, coverage_ras = shear_coverage(cell_r, cell_c, ras_x, ras_y)
    stroke = [patheffects.withStroke(linewidth=3, foreground=BG)]
    cmap = plt.get_cmap("inferno")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": EDGE,
                         "text.color": TXT, "xtick.color": DIM, "ytick.color": DIM})
    fig = plt.figure(figsize=(16, 8.2), facecolor=BG)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.36, 1], wspace=0.09,
                              left=0.045, right=0.985, top=0.845, bottom=0.075, figure=fig)
    right = gridspec.GridSpecFromSubplotSpec(3, 1, outer[1], height_ratios=[3.3, 1.75, 2.1], hspace=0.42)
    mid = gridspec.GridSpecFromSubplotSpec(1, 2, right[1], width_ratios=[1, 1.9], wspace=0.08)

    ax_map = fig.add_subplot(outer[0])
    ax_map.set_anchor("N")
    # colour bar + status sit under the map, in the map's own coordinates (core matplotlib only)
    ax_cb = ax_map.inset_axes([0.0, -0.20, 1.0, 0.045])
    ax_status = ax_map.inset_axes([0.0, -0.58, 1.0, 0.22])
    ax_cells = fig.add_subplot(right[0])
    ax_comp = fig.add_subplot(mid[0])
    ax_num = fig.add_subplot(mid[1])
    ax_time = fig.add_subplot(right[2])
    for ax in (ax_map, ax_cells, ax_comp, ax_num, ax_time):
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_color(EDGE)

    # ---- header
    fx_deg = frame.get("x", {}).get("ft_angle_deg", float("nan"))
    fy_deg = frame.get("y", {}).get("ft_angle_deg", float("nan"))
    gx, gy = glyph(*M[:, 0]), glyph(*M[:, 1])
    fig.text(0.045, 0.945, "TACTILE SKIN  \u00b7  normal force + shear (x, y)", fontsize=16,
             fontweight="bold", color=TXT)
    fig.text(0.045, 0.908, f"robot +X {gx}  +Y {gy} on screen   \u00b7   on the F/T: +X {fx_deg:+.0f}\u00b0, "
                           f"+Y {fy_deg:+.0f}\u00b0   \u00b7   deadband {deadband:.2f} N   \u00b7   "
                           f"{'REPLAY (dotted = F/T measured)' if replay else 'LIVE'}   \u00b7   "
                           "r = re-baseline", fontsize=9.5, color=DIM)

    # ---- heatmap
    img = ax_map.imshow(np.zeros(ras_x.shape), cmap=cmap, vmin=0, vmax=heat_vmax, origin="upper",
                        extent=[0, W, H, 0], interpolation="bilinear", aspect="equal")
    shade = np.zeros(ras_x.shape + (4,))
    shade[..., :3] = 0.06
    shade[..., 3] = 0.55 * (1 - coverage_ras)                     # dims uncalibrated shear area
    ax_map.imshow(shade, extent=[0, W, H, 0], origin="upper", aspect="equal", zorder=2)
    for c in range(1, GRID_COLS):
        ax_map.axvline(c * cw, color="white", lw=0.7, alpha=0.13, zorder=3)
    for r in range(1, GRID_ROWS):
        ax_map.axhline(r * ch, color="white", lw=0.7, alpha=0.13, zorder=3)
    sw, sh = SHEAR_CELL_MM
    edges = set()
    for px, py in SHEAR_POINTS_MM:
        x0, x1, y0, y1 = px - sw / 2, px + sw / 2, py - sh / 2, py + sh / 2
        for a, b in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
            edges.add(tuple(sorted((tuple(np.round(a, 3)), tuple(np.round(b, 3))))))
    ax_map.add_collection(LineCollection(sorted(edges), colors=C_GRID, linewidths=1.0,
                                         linestyles=(0, (4, 3)), alpha=0.5, zorder=4))
    for k, (px, py) in enumerate(SHEAR_POINTS_MM):
        ax_map.plot(px, py, marker="D", ms=5, mfc="none", mec=C_GRID, mew=1.0, alpha=0.75, zorder=5)
        ax_map.text(px + 0.6, py - 0.6, f"P{k + 1}", fontsize=7, color=C_GRID, alpha=0.65, zorder=5)
    centers_x, centers_y = (cell_c + 0.5) * cw, (cell_r + 0.5) * ch
    q_map = ax_map.quiver(centers_x.ravel(), centers_y.ravel(), np.zeros(cell_r.size),
                          np.zeros(cell_r.size), angles="xy", scale_units="xy", scale=1,
                          width=0.0055, headwidth=3.6, headlength=4.2, headaxislength=3.8,
                          pivot="middle", minlength=0, zorder=7)
    ring = Circle((0, 0), 1.3, fill=False, ec="white", lw=1.6, alpha=0.0, zorder=8)
    ax_map.add_patch(ring)
    ax_map.set_xlim(0, W)
    ax_map.set_ylim(H, 0)
    ax_map.set_xlabel("Width (mm)", color=DIM, fontsize=9)
    ax_map.set_ylabel("Height (mm)", color=DIM, fontsize=9)
    ax_map.tick_params(labelsize=8)
    ax_map.set_title("Pad   — normal 3×6 grid     - - shear 2×4 grid     ◇ shear calibration point",
                     loc="left", fontsize=9, color=DIM, pad=6)

    cb = fig.colorbar(img, cax=ax_cb, orientation="horizontal")
    cb.set_label("Normal force (N)", color=DIM, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=DIM)
    cb.outline.set_edgecolor(EDGE)

    ax_status.axis("off")
    st_touch = ax_status.text(0.0, 0.70, "", fontsize=13, fontweight="bold", color=TXT, va="center")
    st_cov = ax_status.text(1.0, 0.70, "", fontsize=10, color=DIM, va="center", ha="right")
    st_norm = ax_status.text(0.0, 0.18, "", fontsize=12, color=C_NORMAL, va="center")
    st_shear = ax_status.text(0.27, 0.18, "", fontsize=12, color=C_SHEAR, va="center")
    st_diag = ax_status.text(0.0, -0.32, "", fontsize=8.5, color=DIM, va="center")

    # ---- cell readout (top right)
    ax_cells.set_xlim(0, GRID_COLS)
    ax_cells.set_ylim(GRID_ROWS, 0)
    ax_cells.set_xticks(np.arange(GRID_COLS) + 0.5)
    ax_cells.set_xticklabels([f"c{c}" for c in range(GRID_COLS)], fontsize=8)
    ax_cells.set_yticks(np.arange(GRID_ROWS) + 0.5)
    ax_cells.set_yticklabels([f"r{r}" for r in range(GRID_ROWS)], fontsize=8)
    ax_cells.tick_params(length=0)
    ax_cells.set_title("CELL READOUT   normal (N)  ·  shear arrow + |shear| (N)",
                       loc="left", fontsize=10, color=TXT, pad=7)
    tiles, t_norm, t_shear = {}, {}, {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            tile = FancyBboxPatch((c + 0.05, r + 0.06), 0.9, 0.88,
                                  boxstyle="round,pad=0,rounding_size=0.06",
                                  fc=PANEL, ec=EDGE, lw=1.0, zorder=1)
            ax_cells.add_patch(tile)
            tiles[r, c] = tile
            t_norm[r, c] = ax_cells.text(c + 0.5, r + 0.25, "", ha="center", va="center", fontsize=12,
                                         fontweight="bold", color=TXT, path_effects=stroke, zorder=3)
            t_shear[r, c] = ax_cells.text(c + 0.5, r + 0.865, "", ha="center", va="center", fontsize=8.5,
                                          color=C_SHEAR, path_effects=stroke, zorder=3)
    q_cells = ax_cells.quiver(cell_c.ravel() + 0.5, cell_r.ravel() + 0.575, np.zeros(cell_r.size),
                              np.zeros(cell_r.size), angles="xy", scale_units="xy", scale=1,
                              width=0.010, headwidth=3.0, headlength=3.4, headaxislength=3.0,
                              pivot="middle", minlength=0, zorder=4)
    foot = ax_cells.text(0, GRID_ROWS + 0.32, "", fontsize=8, color=DIM, va="center",
                         transform=ax_cells.transData, clip_on=False)

    # ---- shear compass (direction + size) and numbers
    ax_comp.set_xlim(-1.42, 1.42)
    ax_comp.set_ylim(1.42, -1.42)                     # y down, like the pad
    ax_comp.set_aspect("equal")
    ax_comp.set_xticks([])
    ax_comp.set_yticks([])
    ax_comp.add_patch(Circle((0, 0), min(deadband / shear_full, 1.0), color="white", alpha=0.06, lw=0))
    for rad, a in ((1.0, 0.55), (0.5, 0.3)):
        ax_comp.add_patch(Circle((0, 0), rad, fill=False, ec=DIM, lw=0.8, alpha=a))
    ax_comp.plot([-1, 1], [0, 0], color=EDGE, lw=0.8)
    ax_comp.plot([0, 0], [-1, 1], color=EDGE, lw=0.8)
    for k, (name, col) in enumerate((("X", C_SX), ("Y", C_SY))):
        e = M[:, k]
        ax_comp.text(*(1.2 * e), f"+{name}", color=col, fontsize=8, ha="center", va="center")
        ax_comp.text(*(-1.2 * e), f"-{name}", color=DIM, fontsize=8, ha="center", va="center")
    q_comp = ax_comp.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1,
                            color=C_SHEAR, width=0.03, headwidth=3.2, headlength=3.6,
                            headaxislength=3.2, pivot="tail", minlength=0, zorder=5)
    ax_comp.set_title("SHEAR", loc="left", fontsize=10, color=TXT, pad=6)

    ax_num.axis("off")
    n_mag = ax_num.text(0.06, 0.80, "", fontsize=17, fontweight="bold", color=C_SHEAR, va="center")
    n_x = ax_num.text(0.06, 0.48, "", fontsize=11.5, color=C_SX, va="center", family="DejaVu Sans Mono")
    n_y = ax_num.text(0.06, 0.26, "", fontsize=11.5, color=C_SY, va="center", family="DejaVu Sans Mono")
    ax_num.text(0.06, 0.06, f"full circle = {shear_full:.2f} N   \u00b7   inner disc = deadband",
                fontsize=8, color=DIM, va="center")

    # ---- force vs time
    hist = deque()
    ln_fn, = ax_time.plot([], [], color=C_NORMAL, lw=2.0, label="normal")
    ln_sx, = ax_time.plot([], [], color=C_SX, lw=2.0, label="shear x")
    ln_sy, = ax_time.plot([], [], color=C_SY, lw=2.0, label="shear y")
    ln_fn_t, = ax_time.plot([], [], color=C_NORMAL, lw=1.0, ls=":", alpha=0.8)
    ln_sx_t, = ax_time.plot([], [], color=C_SX, lw=1.0, ls=":", alpha=0.8)
    ln_sy_t, = ax_time.plot([], [], color=C_SY, lw=1.0, ls=":", alpha=0.8)
    ax_time.axhline(0, color=DIM, lw=0.8)
    ax_time.set_xlim(-HISTORY_SECONDS, 0)
    ax_time.grid(True, color=EDGE, ls="--", alpha=0.6)
    ax_time.set_xlabel("seconds ago", color=DIM, fontsize=9)
    ax_time.set_ylabel("Force (N)", color=DIM, fontsize=9)
    ax_time.tick_params(labelsize=8)
    ax_time.set_title("FORCE vs TIME" + ("   (dotted = F/T)" if replay else ""), loc="left",
                      fontsize=10, color=TXT, pad=6)
    ax_time.legend(loc="upper left", fontsize=8, frameon=False, ncol=4, labelcolor=TXT,
                   handlelength=1.6, columnspacing=1.2)

    def on_key(event):
        if event.key == "r":
            print("[manual re-baseline] hands off the sensor...")
            manual_rebaseline_requested.set()
    fig.canvas.mpl_connect("key_press_event", on_key)

    state = {"latest": None, "touching": False}

    def update(_frame=None):
        while not data_queue.empty():
            state["latest"] = data_queue.get()
        if state["latest"] is None:
            return []
        delta, fn, sx, sy, truth = state["latest"]
        was = state["touching"]
        mag = float(np.linalg.norm(delta))
        by_force = fn >= (TOUCH_OFF_N if was else TOUCH_ON_N)
        by_counts = mag >= NO_TOUCH_THRESHOLD * (TOUCH_OFF_FRACTION if was else 1.0)
        touching = state["touching"] = bool(by_force or by_counts)
        where = classify(delta, 0.0)[0] if touching else None     # IDW only gives WHERE
        touching = touching and where is not None
        fn_d = max(fn, 0.0) if touching else 0.0
        st_diag.set_text(f"sensor change {mag:,.0f} counts (touch ≥ {NO_TOUCH_THRESHOLD})   ·   "
                         f"model normal {fn:+.2f} N (touch ≥ {TOUCH_ON_N:.2f} N)")
        if not (touching and np.hypot(sx, sy) >= deadband):
            sx, sy = 0.0, 0.0
        s_d = float(np.hypot(sx, sy))
        su, sv = M @ np.array([sx, sy])                       # shear on screen (plot coords)

        w_cells = kernel(cell_r, cell_c, where) if touching else np.zeros(cell_r.shape)
        fn_cells, s_cells = fn_d * w_cells, s_d * w_cells     # |shear| per cell
        img.set_data(fn_d * kernel(ras_r, ras_c, where) if touching else np.zeros(ras_x.shape))

        # arrows: direction = shear direction, length ~ |shear in that cell|, opacity ~ coverage
        unit = np.array([su, sv]) / s_d if s_d > 0 else np.zeros(2)
        frac = np.clip(s_cells / shear_full, 0, 1).ravel()
        hide = frac < MIN_ARROW_FRAC
        L = 0.85 * min(cw, ch)
        q_map.set_UVC(np.ma.masked_where(hide, frac * unit[0] * L),
                      np.ma.masked_where(hide, frac * unit[1] * L))
        rgba = np.tile(np.array([0.49, 0.98, 1.0, 1.0]), (cell_r.size, 1))
        rgba[:, 3] = 0.25 + 0.75 * coverage.ravel()
        q_map.set_facecolor(rgba)
        if touching:
            ring.center = ((where[1] + 0.5) * cw, (where[0] + 0.5) * ch)
            ring.set_alpha(0.9)
        else:
            ring.set_alpha(0.0)

        # cell readout
        hot = tuple(np.unravel_index(np.argmax(w_cells), w_cells.shape)) if touching else None
        for (r, c), tile in tiles.items():
            v = fn_cells[r, c]
            n = np.clip(v / heat_vmax, 0, 1)
            col = np.array(cmap(0.15 + 0.85 * n)) if v >= 0.01 else np.array([0.086, 0.094, 0.133, 1])
            col[3] = 0.2 + 0.7 * n if v >= 0.01 else 1.0
            tile.set_facecolor(col)
            tile.set_edgecolor("white" if (r, c) == hot else EDGE)
            tile.set_linewidth(1.8 if (r, c) == hot else 1.0)
            t_norm[r, c].set_text(f"{v:.2f}")
            t_norm[r, c].set_color(TXT if v >= 0.01 else DIM)
            sc = s_cells[r, c]
            extrap = coverage[r, c] < COVERAGE_FADE_BELOW
            if sc >= MIN_ARROW_FRAC * shear_full:
                t_shear[r, c].set_text(f"{'~' if extrap else ''}{sc:.2f}")
                t_shear[r, c].set_alpha(0.5 if extrap else 1.0)
            else:
                t_shear[r, c].set_text("–")
                t_shear[r, c].set_alpha(0.35)
        Lc = 0.40                                             # same scale both ways: true direction
        q_cells.set_UVC(np.ma.masked_where(hide, frac * unit[0] * Lc),
                        np.ma.masked_where(hide, frac * unit[1] * Lc))
        rgba_c = np.tile(np.array([0.13, 0.83, 0.93, 1.0]), (cell_r.size, 1))
        rgba_c[:, 3] = np.where(coverage.ravel() < COVERAGE_FADE_BELOW, 0.45, 1.0)
        q_cells.set_facecolor(rgba_c)
        foot.set_text("~ faded = outside the calibrated shear cells (extrapolated)"
                      if (coverage < COVERAGE_FADE_BELOW).any() else
                      "arrow = shear direction, length \u221d shear in that cell")

        # compass + numbers + status
        f_tot = min(s_d / shear_full, 1.0)
        q_comp.set_UVC([f_tot * unit[0]], [f_tot * unit[1]])
        q_comp.set_alpha(1.0 if s_d > 0 else 0.0)
        g = glyph(su, sv)
        n_mag.set_text(f"{s_d:.2f} N  {g}" if s_d else "no shear")
        n_x.set_text(f"x {sx:+6.2f} N  (robot X)")
        n_y.set_text(f"y {sy:+6.2f} N  (robot Y)")
        if touching:
            cov_here = float((w_cells * coverage).sum() / w_cells.sum())
            st_touch.set_text(f"● TOUCH   row {where[0]:.2f}  ·  col {where[1]:.2f}")
            st_touch.set_color(TXT)
            st_cov.set_text(f"shear calibration coverage {cov_here * 100:.0f}%")
        else:
            st_touch.set_text("○ NO TOUCH")
            st_touch.set_color(DIM)
            st_cov.set_text("")
        st_norm.set_text(f"Normal  {fn_d:.2f} N")
        st_shear.set_text(f"Shear  {s_d:.2f} N {g}   (x {sx:+.2f} · y {sy:+.2f})"
                          if s_d else "Shear  0.00 N")

        # history
        now = time.time()
        tr = truth if truth is not None else (np.nan, np.nan, np.nan)
        hist.append((now, fn_d, sx, sy, tr[0], tr[1], tr[2]))
        while hist and now - hist[0][0] > HISTORY_SECONDS:
            hist.popleft()
        h = np.array(hist)
        x = h[:, 0] - now
        ln_fn.set_data(x, h[:, 1])
        ln_sx.set_data(x, h[:, 2])
        ln_sy.set_data(x, h[:, 3])
        if replay:
            ln_fn_t.set_data(x, h[:, 4])
            ln_sx_t.set_data(x, h[:, 5])
            ln_sy_t.set_data(x, h[:, 6])
        vals = h[:, 1:][np.isfinite(h[:, 1:])]
        ax_time.set_ylim(min(-0.5, vals.min() - 0.2), max(1.0, vals.max()) * 1.3 + 0.2)   # room for legend
        return []

    return fig, update


# ============================================================================
# MAIN
# ============================================================================
def setup(model_path=MODEL_FILENAME, calib_path=CALIBRATION_FILE):
    global model, info
    print("Loading combined model...")
    model, info = load_shear_model(model_path)
    screen_matrix()                                      # check the screen settings early
    fr = info["shear_frame"]
    for k in ("x", "y"):
        if fr[k]["slides"]:
            print(f"  robot +{k.upper()} = F/T {fr[k]['ft_angle_deg']:+.1f} deg "
                  f"({fr[k]['slides']} slides in training)")
        else:
            print(f"  [!] no {k}-slides were in the training logs: shear_{k} will stay near 0")
    print(f"  shear deadband {info.get('shear_deadband_N', 0):.2f} N; on screen robot +X = "
          f"{ROBOT_X_ON_SCREEN}, +Y = {ROBOT_Y_ON_SCREEN}")
    try:
        load_calibration(calib_path)
    except FileNotFoundError:
        sys.exit(f"[!] {calib_path} not found (needed for touch location).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", default=USB_PORT, help="ESP32 serial port")
    ap.add_argument("--replay", metavar="CSV", help="play a shear_log.py recording instead of the sensor")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (1 = real time)")
    ap.add_argument("--start", type=float, default=0.0, help="replay: start at this t_s (s)")
    args = ap.parse_args()

    setup()
    if args.replay:
        source = ReplaySource(args.replay, args.speed, args.start)
        baseline = capture_baseline(source, prompt=False)    # first rows of the log are at rest
        source.start_playback()
    else:
        source = SerialSource(args.port)
        baseline = capture_baseline(source, prompt=True)

    threading.Thread(target=sensor_thread, args=(source, baseline), daemon=True).start()
    fig, update = build_dashboard(replay=bool(args.replay))
    ani = animation.FuncAnimation(fig, update, interval=FRAME_MS, blit=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        del ani
        source.close()


if __name__ == "__main__":
    main()
