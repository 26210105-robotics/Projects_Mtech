"""
Merged script: live IDW touch-location classification
+ MLPRegressor force prediction (from train_force_model.py).

Division of labor (each model does the job it was actually built/trained for):
    - IDW classification (calibration.json) -> WHERE the touch is (row, col),
      and its |delta| magnitude is used ONLY as the touch/no-touch gate
      (NO_TOUCH_THRESHOLD was tuned against this exact magnitude, not Newtons).
    - MLPRegressor (tactile_force_mlp_model.joblib) -> HOW HARD the touch is,
      in Newtons. This replaces the old "|delta| magnitude" as the force
      value driving heatmap intensity and the line graph.
"""

import serial
import json
import os
import threading
import queue
import sys
import time
from collections import deque
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec

# Needed so joblib can unpickle the saved model (it references this class).
from force_model_wrapper import ScaledMLPRegressor  # noqa: F401

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# HARDWARE / CONNECTION SETTINGS
# Change these to match your actual setup.
# ============================================================================
USB_PORT = "/dev/ttyUSB0"     # Serial port of the microcontroller (e.g. COM3 on Windows)
BAUD_RATE = 460800            # Must match the baud rate set on the microcontroller
NUM_SAMPLES = 2000            # Number of samples averaged when capturing a fresh baseline

BASELINE_FILE = os.path.join(SCRIPT_DIR, "baseline.json")
CALIBRATION_FILE = os.path.join(SCRIPT_DIR, "calibration_normal_force.json")
MODEL_FILENAME = os.path.join(SCRIPT_DIR, "tactile_force_mlp_model.joblib")

# Order the force model's input features must be in. Must exactly match the
# order used when the model was trained, or predictions will be silently wrong.
FEATURE_ORDER = ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]

# Cap on how often the force model is asked to predict (seconds between calls).
# 1/30 = ~30Hz. Lowering this (smaller number = faster) increases CPU load;
# raising it makes the force reading feel laggier.
RF_PREDICT_INTERVAL_S = 1.0 / 30.0

# ============================================================================
# NOISE FILTERING / TOUCH DETECTION
# These control how "twitchy" vs. "smooth" the touch detection feels.
# ============================================================================
WINDOW = 15                 # Moving-average window size (samples). Bigger = smoother but slower to react.
EMA_ALPHA = 0.9              # Exponential smoothing factor on delta (0-1). Higher = trusts new data more, less lag.
NO_TOUCH_THRESHOLD = 800     # |delta| magnitude below this = "no touch". Raise if idle noise triggers false touches.
GLOW_SIGMA = 1.2             # Spread (in grid cells) of the heatmap glow around a detected touch point.

# ============================================================================
# ADAPTIVE BASELINE (auto re-zeroing while sensor is at rest)
# ============================================================================
REST_MAGNITUDE_LIMIT = NO_TOUCH_THRESHOLD * 0.5   # Below this magnitude counts as "resting" for baseline drift.
REST_HOLD_SECONDS = 1.0                            # Must be at rest this long before the baseline nudges toward it.
BASELINE_DRIFT_ALPHA = 2                         # How much of the rest reading is blended in per adjustment.

# ============================================================================
# STALE-DRIFT FALLBACK
# Detects a sensor that has been flat/unchanging for a while (e.g. stuck
# under constant light pressure) and slowly re-baselines around it anyway.
# ============================================================================
STALE_WINDOW_SECONDS = 5     # How far back to look when checking for flatness.
STALE_FLATNESS_STD = 40.0    # Std-dev below this over the window counts as "flat/stale".
STALE_DRIFT_ALPHA = 0.1    # Blend rate for the stale-drift correction (slower than normal rest drift).

# ============================================================================
# DISPLAY / PLOT LAYOUT
# ============================================================================
PHYSICAL_WIDTH = 30.0    # Real-world sensor width in mm, used to scale the heatmap axes.
PHYSICAL_HEIGHT = 14.0   # Real-world sensor height in mm.
HISTORY_LEN = 30         # Number of past frames shown in the force-over-time line plot.

# --- Globals (populated at runtime) ---
data_queue = queue.Queue()
cells = {}
GRID_ROWS = 0
GRID_COLS = 0
axis_std = np.ones(7)
axis_weight = np.ones(7)

current_baseline = np.zeros(7)
manual_rebaseline_requested = threading.Event()
rf_model = None


def load_rf_model(path: str):
    """Load the trained force-prediction model and sanity-check its feature order."""
    bundle = joblib.load(path)

    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        saved_order = bundle.get("feature_order")
        if saved_order is not None and saved_order != FEATURE_ORDER:
            raise ValueError(
                f"Feature order mismatch! Model was trained with {saved_order}, "
                f"but this script expects {FEATURE_ORDER}."
            )
        return model
    else:
        print(
            "WARNING: loaded a bare model object with no stored feature_order.",
            file=sys.stderr,
        )
        return bundle


def capture_baseline(ser):
    """
    One-time setup step: average NUM_SAMPLES readings while the sensor is
    untouched, and save that as the "zero" point future deltas are measured
    against. Runs automatically if baseline.json doesn't exist yet.
    """
    print(f"Listening on USB port {USB_PORT}...")
    print("Make sure sensors/magnets are in the resting 'no touch' position.")
    input("Press Enter to start baseline capture...")

    ser.reset_input_buffer()
    readings = []
    while len(readings) < NUM_SAMPLES:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
        except Exception:
            continue

        if not line:
            continue

        try:
            parts = line.split(",")
            s1x, s1y, s1z, s2x, s2y, s2z = map(float, parts[:6])
            force = float(parts[6])
        except ValueError:
            continue

        if -9999 in (s1x, s1y, s1z, s2x, s2y, s2z):
            continue

        readings.append((s1x, s1y, s1z, s2x, s2y, s2z, force))
        if len(readings) % 500 == 0:
            print(f"  {len(readings)}/{NUM_SAMPLES} collected...")

    n = len(readings)
    avg = [sum(r[i] for r in readings) / n for i in range(7)]

    baseline = {
        "sensor1": {"x": avg[0], "y": avg[1], "z": avg[2], "force": avg[6]},
        "sensor2": {"x": avg[3], "y": avg[4], "z": avg[5]},
    }

    with open(BASELINE_FILE, "w") as f:
        json.dump(baseline, f, indent=2)

    print(f"\nBaseline saved to {BASELINE_FILE}:")
    print(json.dumps(baseline, indent=2))
    return baseline


def serial_listener(ser, b1, b2):
    """
    Runs on a background thread. Reads raw serial lines, smooths them, and
    pushes (filtered_delta, predicted_force) pairs into data_queue for the
    plotting thread to consume. Also handles baseline drift/rebaselining.
    """
    global current_baseline

    current_baseline = np.array([b1["x"], b1["y"], b1["z"], b2["x"], b2["y"], b2["z"], b1.get("force", 0.0)])

    buf = deque(maxlen=WINDOW)
    filtered_delta = None
    rest_since = None
    mag_history = deque(maxlen=50000)

    last_rf_predict_time = 0.0
    raw_force = 0.0

    while True:
        try:
            data = ser.readline().decode('utf-8', errors='ignore').strip()
            if not data:
                continue
            parts = data.split(",")
            vals = tuple(float(v) for v in parts[:6]) + (float(parts[6]),)
        except Exception:
            continue

        if -9999 in vals:
            continue

        buf.append(vals)
        if len(buf) < WINDOW:
            continue

        # --- Smoothing: moving average, then EMA on top ---
        avg = [sum(v[i] for v in buf) / len(buf) for i in range(7)]
        raw_avg = np.array(avg)
        raw_delta = raw_avg - current_baseline

        if filtered_delta is None:
            filtered_delta = raw_delta
        else:
            filtered_delta = EMA_ALPHA * raw_delta + (1 - EMA_ALPHA) * filtered_delta

        # --- Force prediction (rate-limited to RF_PREDICT_INTERVAL_S) ---
        now_rf = time.time()
        if now_rf - last_rf_predict_time >= RF_PREDICT_INTERVAL_S:
            last_rf_predict_time = now_rf
            raw_force = float(rf_model.predict(raw_delta[:6].reshape(1, -1))[0])

        # --- Manual rebaseline (triggered by pressing 'r' in the plot window) ---
        if manual_rebaseline_requested.is_set():
            current_baseline = raw_avg.copy()
            filtered_delta = np.zeros(7)
            rest_since = None
            mag_history.clear()
            manual_rebaseline_requested.clear()
            data_queue.put((filtered_delta.copy(), raw_force))
            continue

        # --- Adaptive rest-baseline drift ---
        raw_mag = np.linalg.norm(raw_delta)
        now = time.time()
        if raw_mag < REST_MAGNITUDE_LIMIT:
            if rest_since is None:
                rest_since = now
            elif now - rest_since >= REST_HOLD_SECONDS:
                current_baseline = (BASELINE_DRIFT_ALPHA * raw_avg +
                                     (1 - BASELINE_DRIFT_ALPHA) * current_baseline)
        else:
            rest_since = None

        # --- Stale-drift fallback: re-baseline if readings are flat but not "resting" ---
        mag_history.append((now, raw_mag))
        while mag_history and now - mag_history[0][0] > STALE_WINDOW_SECONDS:
            mag_history.popleft()

        if (len(mag_history) > 100 and
                mag_history[0][0] <= now - STALE_WINDOW_SECONDS + 1.0):
            recent_mags = np.array([m for _, m in mag_history])
            flatness = np.std(recent_mags)
            if flatness < STALE_FLATNESS_STD:
                current_baseline = (STALE_DRIFT_ALPHA * raw_avg +
                                     (1 - STALE_DRIFT_ALPHA) * current_baseline)

        data_queue.put((filtered_delta.copy(), raw_force))


def classify(delta):
    """
    Weighted k-nearest-neighbor (IDW) lookup: finds which calibrated grid
    cell the current delta vector most closely matches, using per-axis
    standardization/weighting. Returns (row, col) or None if below the
    touch threshold.
    """
    mag = np.linalg.norm(delta)
    if mag < NO_TOUCH_THRESHOLD or not cells:
        return None, mag

    scale = axis_weight / axis_std
    scaled_delta = delta * scale

    candidates = []
    for pos, vec in cells.items():
        scaled_vec = vec * scale
        dist = np.linalg.norm(scaled_delta - scaled_vec)
        candidates.append((dist, pos))

    candidates.sort(key=lambda x: x[0])
    k = min(3, len(candidates))
    top_k = candidates[:k]

    if top_k[0][0] < 1e-5:
        return (float(top_k[0][1][0]), float(top_k[0][1][1])), mag

    weights = [1.0 / (c[0] + 1e-6) for c in top_k]
    total_weight = sum(weights)

    avg_row = sum(top_k[i][1][0] * weights[i] for i in range(k)) / total_weight
    avg_col = sum(top_k[i][1][1] * weights[i] for i in range(k)) / total_weight

    return (avg_row, avg_col), mag


def compute_force_distribution(center, peak_force):
    """
    Computes physical force values across all cells in Newtons.
    Decreases exponentially from the peak force center into surrounding cells.
    """
    rr, cc = np.meshgrid(np.arange(GRID_ROWS), np.arange(GRID_COLS), indexing="ij")
    dist2 = (rr - center[0]) ** 2 + (cc - center[1]) ** 2
    return peak_force * np.exp(-dist2 / (2 * GLOW_SIGMA ** 2))


def main():
    global cells, GRID_ROWS, GRID_COLS, rf_model

    print("Loading force model...")
    rf_model = load_rf_model(MODEL_FILENAME)

    try:
        ser = serial.Serial(USB_PORT, BAUD_RATE, timeout=1)
        ser.setDTR(False)
        ser.setRTS(False)
        time.sleep(1.5)
    except serial.SerialException as e:
        print(f"Error opening serial port {USB_PORT}: {e}")
        sys.exit(1)

    # --- PHASE 1: Load or capture baseline ---
    print("\n--- PHASE 1: LOADING BASELINE ---")
    if not os.path.exists(BASELINE_FILE):
        print(f"[!] {BASELINE_FILE} not found -- running one-time baseline capture.")
        baseline = capture_baseline(ser)
    else:
        with open(BASELINE_FILE) as f:
            baseline = json.load(f)
        print(f"Loaded existing {BASELINE_FILE}.")
    b1, b2 = baseline["sensor1"], baseline["sensor2"]

    # --- PHASE 2: Load calibration grid + per-axis stats for classify() ---
    print("\n--- PHASE 2: LIVE CLASSIFICATION ---")
    try:
        with open(CALIBRATION_FILE) as f:
            calib = json.load(f)
        GRID_ROWS, GRID_COLS = calib["grid_rows"], calib["grid_cols"]
        cells = {tuple(map(int, k.split(","))): np.array(v) for k, v in calib["cells"].items()}
        print(f"Loaded {len(cells)} calibrated cells ({GRID_ROWS}x{GRID_COLS} grid)")

        global axis_std, axis_weight
        if len(cells) >= 2:
            all_vecs = np.stack(list(cells.values()))
            axis_std = np.std(all_vecs, axis=0)
            axis_std[axis_std < 1e-6] = 1.0
            print(f"Per-axis std-dev: {np.round(axis_std, 1)}")
        else:
            print("[!] Fewer than 2 calibrated cells; skipping standardization.")

        if "cell_noise" in calib and len(calib["cell_noise"]) >= 2:
            noise_vecs = np.stack([np.array(v) for v in calib["cell_noise"].values()])
            avg_within_cell_noise = np.mean(noise_vecs, axis=0)
            avg_within_cell_noise[avg_within_cell_noise < 1e-6] = 1e-6
            snr = axis_std / avg_within_cell_noise
            axis_weight = snr / np.mean(snr)
            print(f"Per-axis confidence weight: {np.round(axis_weight, 2)}")
        else:
            print("[!] No cell_noise data in calibration.json; using equal weights.")
    except FileNotFoundError:
        print(f"\n[!] Error: {CALIBRATION_FILE} not found.")
        ser.close()
        sys.exit(1)

    t = threading.Thread(target=serial_listener, args=(ser, b1, b2), daemon=True)
    t.start()

    # ========================================================================
    # PLOT SETUP (Dark Dashboard Theme)
    # ========================================================================
    plt.style.use('dark_background')

    fig = plt.figure(figsize=(15, 6), facecolor='#0F111A')
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2], figure=fig)

    def on_key(event):
        # Press 'r' anytime to force an immediate rebaseline (hands off sensor).
        if event.key == "r":
            print("[manual re-baseline requested] hands off the sensor for a moment...")
            manual_rebaseline_requested.set()

    fig.canvas.mpl_connect("key_press_event", on_key)

    ax_heatmap = fig.add_subplot(gs[0, 0])
    ax_line = fig.add_subplot(gs[0, 1])

    for ax in [ax_heatmap, ax_line]:
        ax.set_facecolor('#161822')
        ax.tick_params(colors='#C5C8C6', labelsize=10)
        for spine in ax.spines.values():
            spine.set_color('#2B2D3A')
            spine.set_linewidth(1.0)

    img = ax_heatmap.imshow(
        np.zeros((GRID_ROWS, GRID_COLS)),
        cmap="inferno",
        vmin=0,
        vmax=1,
        origin="upper",
        aspect="auto",
        extent=[0, PHYSICAL_WIDTH, PHYSICAL_HEIGHT, 0]
    )

    ax_heatmap.set_title("Tactile Skin — Live Touch Location & Force\n(press 'r' to force re-baseline)", color="#FFFFFF", pad=12)
    ax_heatmap.set_xlabel("Width (mm)", color="#C5C8C6")
    ax_heatmap.set_ylabel("Height (mm)", color="#C5C8C6")

    # Grid overlay lines matching physical sensor bounds
    cell_w = PHYSICAL_WIDTH / GRID_COLS
    cell_h = PHYSICAL_HEIGHT / GRID_ROWS
    for c in range(GRID_COLS + 1):
        ax_heatmap.axvline(c * cell_w, color="#00E5FF", linewidth=0.6, alpha=0.35)
    for r in range(GRID_ROWS + 1):
        ax_heatmap.axhline(r * cell_h, color="#00E5FF", linewidth=0.6, alpha=0.35)

    # Pre-create matrix of text labels inside every cell for fast animated updates
    cell_texts = []
    for r in range(GRID_ROWS):
        row_texts = []
        for c in range(GRID_COLS):
            x = (c + 0.5) * cell_w
            y = (r + 0.5) * cell_h
            txt = ax_heatmap.text(
                x, y, "",
                ha="center", va="center",
                fontsize=8, fontweight="bold",
                color="#00E5FF"
            )
            row_texts.append(txt)
        cell_texts.append(row_texts)

    cbar = fig.colorbar(img, ax=ax_heatmap, fraction=0.046, pad=0.04)
    cbar.set_label("Relative pressure", color="#C5C8C6")
    cbar.ax.yaxis.set_tick_params(color="#C5C8C6")

    status_text = ax_heatmap.text(
        0.5, -0.22, "",
        transform=ax_heatmap.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#00E5FF"
    )

    history = deque([0.0] * HISTORY_LEN, maxlen=HISTORY_LEN)
    line, = ax_line.plot(range(HISTORY_LEN), list(history), color="#FF9100", linewidth=2.0)

    ax_line.grid(True, color="#2B2D3A", linestyle="--", alpha=0.6)
    ax_line.set_title("Predicted Force Over Time (MLP model)", color="#FFFFFF", pad=12)
    ax_line.set_xlabel(f"Last {HISTORY_LEN} frames (~{HISTORY_LEN * 0.1:.0f}s)", color="#C5C8C6")
    ax_line.set_ylabel("Force (N)", color="#C5C8C6")
    ax_line.set_xlim(0, HISTORY_LEN - 1)

    def update(frame):
        """Animation callback: updates heatmap image, force graph, and per-cell force values."""
        latest = None
        while not data_queue.empty():
            latest = data_queue.get()

        if latest is not None:
            delta, force = latest
            cell, mag = classify(delta)

            display_force = force if cell is not None else 0.0

            history.append(display_force)
            line.set_ydata(list(history))
            lo = min(min(history), 0.0)
            hi = max(max(history), 0.1)
            ax_line.set_ylim(lo - 0.1, hi + 0.1)

            if cell is not None:
                # Calculate real physical force (N) per cell with distance attenuation
                force_grid = compute_force_distribution(cell, display_force)
                # Map heat intensity (normalized 0.0 to 1.0 assuming max range of ~5.0 N)
                grid = np.clip(force_grid / 5.0, 0.0, 1.0)
                status_text.set_text(
                    f"Touch at row={cell[0]:.2f}, col={cell[1]:.2f}  |  Force={display_force:.3f} N"
                )
            else:
                force_grid = np.zeros((GRID_ROWS, GRID_COLS))
                grid = np.zeros((GRID_ROWS, GRID_COLS))
                status_text.set_text(f"No touch  |  Force={display_force:.3f} N")

            img.set_data(grid)

            # Update numerical force label overlay inside each grid cell
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    f_val = force_grid[r, c]
                    if f_val >= 0.01:
                        cell_texts[r][c].set_text(f"{f_val:.2f}N")
                    else:
                        cell_texts[r][c].set_text("")

        return img, status_text, line

    ani = animation.FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)

    try:
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.show()
    finally:
        ser.close()

if __name__ == "__main__":
    main()