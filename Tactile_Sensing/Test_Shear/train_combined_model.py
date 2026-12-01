"""
train_combined_model.py
=======================
ONE model for everything the tactile pad can tell you. It reads the same 6
magnetometer deltas the live display computes (s1x, s1y, s1z, s2x, s2y, s2z)
and predicts:

    normal_N   : how hard the press is, in N                      (label: F/T Fz)
    shear_x_N  : shear along robot X, N  (+ = the probe moved +X)  (label: F/T x-y)
    shear_y_N  : shear along robot Y, N  (+ = the probe moved +Y)

Train it on ALL your shear logs at once - the y-shear runs you already have and
the new x-shear runs (fr3_shear_path.py --shear x). Runs with --shear xy work
too. The old train_shear_model.py / tactile_shear_mlp_model.joblib are not
touched; this writes tactile_combined_mlp_model.joblib.

    python3 train_combined_model.py                          # every log in shear_logs/
    python3 train_combined_model.py shear_logs/a.csv b.csv   # only these logs

WHICH WAY IS ROBOT X / Y ON THE F/T (found from the data, nothing to set)
-----------------------------------------------------------------------
The laptop CSV does not know which way the Franka slid, so the slides are found
in the F/T signal itself. Every press: +1 mm, back, -1 mm, back along one axis
(or x first, then y, with --shear xy).

  1. Each slide is a short excursion of the F/T x-y force away from the press's
     own level. The excursions point along two directions 90 deg apart on the
     F/T: one per robot axis. Their common rotation is found (4-fold angle
     average), giving two F/T directions ~90 deg apart.
  2. The one nearer F/T x is robot X, the one nearer F/T y is robot Y (your
     first calibration found robot Y on F/T +y at +81.6 deg). Set
     ROBOT_X_ON_FT = "fy" if your F/T is turned the other way.
  3. Sign: the path always slides + first. So within a press, the FIRST slide
     along an axis is the + one, and the label is signed so that it is
     positive there. This holds whatever sign convention the F/T uses and
     even if the F/T frame is mirrored.

Only an axis that has slides in the logs can be learned: if no x-runs are
found the script says so (shear_x would just be ~0).

CLEANING: identical to train_shear_model.py (MLX gap filling, spike filter,
15-sample smoothing, re-zero before every press from the hover hold, F/T
labels smoothed over ~0.1 s, stale F/T rows dropped).

Saved bundle (load with joblib; needs force_model_wrapper.py next to it):
    model          ScaledMLPRegressor, .predict(X) -> [[normal_N, shear_x_N, shear_y_N], ...]
    feature_order  ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]
    outputs        ["normal_N", "shear_x_N", "shear_y_N"]
    shear_frame    robot X / Y as unit vectors on the F/T, angles, slide counts
    plus the smoothing window, shear deadband, force ranges and test metrics.
"""

import glob
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from force_model_wrapper import ScaledMLPRegressor

# ==========================================
# CONFIG
# ==========================================
LOG_GLOB = os.path.join("shear_logs", "shear_*.csv")   # *_events.csv files are skipped
MODEL_FILENAME = "tactile_combined_mlp_model.joblib"

RAW_MLX = ["x1", "y1", "z1", "x2", "y2", "z2"]
FEATURES = ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]   # same names/order as the normal-force model
OUTPUTS = ["normal_N", "shear_x_N", "shear_y_N"]
FT_COLS = ["fx_net", "fy_net", "fz_net"]

MLX_INVALID = -9999      # ESP32: failed MLX read
MLX_EMPTY = -1           # ESP32: x,y,z all -1 = this sensor has no new sample on this line

SMOOTH_WINDOW = 15       # samples. MUST match WINDOW in the live display.
HAMPEL_WINDOW = 7        # samples for the spike filter's local median
HAMPEL_MAD_WINDOW = 201  # samples used to estimate the noise level around each point
HAMPEL_SIGMAS = 8.0      # a sample this many robust SDs from the local median is a spike

FT_MAX_AGE_MS = 25.0     # drop rows whose F/T reading is older than this (F/T runs at 200 Hz)
LABEL_SMOOTH_FT = 21     # F/T samples in the centred label smoothing (~0.1 s at 200 Hz)

BASELINE_GUARD_S = 0.5   # rest rows this close to a contact are not used for the baseline
BASELINE_WINDOW_S = 1.0  # baseline = median of the last this-many seconds of clean rest
KEEP_REST_S = 1.5        # no-contact rows kept within this of a press (approach/lift = zero-force anchor)
DOWNSAMPLE = 4           # keep every Nth row after smoothing (~870 Hz -> ~220 Hz, about the F/T rate)

N_SHEAR_POINTS = 8       # report only: press k in a log is labelled P((k-1) % 8 + 1)
MAX_PRESS_S = 60.0       # a "press" in contact longer than this is a logger problem (contact
                         # never ended: zero taken while touching or F/T drift) -> left out
KIND_LABEL = {"-": "no-slide"}   # how press kinds are printed
DISPLAY_TOUCH_COUNTS = 800       # report only: heatmap_display.py NO_TOUCH_THRESHOLD

# --- finding the slides in the F/T signal
SLIDE_MIN_N = 0.25       # a slide must push the F/T x-y force at least this far from the press level
SLIDE_REL = 0.45         # ... and at least this fraction of the press's biggest excursion
SLIDE_MIN_S = 0.08       # ... for at least this long
SLIDE_MERGE_S = 0.05     # excursions closer than this are one slide
ROBOT_X_ON_FT = "auto"   # "auto" = the slide direction nearer F/T x is robot X;
                         # "fx" / "fy" to force which F/T axis robot X is nearest to

SHEAR_ACTIVE_N = 0.25    # |shear vector| above this counts as "sliding" for the metrics
SHEAR_OVERSAMPLE = 3     # sliding rows are repeated this many times in training (slides are short)

TEST_SIZE = 0.25         # fraction of presses held out for evaluation (per slide axis)
RANDOM_STATE = 42
REFIT_ON_ALL = True      # after evaluating, refit on every press before saving

MLP_PARAMS = dict(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    alpha=1e-3,              # L2 penalty. Raise if test error is much worse than train error.
    learning_rate_init=1e-3,
    batch_size=256,
    max_iter=400,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=RANDOM_STATE,
)


# ==========================================
# HELPERS (same as train_shear_model.py)
# ==========================================
def rows_for(seconds, t):
    """How many rows span `seconds` at this block's sample rate."""
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1e-3
    return max(1, int(round(seconds / max(dt, 1e-4))))


def dilate(mask, n):
    """Grow a boolean mask by n rows on each side."""
    grown = mask.astype(float).rolling(2 * n + 1, center=True, min_periods=1).max()
    return grown.to_numpy() > 0.5


def despike(s):
    """Hampel filter: replace single-sample glitches with the local median.
    Run on real samples only (before gap filling), so repeated values don't
    shrink the noise estimate."""
    med = s.rolling(HAMPEL_WINDOW, center=True, min_periods=1).median()
    dev = (s - med).abs()
    mad = dev.rolling(HAMPEL_MAD_WINDOW, center=True, min_periods=1).median()
    spike = (dev > HAMPEL_SIGMAS * 1.4826 * mad.clip(lower=1.0)).to_numpy()
    return s.where(~spike, med), int(spike.sum())


def smooth_ft(blk):
    """F/T net forces smoothed at the F/T's own rate (rows repeat each F/T
    reading ~4x), mapped back onto the rows. NaN where the reading is stale."""
    ft = blk[FT_COLS].apply(pd.to_numeric, errors="coerce")
    age = pd.to_numeric(blk["ft_age_ms"], errors="coerce").to_numpy()
    reading = blk["ft_n"].ne(blk["ft_n"].shift()).cumsum()        # one id per F/T reading
    valid = ft.notna().all(axis=1).to_numpy()

    per_reading = ft[valid].groupby(reading[valid]).first()
    per_reading = per_reading.rolling(LABEL_SMOOTH_FT, center=True,
                                      min_periods=LABEL_SMOOTH_FT // 2 + 1).mean()
    out = per_reading.reindex(reading.to_numpy())
    out.index = blk.index
    out.columns = ["fx", "fy", "fz"]
    out[~valid | ~(age <= FT_MAX_AGE_MS)] = np.nan
    return out


def rest_baseline(values, rest, n_window):
    """Median of the last n_window clean-rest rows, held constant through each press."""
    masked = values.copy()
    masked[~rest] = np.nan
    base = masked.rolling(n_window, min_periods=max(5, n_window // 4)).median()
    base[~rest] = np.nan
    return base.ffill().bfill()


# ==========================================
# 1. LOAD + CLEAN ONE RECORDING SEGMENT (same as train_shear_model.py)
# ==========================================
def process_segment(blk, fname, stats):
    blk = blk.reset_index(drop=True)
    t = blk["t_s"].to_numpy(float)

    # --- MLX gaps: -9999 failed reads and -1,-1,-1 "no new sample" -> last good value
    mlx = blk[RAW_MLX].apply(pd.to_numeric, errors="coerce").astype(float)
    mlx = mlx.mask(mlx == MLX_INVALID)
    for cols in (RAW_MLX[:3], RAW_MLX[3:]):
        empty = (mlx[cols] == MLX_EMPTY).all(axis=1).to_numpy()
        mlx.loc[empty, cols] = np.nan
    stats["mlx_filled"] += int(mlx.isna().any(axis=1).sum())

    # --- spikes (on each sensor's real samples), then fill the gaps
    for c in RAW_MLX:
        real = mlx[c].dropna()
        cleaned, n = despike(real)
        mlx.loc[real.index, c] = cleaned
        stats["spikes"] += n
    mlx = mlx.ffill()

    # --- smoothing, same trailing window as the live display
    mlx = mlx.rolling(SMOOTH_WINDOW, min_periods=SMOOTH_WINDOW).mean()

    # --- contact / rest masks (press_id > 0 = logger saw contact)
    press_id = pd.to_numeric(blk["press_id"], errors="coerce").fillna(0).astype(int)
    contact_s = press_id > 0
    contact = contact_s.to_numpy()
    rest = ~dilate(contact_s, rows_for(BASELINE_GUARD_S, t))
    keep = dilate(contact_s, rows_for(KEEP_REST_S, t))

    # --- labels + re-zero before every press
    ft = smooth_ft(blk)
    both = pd.concat([mlx, ft], axis=1)
    delta = both - rest_baseline(both, rest, rows_for(BASELINE_WINDOW_S, t))
    stats["ft_stale"] += int(ft["fz"].isna().sum())

    # --- which press each row belongs to (approach/lift rows -> nearest press)
    pid = press_id.where(contact_s)
    ts = pd.Series(t).where(contact_s)
    gap_prev = (pd.Series(t) - ts.ffill()).fillna(np.inf)
    gap_next = (ts.bfill() - pd.Series(t)).fillna(np.inf)
    press = np.where(gap_prev <= gap_next, pid.ffill(), pid.bfill())

    out = pd.DataFrame({
        "file": fname,
        "press": press,
        "t_s": t,
        "contact": contact,
        **{f: delta[c].to_numpy() for f, c in zip(FEATURES, RAW_MLX)},
        "fx": delta["fx"].to_numpy(),
        "fy": delta["fy"].to_numpy(),
        "fz": delta["fz"].to_numpy(),
    })
    out = out[keep].iloc[::DOWNSAMPLE]
    return out.dropna(subset=FEATURES + ["fx", "fy", "fz", "press"])


def load_logs(paths):
    parts = []
    stats = dict(rows=0, mlx_filled=0, spikes=0, ft_stale=0)
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        need = ["t_s", "segment", "press_id", "ft_n", "ft_age_ms"] + RAW_MLX + FT_COLS
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns {missing} - is it a shear_log.py CSV?")
        stats["rows"] += len(df)
        fname = os.path.basename(path)
        n_press = int(pd.to_numeric(df["press_id"], errors="coerce").max() or 0)
        print(f"  {fname}: {len(df):,} rows, {n_press} presses, "
              f"{df['segment'].nunique()} segment(s), {df['t_s'].iloc[-1]:.0f} s")
        for _, seg in df.groupby("segment", sort=False):
            parts.append(process_segment(seg, fname, stats))
    data = pd.concat(parts, ignore_index=True)
    print(f"  MLX gaps filled: {stats['mlx_filled']:,} rows "
          f"({stats['mlx_filled'] / max(stats['rows'], 1) * 100:.0f}%, mostly the MLX2 -1 lines)")
    print(f"  spikes replaced: {stats['spikes']:,} samples | stale/missing F/T rows: {stats['ft_stale']:,}")
    return data


# ==========================================
# 2. FIND THE SLIDES, AND ROBOT X / Y ON THE F/T
# ==========================================
def find_slides(data):
    """Every slide = a run of rows (while pressing) where the F/T x-y force is
    well away from the press's own level. Returns one row per slide with its
    mean force vector and start time."""
    slides = []
    for g, d in data[data["contact"]].groupby("group", sort=False):
        r = d[["fx", "fy"]].to_numpy() - d[["fx", "fy"]].median().to_numpy()
        mag = np.hypot(r[:, 0], r[:, 1])
        peak = np.quantile(mag, 0.99) if len(mag) > 20 else 0.0
        if peak < SLIDE_MIN_N:
            continue
        on = mag > max(SLIDE_MIN_N, SLIDE_REL * peak)
        t = d["t_s"].to_numpy()

        # runs of `on`, merging short gaps
        runs, start = [], None
        for i in range(len(on)):
            if on[i] and start is None:
                start = i
            elif not on[i] and start is not None:
                runs.append([start, i - 1])
                start = None
        if start is not None:
            runs.append([start, len(on) - 1])
        merged = []
        for a, b in runs:
            if merged and t[a] - t[merged[-1][1]] < SLIDE_MERGE_S:
                merged[-1][1] = b
            else:
                merged.append([a, b])

        for a, b in merged:
            if t[b] - t[a] < SLIDE_MIN_S:
                continue
            v = r[a:b + 1].mean(axis=0)
            slides.append({"group": g, "file": d["file"].iloc[0], "t0": t[a],
                           "vx": v[0], "vy": v[1], "size": float(np.hypot(*v))})
    return pd.DataFrame(slides)


def find_shear_frame(slides, data):
    """Robot X and Y as signed unit vectors on the F/T, from the slides."""

    if slides.empty:
        sys.exit("No slides found in the F/T signal - were the presses sheared? "
                 f"(a slide must move the F/T x-y force > {SLIDE_MIN_N} N)")

    # 1. common rotation of the two slide directions (angles 90 deg apart -> same 4*angle)
    phi = np.arctan2(slides["vy"], slides["vx"]).to_numpy()
    w = slides["size"].to_numpy()
    z = np.sum(w * np.exp(4j * phi))
    theta = np.angle(z) / 4.0                       # -45..45 deg
    cross = float(np.abs(z) / w.sum())              # 1 = all slides exactly on two perpendicular lines
    a = np.array([np.cos(theta), np.sin(theta)])    # nearer F/T x
    b = np.array([-np.sin(theta), np.cos(theta)])   # nearer F/T y
    if ROBOT_X_ON_FT == "fy":
        a, b = b, a

    # 2. which axis each slide is on
    v = slides[["vx", "vy"]].to_numpy()
    on_x = np.abs(v @ a) >= np.abs(v @ b)
    slides = slides.assign(axis=np.where(on_x, "x", "y"),
                           proj=np.where(on_x, v @ a, v @ b))

    # 3. sign: the path slides + first, then -. In every press with slides on
    #    this axis, the force along the axis peaks one way during the first slide
    #    and the other way during the second; whichever peak comes first is +.
    #    (Peaks, not the first detected excursion: a weak + slide or a small
    #    overshoot on the way back to centre must not flip the vote.)
    contact = data[data["contact"]]
    frame = {"theta_deg": float(np.degrees(theta)), "cross_alignment": cross}
    for name, u in (("x", a), ("y", b)):
        s = slides[slides["axis"] == name].sort_values("t0")
        firsts = s.groupby("group", sort=False).first()
        votes = []
        for g in firsts.index:
            d = contact[contact["group"] == g]
            proj = (d[["fx", "fy"]].to_numpy() - d[["fx", "fy"]].median().to_numpy()) @ u
            t = d["t_s"].to_numpy()
            votes.append(1.0 if t[np.argmax(proj)] < t[np.argmin(proj)] else -1.0)
        votes = np.array(votes)
        sign = 1.0 if votes.sum() >= 0 else -1.0
        # spread of this axis's slides around its line (how straight the slides were)
        ang = np.degrees(np.arctan2(s["vy"], s["vx"]).to_numpy() - np.arctan2(u[1], u[0]))
        ang = (ang + 90) % 180 - 90
        frame[name] = {
            "ft_unit": [float(sign * u[0]), float(sign * u[1])],
            "ft_angle_deg": float(np.degrees(np.arctan2(sign * u[1], sign * u[0]))),
            "slides": int(len(s)),
            "presses": int(len(firsts)),
            "sign_votes_agree": int((votes == sign).sum()),
            "angle_spread_deg": float(np.std(ang)) if len(ang) > 1 else 0.0,
        }
    ux, uy = np.array(frame["x"]["ft_unit"]), np.array(frame["y"]["ft_unit"])
    frame["mirrored"] = bool(ux[0] * uy[1] - ux[1] * uy[0] < 0)
    return frame, slides


def press_kinds(slides, groups):
    """'x', 'y', 'xy' or '-' (no slides) for every press."""
    kinds = {}
    for g in groups:
        axes = set(slides.loc[slides["group"] == g, "axis"]) if not slides.empty else set()
        kinds[g] = "".join(sorted(axes)) or "-"
    return kinds


# ==========================================
# 3. METRICS
# ==========================================
def metrics(y_true, y_pred):
    fn_t, fn_p = y_true[:, 0], y_pred[:, 0]
    st, sp = y_true[:, 1:3], y_pred[:, 1:3]
    mag_t = np.hypot(st[:, 0], st[:, 1])
    sliding = mag_t > SHEAR_ACTIVE_N
    m = {
        "normal_MAE": mean_absolute_error(fn_t, fn_p),
        "normal_RMSE": float(np.sqrt(mean_squared_error(fn_t, fn_p))),
        "normal_R2": r2_score(fn_t, fn_p),
        "sliding_rows": int(sliding.sum()),
    }
    for k, name in ((0, "shear_x"), (1, "shear_y")):
        m[f"{name}_MAE"] = mean_absolute_error(st[:, k], sp[:, k])
        m[f"{name}_R2"] = r2_score(st[:, k], sp[:, k]) if np.var(st[:, k]) > 1e-6 else float("nan")
    if sliding.any():
        err = np.hypot(*(sp[sliding] - st[sliding]).T)
        m["shear_vector_MAE_sliding"] = float(err.mean())
        dot = (sp[sliding] * st[sliding]).sum(axis=1)
        cos = dot / (np.hypot(*sp[sliding].T) * mag_t[sliding] + 1e-9)
        m["direction_within_45deg"] = float(np.mean(cos > np.cos(np.radians(45))))
    for k, name, other in ((0, "x", 1), (1, "y", 0)):
        on = (np.abs(st[:, k]) > SHEAR_ACTIVE_N) & (np.abs(st[:, other]) < SHEAR_ACTIVE_N / 2)
        if on.any():
            m[f"{name}_sign_right"] = float(np.mean(np.sign(sp[on, k]) == np.sign(st[on, k])))
            # cross-talk: while sliding only along this axis, how much shear the model puts on the other
            m[f"{name}_crosstalk_N"] = float(np.mean(np.abs(sp[on, other])))
            m[f"{name}_true_N"] = float(np.mean(np.abs(st[on, k])))
    return {k: float(v) for k, v in m.items()}


def print_metrics(m, title):
    print("-" * 64)
    print(title)
    print(f"  Normal   MAE {m['normal_MAE']:.3f} N   RMSE {m['normal_RMSE']:.3f} N   R2 {m['normal_R2']:.3f}")
    for name in ("x", "y"):
        r2 = m.get(f"shear_{name}_R2", float("nan"))
        print(f"  Shear {name}  MAE {m[f'shear_{name}_MAE']:.3f} N   R2 "
              f"{'  -  ' if np.isnan(r2) else f'{r2:.3f}'}")
    if "shear_vector_MAE_sliding" in m:
        print(f"  While sliding (|shear| > {SHEAR_ACTIVE_N} N, {int(m['sliding_rows']):,} rows): "
              f"vector error {m['shear_vector_MAE_sliding']:.3f} N, direction within 45 deg "
              f"{m['direction_within_45deg'] * 100:.1f}% of the time")
    for name, other in (("x", "y"), ("y", "x")):
        if f"{name}_sign_right" in m:
            print(f"  {name}-slides: sign right {m[f'{name}_sign_right'] * 100:.1f}%, "
                  f"shear {m[f'{name}_true_N']:.2f} N, leaks {m[f'{name}_crosstalk_N']:.2f} N "
                  f"into {other} (cross-talk)")


# ==========================================
# 4. SPLIT + FIT
# ==========================================
def split_by_press(groups, kinds, points):
    """Hold out TEST_SIZE of the presses of each kind (x, y, xy, none), so the
    test always has x- and y-presses if both exist. A press is only held out if
    the same point keeps another press of that kind in training, so the test
    asks "a new press at a calibrated point" (how the pad is used), not "a
    point the model never saw sheared that way". A press is never split."""
    rng = np.random.default_rng(RANDOM_STATE)
    test = set()
    for kind in sorted(set(kinds.values())):
        gs = sorted(g for g, k in kinds.items() if k == kind)
        if len(gs) < 2:
            continue
        n = min(max(int(round(TEST_SIZE * len(gs))), 1), len(gs) - 1)
        left = pd.Series([points[g] for g in gs]).value_counts().to_dict()
        order = list(rng.permutation(gs))
        for g in order:
            if n == 0:
                break
            if left[points[g]] > 1:
                test.add(g)
                left[points[g]] -= 1
                n -= 1
        for g in order:                      # too few repeated points: take others too
            if n == 0:
                break
            if g not in test:
                test.add(g)
                n -= 1
    te = np.isin(groups, list(test))
    return np.where(~te)[0], np.where(te)[0]


def fit(X, Y):
    """Scale, oversample the (short) sliding phases, fit."""
    slide = np.hypot(Y[:, 1], Y[:, 2]) > SHEAR_ACTIVE_N
    if SHEAR_OVERSAMPLE > 1 and slide.any():
        X = pd.concat([X] + [X[slide]] * (SHEAR_OVERSAMPLE - 1), ignore_index=True)
        Y = np.vstack([Y] + [Y[slide]] * (SHEAR_OVERSAMPLE - 1))
    scaler = StandardScaler().fit(X)
    mlp = MLPRegressor(**MLP_PARAMS).fit(scaler.transform(X), Y)
    return ScaledMLPRegressor(scaler, mlp), mlp.n_iter_


# ==========================================
# MAIN
# ==========================================
def main():
    paths = sys.argv[1:] or sorted(glob.glob(LOG_GLOB))
    skipped = [p for p in paths if p.endswith("_events.csv")]
    paths = [p for p in paths if not p.endswith("_events.csv")]     # events files are not data
    if skipped:
        print(f"Skipping {len(skipped)} events file(s) (*_events.csv)")
    if not paths:
        sys.exit(f"No logs found ({LOG_GLOB}). Pass the CSV paths as arguments.")

    print("Loading and cleaning logs...")
    data = load_logs(paths)
    if data.empty or data["contact"].sum() < 100:
        sys.exit("No presses found (press_id is 0 everywhere) - was the F/T contact detection working?")
    data["group"] = data["file"] + ":" + data["press"].astype(int).astype(str)
    span = data[data["contact"]].groupby("group")["t_s"].agg(lambda t: t.max() - t.min())
    long_ones = span[span > MAX_PRESS_S]
    for g, dur in long_ones.items():
        print(f"  LEFT OUT {g}: in contact for {dur:.0f} s - the logger's contact never ended "
              "(F/T zero taken while touching, or F/T drift). Leave this log out.")
    data = data[~data["group"].isin(long_ones.index)].reset_index(drop=True)
    if data["group"].nunique() < 2:
        sys.exit("Need at least 2 presses to hold one out for testing.")
    data["point"] = "P" + ((data["press"].astype(int) - 1) % N_SHEAR_POINTS + 1).astype(str)
    print(f"Rows kept for training: {len(data):,} across {data['group'].nunique()} presses")

    # ---- slides -> robot X / Y on the F/T -> labels
    slides = find_slides(data)
    frame, slides = find_shear_frame(slides, data)
    kinds = press_kinds(slides, data["group"].unique())
    ux, uy = np.array(frame["x"]["ft_unit"]), np.array(frame["y"]["ft_unit"])
    data["shear_x_N"] = ux[0] * data["fx"] + ux[1] * data["fy"]
    data["shear_y_N"] = uy[0] * data["fx"] + uy[1] * data["fy"]
    # normal sign: one vote per press (a single median over all rows lets one long or
    # drifting press decide the sign for every press)
    press_fz = data[data["contact"]].groupby("group")["fz"].median()
    n_neg = int((press_fz < 0).sum())
    normal_sign = -1.0 if n_neg >= len(press_fz) - n_neg else 1.0
    sign_agree = n_neg if normal_sign < 0 else len(press_fz) - n_neg
    data["normal_N"] = normal_sign * data["fz"]
    data["kind"] = data["group"].map(kinds)
    contact = data[data["contact"]]
    press_counts = contact.groupby("group")[FEATURES].apply(
        lambda d: float(np.quantile(np.linalg.norm(d.to_numpy(), axis=1), 0.95)))

    print("-" * 64)
    print(f"SLIDES FOUND: {len(slides)} in {slides['group'].nunique()} presses")
    for f, d in data.groupby("file", sort=True):
        k = pd.Series([kinds[g] for g in d["group"].unique()]).value_counts()
        print(f"  {f:<38s} " + "  ".join(f"{n} {KIND_LABEL.get(kind, kind)}-press{'es' if n != 1 else ''}"
                                         for kind, n in k.items()))
    print("SHEAR FRAME (robot axes on the F/T):")
    for name in ("x", "y"):
        a = frame[name]
        if a["slides"] == 0:
            print(f"  robot +{name.upper()}: NO {name}-slides in these logs - shear_{name} cannot be "
                  f"learned (record runs with fr3_shear_path.py --shear {name})")
            continue
        print(f"  robot +{name.upper()} = F/T ({a['ft_unit'][0]:+.3f}, {a['ft_unit'][1]:+.3f}) "
              f"= {a['ft_angle_deg']:+6.1f} deg from F/T +x   [{a['slides']} slides in "
              f"{a['presses']} presses; + peak first in {a['sign_votes_agree']}/{a['presses']}; "
              f"spread {a['angle_spread_deg']:.0f} deg]")
    print(f"  slides line up with two perpendicular directions: {frame['cross_alignment'] * 100:.0f}% "
          f"(100% = perfectly){'   F/T x-y is mirrored vs robot x-y' if frame['mirrored'] else ''}")
    for name in ("x", "y"):
        a = frame[name]
        if a["presses"] and a["sign_votes_agree"] < 0.8 * a["presses"]:
            print(f"  WARNING: the + peak came first in only {a['sign_votes_agree']}/"
                  f"{a['presses']} {name}-presses - the sign of shear_{name} is uncertain.")
    print(f"NORMAL: press force = {'-' if normal_sign < 0 else '+'}Fz "
          f"({sign_agree}/{len(press_fz)} presses agree), peak {data['normal_N'].quantile(0.995):.2f} N")
    if sign_agree < 0.8 * len(press_fz):
        odd = press_fz[np.sign(press_fz) != normal_sign].index
        print(f"  WARNING: F/T Fz goes the other way in {', '.join(odd[:6])}"
              f"{' ...' if len(odd) > 6 else ''} - check the F/T zero in those logs.")
    print(f"SENSOR CHANGE while pressing: {np.median(press_counts):,.0f} counts in a typical press "
          f"(weakest {press_counts.min():,.0f}); the display also starts a touch at "
          f"{DISPLAY_TOUCH_COUNTS} counts")

    corr = data.loc[data["contact"], FEATURES + OUTPUTS].corr()
    print("Which magnetometer axes follow each force (|corr|, while pressing):")
    for out in OUTPUTS:
        print(f"  {out:<10s}: " + "  ".join(f"{f} {abs(corr.loc[f, out]):.2f}" for f in FEATURES))

    # ---- split: whole presses held out, per kind
    X = data[FEATURES]
    Y = data[OUTPUTS].to_numpy()
    groups = data["group"].to_numpy()
    tr, te = split_by_press(groups, kinds, data.groupby("group")["point"].first().to_dict())
    assert not set(groups[tr]) & set(groups[te]), "press leaked between train and test"
    test_kinds = pd.Series([kinds[g] for g in set(groups[te])]).value_counts().to_dict()
    print("-" * 64)
    print(f"Train: {len(tr):,} rows / {len(set(groups[tr]))} presses   "
          f"Test: {len(te):,} rows / {len(set(groups[te]))} unseen presses {test_kinds}")

    t0 = time.time()
    model, n_iter = fit(X.iloc[tr].reset_index(drop=True), Y[tr])
    print(f"Trained in {time.time() - t0:.0f} s ({n_iter} epochs)")

    pred = model.predict(X.iloc[te].to_numpy())
    test_m = metrics(Y[te], pred)
    print_metrics(test_m, "TEST (unseen presses)")

    te_df = data.iloc[te].assign(fn_p=pred[:, 0], sx_p=pred[:, 1], sy_p=pred[:, 2])
    print("  press                          point kind  normal MAE  shear MAE  direction")
    for g, d in te_df.groupby("group", sort=False):
        st = d[["shear_x_N", "shear_y_N"]].to_numpy()
        sp = d[["sx_p", "sy_p"]].to_numpy()
        mag = np.hypot(*st.T)
        s = mag > SHEAR_ACTIVE_N
        cos = (sp[s] * st[s]).sum(axis=1) / (np.hypot(*sp[s].T) * mag[s] + 1e-9)
        dir_ok = f"{np.mean(cos > np.cos(np.radians(45))) * 100:7.0f}%" if s.any() else "      -"
        print(f"  {g:<30s} {d['point'].iloc[0]:<5s} {kinds[g]:<4s}  "
              f"{np.abs(d['fn_p'] - d['normal_N']).mean():8.3f} N "
              f"{np.hypot(*(sp - st).T).mean():8.3f} N  {dir_ok}")
    print("  (point = press order mod 8; wrong if a point was skipped in that run)")

    # shear deadband for the display: size of the predicted shear when nothing slides
    quiet = np.hypot(Y[te, 1], Y[te, 2]) < 0.1
    deadband = (float(np.clip(np.quantile(np.hypot(pred[quiet, 1], pred[quiet, 2]), 0.95), 0.05, 0.4))
                if quiet.any() else 0.1)
    print(f"Shear deadband for the display: {deadband:.2f} N "
          f"(95% of the predicted shear is below this when nothing is sliding)")

    if REFIT_ON_ALL:
        print("-" * 64)
        print("Refitting on ALL presses for the saved model...")
        t0 = time.time()
        model, n_iter = fit(X.reset_index(drop=True), Y)
        print(f"Done in {time.time() - t0:.0f} s ({n_iter} epochs)")

    bundle = {
        "model": model,
        "model_kind": "normal + shear_x + shear_y",
        "feature_order": FEATURES,
        "outputs": OUTPUTS,
        "smooth_window": SMOOTH_WINDOW,
        "mlx_empty_sentinel": MLX_EMPTY,
        "shear_frame": frame,
        "normal_sign": normal_sign,
        "normal_sign_votes": [sign_agree, int(len(press_fz))],
        "press_peak_counts_median": float(np.median(press_counts)),
        "shear_deadband_N": deadband,
        "normal_p99_N": float(data["normal_N"].quantile(0.99)),
        "shear_abs_p99_N": float(np.hypot(data["shear_x_N"], data["shear_y_N"]).quantile(0.99)),
        "press_kinds": pd.Series(list(kinds.values())).value_counts().to_dict(),
        "test_metrics": test_m,
        "trained_on": [os.path.basename(p) for p in paths],
    }
    joblib.dump(bundle, MODEL_FILENAME)
    print(f"Model saved to '{MODEL_FILENAME}'")


if __name__ == "__main__":
    main()
