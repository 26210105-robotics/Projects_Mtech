"""
Part 1: Train a RandomForestRegressor to predict actual_force from 6 magnetic
sensor axes (s1x, s1y, s1z, s2x, s2y, s2z).

Data shape: row, col, press, target_force, actual_force, s1x, s1y, s1z, s2x, s2y, s2z
Each (row, col, press) triple is ONE physical press event (~3000 rows of a
continuous UDP stream covering approach/hold/release). 54 such presses total
(3 rows x 6 cols x 3 repeats).

Cleaning strategy: outliers are filtered PER (row, col, press) GROUP, not
globally. A single press should trace one smooth ramp up/hold/down, so
within-group outliers are almost certainly packet corruption/spikes -- not
real signal. A global filter would instead risk chopping off entire force
ranges, since a "4.5N press" and a "0.5N press" legitimately look very
different in sensor space. The same per-group IQR check is applied to
actual_force too, since a few rows show real but non-representative
transient values (e.g. small negative forces right at contact onset/release).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ==========================================
# CONFIG
# ==========================================
CSV_FILE = "grid_calibration_results.csv"
MODEL_FILENAME = "tactile_force_rf_model.joblib"

FEATURES = ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]
TARGET = "actual_force"
GROUP_COLS = ["row", "col", "press"]

# capture_zero_force.py appends dedicated no-touch samples under sentinel ids
# row=-1, col=-1, press=0 (outside the real grid's rows 0-2 / cols 0-5 / press 1-3,
# so they can never collide with a real cell).
ZERO_FORCE_GROUP_ID = "-1_-1_0"

# Up-weights each zero-force row during fit() so this tiny group (~30s of data
# vs. 194,503 press rows) isn't drowned out by row-count alone. Tune UP if the
# resting-force floor is still noticeably above 0 after retraining; tune DOWN
# if legitimate light presses start reading too close to 0.
ZERO_FORCE_SAMPLE_WEIGHT = 4.5

IQR_MULTIPLIER = 1.5   # Standard Tukey fence width. Raise (e.g. 2.0) if the filter is discarding valid data.
IQR_LOWER_Q = 0.25
IQR_UPPER_Q = 0.75

# ==========================================
# 1. LOAD DATA
# ==========================================
print("Loading dataset...")
df = pd.read_csv(CSV_FILE)
print(f"Original dataset size: {len(df)} rows")

required_cols = GROUP_COLS + FEATURES + [TARGET]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

# ==========================================
# 2. ERROR HANDLING: NaN / Inf
# ==========================================
df = df.replace([np.inf, -np.inf], np.nan)
n_before = len(df)
df = df.dropna(subset=FEATURES + [TARGET])
print(f"Dropped {n_before - len(df)} rows with NaN/Inf in features or target")

# ==========================================
# 3. PER-GROUP IQR OUTLIER REMOVAL
# ==========================================
def iqr_mask(group: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Boolean mask (True = keep) for rows within Tukey IQR fences, computed within this one group only."""
    keep = pd.Series(True, index=group.index)
    for col in cols:
        q1 = group[col].quantile(IQR_LOWER_Q)
        q3 = group[col].quantile(IQR_UPPER_Q)
        iqr = q3 - q1
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr
        keep &= group[col].between(lower, upper)
    return keep

print("Applying per-group IQR filter (grouped by row/col/press)...")
n_before = len(df)
filtered_parts = []
for _, group in df.groupby(GROUP_COLS, sort=False):
    mask = iqr_mask(group, FEATURES + [TARGET])
    filtered_parts.append(group[mask])
df = pd.concat(filtered_parts, ignore_index=True)
print(f"Removed {n_before - len(df)} outlier rows via per-group IQR "
      f"({(n_before - len(df)) / n_before * 100:.2f}% of pre-filter data)")
print(f"Cleaned dataset size: {len(df)} rows")

if len(df) == 0:
    raise RuntimeError("All rows were filtered out -- check IQR_MULTIPLIER or input data.")

# ==========================================
# 4. GROUPED TRAIN/TEST SPLIT (no leakage across physical presses)
# ==========================================
# Group by (row, col, press) so GroupShuffleSplit treats each physical press
# as one indivisible unit -- test presses are ones the model never saw ANY
# row from, not just a random 80/20 row mix.
df["unique_press_id"] = (
    df["row"].astype(str) + "_" + df["col"].astype(str) + "_" + df["press"].astype(str)
)

n_groups = df["unique_press_id"].nunique()
print(f"Total physical presses (groups): {n_groups}")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)   # test_size: fraction of presses held out for evaluation
train_idx, test_idx = next(gss.split(df[FEATURES], df[TARGET], groups=df["unique_press_id"]))

# Force the zero-force anchor group into TRAINING regardless of the random
# draw -- otherwise there's a real (test_size-proportional) chance it lands
# entirely in the test split and the model never learns from it at all.
# Only rows carrying ZERO_FORCE_GROUP_ID are moved; the other 54 presses'
# split is untouched.
zero_in_test_mask = df.iloc[test_idx]["unique_press_id"] == ZERO_FORCE_GROUP_ID
if zero_in_test_mask.any():
    reclaimed = test_idx[zero_in_test_mask.values]
    train_idx = np.concatenate([train_idx, reclaimed])
    test_idx = test_idx[~zero_in_test_mask.values]
    print(f"[!] Zero-force group was drawn into the test split by chance -- "
          f"moved {len(reclaimed)} rows back into training so the model "
          f"actually learns from them.")

X_train, y_train = df.iloc[train_idx][FEATURES], df.iloc[train_idx][TARGET]
X_test, y_test = df.iloc[test_idx][FEATURES], df.iloc[test_idx][TARGET]

# Sanity check: confirm zero group overlap between train and test
train_groups = set(df.iloc[train_idx]["unique_press_id"])
test_groups = set(df.iloc[test_idx]["unique_press_id"])
overlap = train_groups & test_groups
assert not overlap, f"Data leakage detected! Overlapping groups: {overlap}"

print(f"Training on {len(X_train)} rows across {len(train_groups)} presses")
print(f"Testing on  {len(X_test)} rows across {len(test_groups)} unseen presses")

if ZERO_FORCE_GROUP_ID not in train_groups:
    print(f"[!] Warning: no rows with group id '{ZERO_FORCE_GROUP_ID}' found at all -- "
          f"has capture_zero_force.py been run and appended to {CSV_FILE} yet?")

# Per-row sample weights for fit(): 1.0 for normal press rows, ZERO_FORCE_SAMPLE_WEIGHT for zero-force anchor rows.
train_group_ids = df.iloc[train_idx]["unique_press_id"].values
sample_weight_train = np.where(train_group_ids == ZERO_FORCE_GROUP_ID,
                                ZERO_FORCE_SAMPLE_WEIGHT, 1.0)
n_zero_train = int((train_group_ids == ZERO_FORCE_GROUP_ID).sum())
print(f"Zero-force rows in training: {n_zero_train} "
      f"(each weighted {ZERO_FORCE_SAMPLE_WEIGHT}x -- effective weight "
      f"{n_zero_train * ZERO_FORCE_SAMPLE_WEIGHT:.0f} vs. "
      f"{len(train_idx) - n_zero_train} normal rows at 1x)")

# ==========================================
# 5. TRAIN RANDOM FOREST
# ==========================================
print("Training Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=200,       # Number of trees. More = generally better/more stable, but slower to train/predict.
    max_depth=20,           # Max tree depth. Lower = less overfitting risk; higher = can fit more complex patterns.
    min_samples_leaf=5,     # Min samples per leaf. Raise to smooth predictions / reduce overfitting on noisy rows.
    n_jobs=-1,              # Use all CPU cores.
    random_state=42,        # Fixed seed for reproducible train/test splits and forest structure.
)
rf_model.fit(X_train.values, y_train.values, sample_weight=sample_weight_train)

# ==========================================
# 6. EVALUATE
# ==========================================
print("Evaluating model on unseen physical presses...")
y_pred = rf_model.predict(X_test.values)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("-" * 40)
print(f"Mean Absolute Error (MAE): {mae:.4f} N")
print(f"Root Mean Squared Error:   {rmse:.4f} N")
print(f"R-Squared (Accuracy):      {r2:.4f}")
print("-" * 40)

# Sanity check: are both sensors actually contributing to predictions?
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("Feature importances:")
print(importances.to_string())
print("-" * 40)

# ==========================================
# 7. SAVE MODEL
# ==========================================
# Feature order is saved alongside the model since Part 2 builds its input
# array by hand -- if column order ever drifts between training and
# inference, predictions go silently wrong. Storing it here makes that
# assumption checkable at load time.
bundle = {
    "model": rf_model,
    "feature_order": FEATURES,
}
joblib.dump(bundle, MODEL_FILENAME)
print(f"Model saved successfully to '{MODEL_FILENAME}'")
