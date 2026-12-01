import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================
CSV_FILE = "grid_calibration_results.csv"
MODEL_FILENAME = "tactile_force_rf_model.joblib"
TARGET = "actual_force"
FEATURES = ["s1x", "s1y", "s1z", "s2x", "s2y", "s2z"]

# ==========================================
# 1. LOAD MODEL & DATA
# ==========================================
print("Loading model and dataset...")
bundle = joblib.load(MODEL_FILENAME)
rf_model = bundle["model"]
feature_order = bundle["feature_order"]

df = pd.read_csv(CSV_FILE)

# Exclude dedicated zero-force group and restrict grid columns to <= 3
grid_df = df[(df["row"] >= 0) & (df["col"] >= 0) & (df["col"] <= 3)].copy()

# Generate RF model force predictions across all rows
grid_df["predicted_force"] = rf_model.predict(grid_df[feature_order].values)

# Compute net magnetic field change magnitude relative to zero-touch baseline for raw response
zero_rows = df[df["row"] == -1]
if len(zero_rows) > 0:
    baseline = zero_rows[FEATURES].mean()
else:
    # Fallback to minimum force rows as baseline
    baseline = grid_df.loc[grid_df[TARGET] < 0.1, FEATURES].mean()

s1_shift = np.sqrt(
    (grid_df["s1x"] - baseline["s1x"]) ** 2
    + (grid_df["s1y"] - baseline["s1y"]) ** 2
    + (grid_df["s1z"] - baseline["s1z"]) ** 2
)
s2_shift = np.sqrt(
    (grid_df["s2x"] - baseline["s2x"]) ** 2
    + (grid_df["s2y"] - baseline["s2y"]) ** 2
    + (grid_df["s2z"] - baseline["s2z"]) ** 2
)
grid_df["net_magnetic_shift"] = s1_shift + s2_shift

# Identify grid structure
rows = sorted(grid_df["row"].unique())
cols = sorted(grid_df["col"].unique())
n_rows, n_cols = len(rows), len(cols)

# ==========================================
# 2. PLOT 1: MODEL CALIBRATION (ACTUAL vs PREDICTED FORCE)
# ==========================================
fig1, axes1 = plt.subplots(
    n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows), sharex=True, sharey=True, squeeze=False
)
fig1.suptitle(
    "RF Model Calibration Curves per Node (Actual vs. Predicted Force)",
    fontsize=16,
    fontweight="bold",
)

max_f = max(grid_df[TARGET].max(), grid_df["predicted_force"].max()) * 1.05

for r_idx, r in enumerate(rows):
    for c_idx, c in enumerate(cols):
        ax = axes1[r_idx, c_idx]
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Actual Force (N)", fontsize=9)
        ax.set_ylabel("Predicted Force (N)", fontsize=9)
        node_df = grid_df[(grid_df["row"] == r) & (grid_df["col"] == c)]

        # Ideal 1:1 reference line
        ax.plot([0, max_f], [0, max_f], "k--", alpha=0.5, label="Ideal (1:1)")

        # Plot individual press repeats
        presses = sorted(node_df["press"].unique())
        for p in presses:
            press_df = node_df[node_df["press"] == p].sort_values(by=TARGET)
            ax.plot(
                press_df[TARGET],
                press_df["predicted_force"],
                alpha=0.7,
                linewidth=1.5,
                label=f"Press {p}",
            )

        # Node Error Metrics
        mae = np.mean(np.abs(node_df[TARGET] - node_df["predicted_force"]))
        ax.set_title(f"Node ({r}, {c}) | MAE: {mae:.3f}N", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)

        if r_idx == n_rows - 1:
            ax.set_xlabel("Actual Force (N)")
        if c_idx == 0:
            ax.set_ylabel("Predicted Force (N)")

# Global legend
handles, labels = axes1[0, 0].get_legend_handles_labels()
fig1.legend(
    handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=True
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("calibration_curves_model.png", dpi=300)
print("Saved model calibration figure to 'calibration_curves_model.png'")

# ==========================================
# 3. PLOT 2: RAW SENSOR RESPONSE (FORCE vs MAGNETIC SHIFT)
# ==========================================
fig2, axes2 = plt.subplots(
    n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows), sharex=True, squeeze=False
)
fig2.suptitle(
    "Raw Sensor Calibration Curves per Node (Actual Force vs. Magnetic Field Shift)",
    fontsize=16,
    fontweight="bold",
)

for r_idx, r in enumerate(rows):
    for c_idx, c in enumerate(cols):
        ax = axes2[r_idx, c_idx]
        node_df = grid_df[(grid_df["row"] == r) & (grid_df["col"] == c)]

        presses = sorted(node_df["press"].unique())
        for p in presses:
            press_df = node_df[node_df["press"] == p].sort_values(by=TARGET)
            ax.plot(
                press_df[TARGET],
                press_df["net_magnetic_shift"],
                alpha=0.7,
                linewidth=1.5,
                label=f"Press {p}",
            )

        ax.set_title(f"Node ({r}, {c})", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)

        if r_idx == n_rows - 1:
            ax.set_xlabel("Actual Force (N)")
        if c_idx == 0:
            ax.set_ylabel(r"$\sum \|\Delta B\|$ (counts)")

fig2.legend(
    handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=True
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("calibration_curves_raw_sensor.png", dpi=300)
print("Saved raw sensor response figure to 'calibration_curves_raw_sensor.png'")

plt.show()
