## TACTILE FORCE SENSING PROJECT - README
========================================

# DESCRIPTION FOR THIS PROJECT
  This tactile sensor is made from a magnetic elastomer, a soft, flexible material embedded with tiny permanent magnets. When an external force is applied, the elastomer deforms, causing the embedded magnets to shift slightly relative to two MLX90393 3-axis magnetometers located beneath it. These sensors measure the resulting changes in the magnetic field along the x, y, and z axes. Unlike conventional force sensors, this system does not measure force directly; instead, it measures changes in the magnetic field and uses a trained machine learning (ML) regression model to estimate the applied force in Newtons. This project extends the earlier normal-force-only tactile sensor by predicting the complete three-dimensional force vector—the normal force (Fz) and the two shear force components (Fx and Fy), which represent forces acting parallel to the sensor surface, such as when a finger slides across it. Estimating these shear forces requires a more advanced data collection process than simply pressing vertically. To generate labelled training data, the sensor is mounted on a tilting rig, where it is tilted to known angles while a controlled force is applied. This resolves the applied force into known normal and shear components, providing ground-truth values for Fx, Fy, and Fz. During calibration, the magnetic field measurements from the two MLX90393 sensors are paired with these known force components to train the ML model. Once trained, the model learns the complex nonlinear relationship between magnetic field changes and applied forces, enabling the tactile sensor to accurately estimate the full 3D force vector and detect both pressing and sliding interactions in real time.

# PROBLEMS WITH THIS DESIGN AND MATERIAL SELECTION
  1. Distance of Sensors from the magnets and 2 or more individual sensors was taken less due to which the magnetic cross talk and sensor saturation lead to wrong Data collection and a lot of error in predictions.

  2. The silicon taken was to soft combined with less gap between the sensor and magnet it limitid the force data collection to 5N and also resulted in drifting baseline due to hysteresis.

  3. The design of Tactile sensor Modules also caused issues in taking correct training data as the elastomer was not fixed with the sensor there was margin of space for elastomer to shift causing changeing baseine values.

  4. Sensors were not perfectly parallel to base which could also be a reason for wrong predictions.

# Hardware requirements and Circuit Diagrams

1. Components Used:-
  -> MLX90393 Hall Effector Sensor Module(2)
  -> Silicon rubber making solution of No-20 hardness
  -> Esp32 Wroom(1)
  -> Esp32 30-pin Expansion Board(1)
  -> Neodium disk magnet(2mm radius, 1.5 mm height)(2)
  -> 1 Kohm resistors(4)
  -> Futek 25lbs load cell + Futel amplifier IAA100(1)
  -> DoBot Magician(1)
  -> Mg995 servo (1)
  -> Orange cereamic disk 0.1 µF capacitor(1)
  -> Green cylender 10 µF electrolytic capacitor(1)
  -> 10Kohm resistors(2)

2. Circuit Diagrams

  -> For creating Halleffect sensor grid and Esp32 interface(Tactile Sensing Module).
  ![Description](Images/Tactile_module.png) (press ctrl+click to view the image)
  ![Description](Images/Tactile_Module_circuit.png) (press ctrl+click to view the image)

  -> For creating Data collection interface with DoBot manipulator, Futel load cell and Tactile Sensing Module.
  ![Description](Images/Complete_Hardware_Setup.png)
  ![Description](Images/Data_collection_DoBot_Futek_sensor_conections.png)

# REPOSITORY FOLDER STRUCTURE
----------------------------------------
```
project-root/
├── README.md
├── requirements.txt
├── Images/
│   ├── Tactile_module.png
│   ├── Tactile_Module_circuit.png
│   ├── Complete_Hardware_Setup.png
│   └── Data_collection_DoBot_Futek_sensor_conections.png
├── Testing_For_Normal_Force/
│   ├── Data_collection_for_normal_force.py
│   ├── grid_calibration_results.csv
│   ├── train_model.py
│   ├── force_model_wrapper.py
│   ├── tactile_force_mlp_model.joblib
│   ├── baseline.json
│   ├── calibration_normal_force.json
│   └── Normal_force_heatmap_display.py
└── Testing_For_Shear_Force/
    ├── data_collection_for_shear_force.py
    ├── preprocess_to_hdf5.py
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── best_tactile_resnet1d.pt
    ├── baseline.json
    ├── calibration_shear_force.json
    ├── force_model_wrapper.py
    └── Heatmap_display_for_shear_force.py
```

# RELATIONSHIP BETWEEN THE TWO FOLDERS
----------------------------------------
Testing_For_Shear_Force is not a replacement for Testing_For_Normal_Force -
they are two independent, standalone pipelines that can each be run on
their own. Testing_For_Normal_Force is the simpler, original version
(normal force only, Random Forest / MLP). Testing_For_Shear_Force is the
newer, more advanced version (full 3D force, deep learning) built using
lessons learned from the first. If you only need straight-down force
detection, Testing_For_Normal_Force is lighter-weight and sufficient on
its own; if you need to detect sliding/shear as well, use
Testing_For_Shear_Force.


# SETUP AND HOW TO RUN
----------------------------------------
1. Requirements: Python 3.9+ recommended.
2. Install dependencies (a single combined requirements.txt at the repo
   root covers both pipelines):
   `pip install -r requirements.txt`
3. Wire up the hardware per the circuit diagrams above.
4. Run the data collection script for the pipeline you're using first
   (this needs the robot arm and sensors connected).
5. Run the training script on the resulting data file.
6. Run the live display script to see real-time predictions.

See each folder's own section below for the exact file-by-file order.


# FOLDER-1 : Testing_For_Normal_Force

# WHAT THIS PROJECT DOES
----------------------------------------
This is a tactile sensor made from a magnetic elastomer. When you press on it, tiny magnets inside shift slightly, and two magnetic sensors (MLX90393 chips) underneath pick that up as small changes in their x, y, z readings.
So the system isn't measuring force directly - it measures how much the
magnetic field changed, then uses a trained ML model to turn that change into an actual force value in Newtons.

Three stages:-
(1) collect labeled data with known force at known spots.
(2) train a model to guess force from sensor readings.
(3) run it live so you press the sensor and instantly see where and how hard on screen.


1. Data_collection_for_normal_force.py
----------------------------------------
Collects training data automatically using a Dobot Magician robot arm
instead of a person pressing by hand - you need many presses at many
spots and force levels, done consistently, which isn't realistic manually.

It divides the sensor into a grid, then for each cell lowers the arm in
tiny steps, checking the live force reading each time, until it hits the target force. Once there, it holds still for about 4 seconds and records everything the sensor reports - that's the training data for that press. Then it moves to the next cell and repeats.

Produces grid_calibration_results.csv (every raw reading from every
press) and calibration.json (per-cell averages). Needs baseline.json to
already exist, so it knows what "no touch" looks like.


2. grid_calibration_results.csv
----------------------------------------
The raw data file from script 1. Each row is one moment during one press, and since each press was recorded for ~4 seconds, one press is a few thousand rows, not one row. The training script treats each press as a group that stays together, not as separate unrelated points.


3. train_model.py
----------------------------------------
Trains a Random Forest model to predict force from the 6 sensor readings, using thousands of labeled examples from the CSV.

Care taken in cleaning the data: outliers are removed within each
individual press rather than across the whole dataset, so a genuinely
light press isn't mistaken for bad data just because it looks different
from a hard press. When splitting data for training vs. testing, whole
presses stay together, so the model is tested on presses it's truly never seen. A small set of deliberate "zero force" samples is always kept in training and weighted extra, so the model reliably learns that "no touch"means close to zero.

Saves the trained model plus a note on what order the 6 sensor values
need to be in - if that order ever got mixed up later, predictions would quietly be wrong without crashing.

Note: the model this script produces isn't the one currently used live - see file 5. This script documents the training approach and can be
re-run to produce an updated version.


4. force_model_wrapper.py
----------------------------------------
A small support file, not run directly. Defines one class that bundles a scaler (normalizes raw numbers) and the trained model together, so using them feels like one step.

5. tactile_force_mlp_model.joblib
----------------------------------------
The trained model the live display actually uses. Unlike the Random
Forest in file 3, this one is a small neural network (an MLP), paired
with the scaler mentioned above. You won't open this directly - the
display script loads it on startup and checks the sensor order inside it matches what it expects.

6. baseline.json
----------------------------------------
Stores what the sensors read with nothing touching them - their "zero
point." Every other reading gets compared against this, so what matters
is the change caused by a touch, not each sensor's raw resting value. If missing, the system walks you through capturing it once.

7. calibration_normal_force.json
----------------------------------------
Used only to figure out WHERE a touch is, not how hard. For each grid
cell it stores the typical reading recorded there plus how noisy that
cell tends to be. A live reading gets compared against all these stored
readings to find the closest match, weighting more consistent cells
higher than noisier ones.

8. Normal_force_heatmap_display.py
----------------------------------------
The main program you run day to day - a live heatmap of where you're
touching, plus a graph of force over time. It splits the work in two:
WHERE uses the calibration file (7) to find the closest matching spot;
HOW HARD uses the neural network model (5), which is better suited to
guessing an actual force value.

It also smooths out noisy readings so the display doesn't jitter, and
quietly re-zeroes itself if the sensor sits untouched for a few seconds
(to account for natural drift over time). A backup version of the same
idea handles cases where the sensor drifts without a clean untouched
moment. Press "r" any time to force an immediate re-zero.


# TOUCH LOCATION PREDICTION - METHOD USED
----------------------------------------
Touch location (row, col) is predicted using a method called Weighted
k-Nearest-Neighbor lookup, also known as Inverse Distance Weighting
(IDW). This is NOT a trained machine learning model - it's a direct
comparison method that works entirely off the calibration file
(calibration_normal_force.json) recorded during setup. In simple terms:
it looks at which calibrated grid cells the live reading resembles most
closely, and blends their positions together.

Steps performed inside the classify() function:

1. Touch / no-touch gate
   First, the program checks whether this even counts as a touch. It
   calculates the overall size of the change from resting state, called
   the magnitude:

   **mag = ||delta||**  ->  Euclidean (L2) norm, computed via
   `np.linalg.norm()` - this collapses the 7-value sensor delta into a
   single number representing "how much changed."

   If mag < NO_TOUCH_THRESHOLD, the program decides nothing is being
   touched, and skips location prediction entirely.

2. Per-axis standardization + confidence weighting
   Some of the 7 sensor values are noisier or less trustworthy than
   others, so before comparing anything, each one gets rescaled:

   **scale = axis_weight / axis_std**
   **scaled_delta = delta * scale**

   Here, axis_std is how much that axis varied during calibration
   (its standard deviation), and axis_weight is a confidence score
   based on signal-to-noise ratio (SNR). In plain terms: reliable,
   consistent sensor axes get to "vote" more, and noisy/unreliable
   axes get to vote less.

3. Distance to every calibrated cell
   For every cell recorded during calibration, the program measures how
   far apart (mathematically) the live reading is from that cell's
   stored reading:

   **dist = ||scaled_delta - scaled_cell_vector||**  ->  Euclidean
   distance, again via `np.linalg.norm()` - this just measures
   straight-line distance between two points; a smaller number means
   a closer match.

4. Pick the 3 nearest matches (k = 3)
   Instead of trusting only the single closest cell, the program keeps
   the 3 calibrated cells with the smallest distance (**k-Nearest
   Neighbors, k=3**). This avoids jumpy, unstable results, especially
   for touches that land between two cells rather than dead-center on
   one.

5. Blend those 3 matches together, favoring closer ones (Inverse
   Distance Weighting)
   Each of the 3 nearby cells is given a weight based on how close it
   was - closer cells count more:

   **weight_i = 1 / (distance_i + epsilon)**

   The final predicted position is a weighted average of those 3
   cells' row and column values:

   **predicted_row = (sum of weight_i * row_i) / (sum of weight_i)**
   **predicted_col = (sum of weight_i * col_i) / (sum of weight_i)**

   This is why the predicted touch location can land smoothly between
   grid cells, instead of only ever snapping to one exact calibrated
   spot.

6. Display as a soft glow
   The predicted location is rendered on the heatmap as a smooth,
   fading glow centered on that spot (via `render_glow()`), rather
   than a single hard pixel, using a **2D Gaussian falloff function**:

   **intensity * exp(-distance^2 / (2 * GLOW_SIGMA^2))**

   This makes the display feel like a natural touch instead of a
   rigid on/off grid cell.

Math functions/methods used, at a glance:
  - Euclidean (L2) norm - `np.linalg.norm()` - used twice: once for the
    touch/no-touch magnitude gate, once for distance-to-cell comparison
  - k-Nearest Neighbors (k=3) - selecting the top 3 closest calibrated
    cells
  - Inverse Distance Weighting (IDW) - weighting by 1/distance and
    computing a weighted average
  - Gaussian function (exp based falloff) - for rendering the glow on
    the heatmap display

Note: this location method is completely separate from how hard the
touch is. Force in Newtons is predicted by a different, trained MLP
model (tactile_force_mlp_model.joblib) - location-matching and force
prediction are two independent systems, not one combined model.


# HOW THE PIECES FIT TOGETHER
----------------------------------------
Step 1: Data_collection_for_normal_force.py runs the robot arm, produces grid_calibration_results.csv.

Step 2: train_model.py reads that CSV, produces a trained model file.

Step 3: Normal_force_heatmap_display.py loads baseline.json,
calibration_normal_force.json, the trained model, and force_model_wrapper.py, then shows a live heatmap and force reading.

Worth remembering: the model used in step 3 right now is the neural
network, not the Random Forest that step 2 produces. If you retrain a new model, you'd need to either point the display script at it or convert it into the same wrapped format the neural network model uses.


# FOLDER-2 : Testing_For_Shear_Force

WHAT THIS PROJECT DOES
----------------------------------------
This is the next step up from the earlier normal-force-only sensor project. Instead of just measuring how hard you're pressing straight down, this one predicts the full 3D force: straight-down force (Fz) plus which direction and how strongly you're pushing sideways (Fx, Fy - the "shear" part, like dragging your finger across the surface instead of just tapping it).

To teach a model to understand shear, you can't just press straight down during data collection - you have to physically tilt the sensor at known angles while pressing, so the same force gets split into a known mix of straight-down and sideways components. That's what the tilting rig does, and it's the main thing that makes this pipeline more involved.

Same three stages as before:
(1) Collect data (now with a tilting rig)
(2) Train a model (now a proper neural network)
(3) Run it live with a dashboard showing both straight-down force and shear direction/strength.


1. data_collection_for_shear_force.py
----------------------------------------
Automates data collection using the robot arm plus a servo-driven tilting mechanism. It presses down on each of the 18 grid cells while the whole rig is tilted at a series of known angles (10 through 30 degrees, both directions, split across an X-axis phase and a Y-axis phase). Because the tilt angle is known, the script can calculate how much of the measured force was "downward" versus "sideways" at that angle, and label each sample with that breakdown automatically.

It also handles practical concerns: a one-time manual alignment step so
every later angle is measured from the same true zero; a pause/resume
option (type "p" to safely retract mid-run); and a resume mode that
double-checks your resume point actually matches the saved file, instead of silently continuing from the wrong spot.

Produces one CSV (raw_wedge_data.csv) with every recorded sample,
including raw sensor values and the calculated Fx/Fy/Fz for that moment.


2. preprocess_to_hdf5.py
----------------------------------------
Takes that raw CSV - which can be tens of millions of rows - and turns it into something a model can train on efficiently.

A CSV that large can't be loaded into memory all at once, so this script reads it in chunks, twice. The first pass calculates the average and typical spread of each sensor value, so readings can later be standardized (put on a comparable numeric scale). The second pass slices the data into short overlapping windows - 8 consecutive readings at a time - since a single instantaneous reading isn't enough context for the model to judge force well, but a short window is. It never lets a window cross from one physical press into the next, and saves everything into one efficient file (dataset.h5) the training script can stream from without loading it all into memory.


3. dataset.py
----------------------------------------
A small helper that lets the training script pull windows out of that big file one at a time, on demand. It also makes sure that when splitting data into "learn from" versus "test on," entire presses stay together on one side or the other - so the model is genuinely tested on presses it's never seen anything from, not held-out moments from presses it already partly learned from.


4. model.py
----------------------------------------
Defines the neural network architecture, TactileResNet1D - a small
residual convolutional network (the same design family used in a lot of
image recognition, adapted here for a short window of sensor readings
instead of an image). Takes in one 8-step window of sensor and position
data, outputs three numbers: Fx, Fy, Fz.


5. train.py
----------------------------------------
Trains the model above using the windowed data from dataset.h5. A few
practical touches: it saves progress and can pick back up if training
gets interrupted; it cycles its own learning rate over time to help avoid getting stuck; and it stops itself once it stops improving on held-out data, rather than always training a fixed number of rounds.

Saves the best version found to best_tactile_resnet1d.pt, along with
everything needed to use it later (standardization values, expected input shape) so the live display doesn't need to guess.


6. best_tactile_resnet1d.pt
----------------------------------------
The actual trained model file, saved during training. This is what the
live display loads to make real-time predictions - you won't open or edit it directly.


7. baseline.json
----------------------------------------
Same purpose as in the normal-force project: stores what the sensors read with nothing touching them, so every other reading can be compared
against that resting point instead of each sensor's raw value.


8. calibration_shear_force.json
----------------------------------------
Used only to figure out WHERE a touch is happening, same idea as before. For each grid cell it stores what a typical press there looked like, which the live display compares incoming readings against to find the closest match.


9. force_model_wrapper.py
----------------------------------------
Left over from the earlier normal-force pipeline. Not used here, since
this pipeline loads a full PyTorch neural network a different way - but
harmless sitting in the folder.


10. Heatmap_display_for_shear_force.py
----------------------------------------
The live dashboard you actually run. Shows three things side by side: a
heatmap of straight-down force, a grid of arrows showing which direction and how strongly you're pushing sideways at each spot, and a running graph of all three force values over time.

Same two-job split as the normal-force version: WHERE comes from
comparing the live reading against the calibration file; HOW (in all
three directions now) comes from feeding a short rolling window of
readings into the trained neural network. It smooths noisy readings and
corrects for sensor drift the same way the earlier display did; press "r" any time to force an immediate re-zero.


# TOUCH LOCATION PREDICTION - METHOD USED
----------------------------------------
This uses the exact same method as the normal-force pipeline (see
Folder-1's "Touch Location Prediction" section above) - the classify()
function here is identical. Touch location (row, col) is found using
Weighted k-Nearest-Neighbor lookup / Inverse Distance Weighting (IDW),
NOT a trained ML model, by comparing the live reading against the cells
stored in calibration_shear_force.json.

Quick recap of the same 5 steps:
1. Touch/no-touch gate: **mag = ||delta||** (Euclidean/L2 norm via
   `np.linalg.norm()`); below NO_TOUCH_THRESHOLD -> no touch.
2. Per-axis rescaling: **scale = axis_weight / axis_std**,
   **scaled_delta = delta * scale** - unreliable axes count less.
3. Distance to every calibrated cell: **dist = ||scaled_delta -
   scaled_cell_vector||** (Euclidean distance via `np.linalg.norm()`).
4. Keep the 3 closest cells (**k-Nearest Neighbors, k=3**).
5. Blend them by inverse distance: **weight_i = 1/(distance_i +
   epsilon)**, then **predicted_row/col = weighted average of the 3
   cells' positions**.

What's different in this pipeline is what happens AFTER location is
found, because this display also shows shear direction, not just force
intensity:

- **Gaussian glow, reused for two purposes** (`glow_weights()`):
  **exp(-distance^2 / (2 * GLOW_SIGMA^2))** - the same Gaussian falloff
  function is used both to render the vertical-force heatmap glow
  (`render_glow()`) AND to spread the single predicted shear vector
  smoothly across neighboring grid cells (`shear_field_for_grid()`), so
  nearby cells show a fading version of the same arrow instead of a
  hard cutoff.

- **Converting predicted shear force into an on-screen arrow**
  (`shear_to_display_vector()`): the predicted Fx/Fy (in Newtons) is
  turned into an arrow length in millimeters using
  **shear_magnitude = hypot(Fx, Fy)** (this is
  **sqrt(Fx^2 + Fy^2)** - the standard 2D vector magnitude / Pythagorean
  formula), then scaled down so the arrow never exceeds 1.5x a grid
  cell's size, capping at `MAX_EXPECTED_SHEAR_N`.

Math functions/methods used, at a glance:
  - Euclidean (L2) norm - `np.linalg.norm()` - touch gate + cell distance
  - k-Nearest Neighbors (k=3) - selecting the 3 closest calibrated cells
  - Inverse Distance Weighting (IDW) - weighted average by 1/distance
  - Gaussian function (exp based falloff) - heatmap glow AND shear-arrow
    spreading across the grid
  - Vector magnitude / Pythagorean formula - `np.hypot(Fx, Fy)` - turns
    the two shear force components into one arrow length

Note: location-matching (above) is entirely separate from force
prediction. All three force values (Fx, Fy, Fz) come from the trained
TactileResNet1D neural network (best_tactile_resnet1d.pt), fed a short
rolling window of recent sensor readings - not from this comparison
method.


11. requirements.txt (now at repo root, not in this folder)
----------------------------------------
A single combined requirements.txt now lives at the project root and
covers both Testing_For_Normal_Force and Testing_For_Shear_Force. Pandas,
numpy, scikit-learn, joblib, h5py, and torch are needed for preprocessing
and training across both pipelines; matplotlib and pyserial are only
needed for running the live dashboards.


HOW THE PIECES FIT TOGETHER
----------------------------------------
Step 1: data_collection_for_shear_force.py runs the tilting rig, produces the raw CSV.

Step 2: preprocess_to_hdf5.py turns that CSV into a windowed dataset.h5.

Step 3: train.py trains TactileResNet1D on dataset.h5 (using dataset.py
and model.py), and saves the result to best_tactile_resnet1d.pt.

Step 4: Heatmap_display_for_shear_force.py loads baseline.json,
calibration_shear_force.json, and best_tactile_resnet1d.pt, then shows
the live dashboard.


# FUTURE WORK
----------------------------------------
Based on the design problems identified above, the following improvements
are the clearest next steps:
  1. Increase the vertical gap between the sensors and magnets, or reduce
     the number of magnets per module, to reduce magnetic cross-talk and
     sensor saturation.
  2. Use a firmer elastomer (higher Shore hardness) and/or increase the
     sensor-to-magnet gap to extend the usable force range past 5N and
     reduce hysteresis-driven baseline drift.
  3. Redesign the sensor housing so the elastomer is mechanically bonded
     or fixed in place, removing the shifting margin that currently
     changes baseline values over time.
  4. Improve manufacturing/assembly tolerances (or add an alignment jig)
     so sensors sit perfectly parallel to the base.
  5. Collect a larger, more diverse shear-force dataset (more tilt angles,
     more repeats per cell) to improve TactileResNet1D generalization.
  6. Build a unified command-line entry point across both pipelines, to
     make setup and running even less manual (requirements.txt is already
     consolidated - see root of repo).


# CONCLUSION
----------------------------------------
This project set out to build a tactile sensor that goes beyond simple
touch detection to estimate actual applied force, and it succeeded across
two stages of increasing capability. The normal-force pipeline (Folder 1)
proved that a magnetic elastomer sensor paired with a trained regression
model could reliably convert raw magnetic field changes into a Newton
force reading and a touch location, in real time. The shear-force
pipeline (Folder 2) built on that foundation with a tilting-rig data
collection method and a deeper neural network (TactileResNet1D), enabling
the sensor to estimate the full 3D force vector - both how hard and in
which direction a touch is applied - which is a meaningfully harder
problem than normal-force alone.

Along the way, several real hardware limitations were identified (see
"Problems With This Design and Material Selection" above): sensor
placement and cross-talk, elastomer softness limiting force range and
causing drift, mechanical play between the elastomer and sensor housing,
and alignment issues. These aren't just footnotes - they directly explain
the accuracy ceiling of the current models and are the clearest starting
points for a next hardware revision.

Overall, the project demonstrates a working end-to-end pipeline - from
physical data collection, through model training, to live visualization -
for both 1D and 3D tactile force sensing, while leaving a clear, documented
path for the next iteration to improve on the physical design.

