"""
Dobot Magician - FULL PRODUCTION RUN (4-Second Raw Time-Series)
--------------------------------------------------------------------
Optimized, production-grade calibration script. Captures 4 seconds
of raw high-density USB (Serial) data per press. Auto-handles file locking,
archives old data formats, contains a built-in dry-run simulator,
and features an auto-retry mechanism if target force overshoots.
"""

import math
import struct
import time
import csv
import json
import os
import sys
import serial
from serial.tools import list_ports


# ================== CONFIGURATION ==================

DRY_RUN = False # Set to False to run on physical hardware!

# --- SENSOR USB CONFIGURATION ---
ESP32_COM_PORT = "/dev/ttyUSB3"  # Update this to your ESP32's port
ESP32_BAUD_RATE = 460800

SENSOR_DISTANCE = 220

START_J1 = 0.00
START_J2 = 61.48
START_J3 = 41.72
START_J4 = 0.00

SENSOR_BEARING_DEG = START_J1

GRID_ROWS = 3
GRID_COLS = 4

TANGENTIAL_OFFSETS = [-8.7, -2.7333 , 2.7333 ,8.7]
RADIAL_OFFSETS = [-3.8, 0.0, 3.8]

TABLE_Z = -47.50
SENSOR_HEIGHT = 2.5
PRESS_DEPTH = 12

SENSOR_TOP_Z = TABLE_Z + SENSOR_HEIGHT
PRESS_Z = SENSOR_TOP_Z - PRESS_DEPTH
HOVER_Z = SENSOR_TOP_Z + 2.0
FAST_APPROACH_Z = SENSOR_TOP_Z + 1.0

R_FIXED = 0.0
SETTLE_TIME_S = 0.5

# --- Sweeps ---
PRESSES_PER_CELL = 4
TARGET_FORCES_N = [1.0, 1.5, 2.0]

OUTPUT_CSV = "grid_calibration_results.csv"
CALIBRATION_FILE = "calibration.json"
BASELINE_FILE = "baseline.json"

# --- Force Control ---
Z_STEP_MM = 0.2
FORCE_TOLERANCE_N = 0.05
MAX_STEPS = 100
STEP_SETTLE_S = 0.2
FORCE_POLL_TIMEOUT_S = 0.2
FORCE_OVERSHOOT_MARGIN_N = 5 * FORCE_TOLERANCE_N

# --- Stable Capture phase ---
SETTLE_DWELL_S = 1.0
STABLE_CAPTURE_TIMEOUT_S = 4.0  # Dense 4-second raw collection

# ===================================================================
# --- RESUME / FAST-FORWARD SETTINGS ---
# ===================================================================
ENABLE_RESUME = False
RESUME_FORCE  = 5.0
RESUME_ROW    = 2
RESUME_COL    = 5
RESUME_PRESS  = 2

# --- Simulation State Tracking ---
MOCK_CURRENT_Z = HOVER_Z

# ================== LOW-LEVEL DOBOT COMMS ==================

def find_port():
    if DRY_RUN:
        return "COM_SIMULATED"
    available_ports = list_ports.comports()
    print(f"Available ports: {[p.device for p in available_ports]}")
    if len(available_ports) == 1:
        return available_ports[0].device
    return input("Enter the COM port to use (e.g. COM5): ").strip()


def connect_dobot(port, baud=115200):
    if DRY_RUN:
        print("[SIMULATOR] Connected to Virtual Dobot.")
        return None
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.dtr = False
    ser.rts = False
    ser.timeout = 2
    ser.open()
    time.sleep(1)
    return ser


def build_packet(cmd_id, ctrl, params=b''):
    payload = bytes([cmd_id, ctrl]) + params
    length = len(payload)
    checksum = (256 - (sum(payload) % 256)) % 256
    return bytes([0xAA, 0xAA, length]) + payload + bytes([checksum])


def send_and_read(ser, packet, timeout_s=2, expect_len=None):
    if DRY_RUN:
        return b''
    ser.reset_input_buffer()
    ser.write(packet)
    ser.flush()
    end_time = time.time() + timeout_s
    buf = bytearray()
    while time.time() < end_time:
        chunk = ser.read(64)
        if chunk:
            buf.extend(chunk)
            if expect_len and len(buf) >= expect_len:
                return bytes(buf)
    return bytes(buf)


def get_pose(ser):
    if DRY_RUN:
        return (200.0, 0.0, MOCK_CURRENT_Z, 0.0, START_J1, START_J2, START_J3, START_J4)
    packet = build_packet(10, 0)
    raw = send_and_read(ser, packet, expect_len=38)
    if raw[:2] != b'\xaa\xaa':
        raise RuntimeError(f"Invalid response: {raw.hex(' ')}")
    return struct.unpack_from('<8f', raw, 5)


def set_ptp_cmd(ser, x, y, z, r, mode=1):
    if DRY_RUN:
        global MOCK_CURRENT_Z
        MOCK_CURRENT_Z = z
        return 1
    params = struct.pack('<Bffff', mode, x, y, z, r)
    ctrl = 0b11
    packet = build_packet(84, ctrl, params)
    raw = send_and_read(ser, packet, expect_len=14)
    if raw[:2] != b'\xaa\xaa':
        raise RuntimeError(f"Invalid response to PTP command: {raw.hex(' ')}")
    return struct.unpack_from('<Q', raw, 5)[0]


def move_to_joint_angles(ser, j1, j2, j3, j4):
    idx = set_ptp_cmd(ser, j1, j2, j3, j4, mode=4)
    ok = wait_for_queue(ser, idx)
    if not ok:
        print("    Warning: joint move may not have completed within timeout.")


def get_current_queue_index(ser):
    if DRY_RUN:
        return 1
    packet = build_packet(246, 0)
    raw = send_and_read(ser, packet, expect_len=14)
    return struct.unpack_from('<Q', raw, 5)[0]


def wait_for_queue(ser, target_index, poll_interval=0.1, max_wait=10):
    if DRY_RUN:
        time.sleep(0.1)
        return True
    end_time = time.time() + max_wait
    while time.time() < end_time:
        if get_current_queue_index(ser) >= target_index:
            return True
        time.sleep(poll_interval)
    return False


def move_to(ser, x, y, z, r):
    idx = set_ptp_cmd(ser, x, y, z, r)
    ok = wait_for_queue(ser, idx)
    if not ok:
        print("    Warning: move may not have completed within timeout.")


# ================== GRID GEOMETRY ==================

def build_grid_targets(bearing_deg):
    theta = math.radians(bearing_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    targets = []
    for row_idx, radial in enumerate(RADIAL_OFFSETS):
        for col_idx, tangential in enumerate(TANGENTIAL_OFFSETS):
            r = SENSOR_DISTANCE + radial
            world_x = r * cos_t - tangential * sin_t
            world_y = r * sin_t + tangential * cos_t
            targets.append({
                'row': row_idx,
                'col': col_idx,
                'x': world_x,
                'y': world_y,
            })
    return targets


def return_to_fixed_start_pose(ser, hover_z):
    pose = get_pose(ser)
    j1, j2, j3, j4 = pose[4], pose[5], pose[6], pose[7]
    print(f"  Current joint angles -> J1:{j1:.2f} J2:{j2:.2f} J3:{j3:.2f} J4:{j4:.2f}")

    if (abs(j1 - START_J1) < 0.1 and abs(j2 - START_J2) < 0.1 and
            abs(j3 - START_J3) < 0.1 and abs(j4 - START_J4) < 0.1):
        print("  Already at the fixed start pose, no move needed.")
        return

    print(f"  Moving to safe hover height (Z={hover_z}) before repositioning...")
    x, y, z, r = pose[0], pose[1], pose[2], pose[3]
    move_to(ser, x, y, hover_z, r)

    print(f"  Moving to fixed start pose: J1:{START_J1:.2f} J2:{START_J2:.2f} J3:{START_J3:.2f} J4:{START_J4:.2f}...")
    move_to_joint_angles(ser, START_J1, START_J2, START_J3, START_J4)


# ================== SENSOR / USB CAPTURE ==================

def load_baseline():
    if DRY_RUN:
        print("[SIMULATOR] Generating virtual sensor baseline values.")
        return {"x": 100, "y": 200, "z": 300, "force": 0.5}, {"x": 150, "y": 250, "z": 350, "force": 0.5}

    if not os.path.exists(BASELINE_FILE):
        raise FileNotFoundError(f"Missing required baseline file: {BASELINE_FILE}. Please run baseline calibration first.")
    with open(BASELINE_FILE) as f:
        baseline = json.load(f)
    return baseline["sensor1"], baseline["sensor2"]


def open_sensor_serial():
    if DRY_RUN:
        print("[SIMULATOR] Opening simulated ESP32 Serial port.")
        return None
    try:
        esp = serial.Serial(ESP32_COM_PORT, ESP32_BAUD_RATE, timeout=0.1)
        print(f"[Sensor] Connected to ESP32 on {ESP32_COM_PORT} at {ESP32_BAUD_RATE} baud.")
        time.sleep(1)
        return esp
    except Exception as e:
        print(f"[!] Could not connect to ESP32 on {ESP32_COM_PORT}: {e}")
        sys.exit(1)


def get_instant_force(esp_ser, b1, timeout_s=FORCE_POLL_TIMEOUT_S):
    if DRY_RUN:
        if MOCK_CURRENT_Z < SENSOR_TOP_Z:
            compression = SENSOR_TOP_Z - MOCK_CURRENT_Z
            simulated_force = compression * 2.0
            return simulated_force
        return 0.0

    esp_ser.reset_input_buffer()
    end_time = time.time() + timeout_s

    while time.time() < end_time:
        line = esp_ser.readline().decode('utf-8', errors='ignore').strip()
        if not line:
            continue

        parts = line.split(",")
        if len(parts) < 7:
            continue

        try:
            force_raw = float(parts[6])
            b1_force = b1.get("force", b1.get("Force", b1.get("FORCE", 0.0)))
            return force_raw - b1_force
        except (ValueError, IndexError):
            pass

    return None


def move_to_target_force(ser, esp_ser, b1, x, y, start_z, target_force_n):
    current_z = start_z
    last_force = 0.0

    for step in range(MAX_STEPS):
        current_z -= Z_STEP_MM
        move_to(ser, x, y, current_z, R_FIXED)
        time.sleep(STEP_SETTLE_S)

        force = None
        for retry in range(5):
            force = get_instant_force(esp_ser, b1)
            if force is not None:
                break
            time.sleep(0.05)

        if force is None:
            print(f"    [!] Lost sensor stream at Z={current_z:.2f}. Safely aborting sequence.")
            return current_z, last_force, False

        last_force = force

        if step % 5 == 0 or abs(force - target_force_n) <= FORCE_TOLERANCE_N:
            print(f"    Z={current_z:.2f}  force={force:.3f}N  target={target_force_n:.2f}N")

        if abs(force - target_force_n) <= FORCE_TOLERANCE_N:
            return current_z, force, True

        if force > target_force_n + FORCE_OVERSHOOT_MARGIN_N:
            print(f"    [!] Force overshoot ({force:.3f}N) limit. Stopping.")
            return current_z, force, False

    return current_z, last_force, False


def collect_stable_samples(esp_ser, b1, b2, duration_s=STABLE_CAPTURE_TIMEOUT_S):
    if DRY_RUN:
        time.sleep(duration_s)
        samples = []
        target_mock_force = get_instant_force(None, None)
        for i in range(400):
            samples.append({
                's1x': 10.0 + (i % 3), 's1y': -5.0 + (i % 2), 's1z': 2.5,
                's2x': 15.0 - (i % 3), 's2y': -8.0 - (i % 2), 's2z': 3.1,
                'actual_force': target_mock_force + (0.01 * (i % 5 - 2))
            })
        return samples

    esp_ser.reset_input_buffer()

    # Dwell while draining the buffer to allow mechanics to settle
    settle_end = time.time() + SETTLE_DWELL_S
    while time.time() < settle_end:
        esp_ser.readline()

    b1_x = b1.get("x", b1.get("X", 0))
    b1_y = b1.get("y", b1.get("Y", 0))
    b1_z = b1.get("z", b1.get("Z", 0))

    b2_x = b2.get("x", b2.get("X", 0))
    b2_y = b2.get("y", b2.get("Y", 0))
    b2_z = b2.get("z", b2.get("Z", 0))
    b1_force = b1.get("force", b1.get("Force", b1.get("FORCE", 0.0)))

    samples = []
    capture_end = time.time() + duration_s

    while time.time() < capture_end:
        line = esp_ser.readline().decode('utf-8', errors='ignore').strip()
        if not line:
            continue

        parts = line.split(",")
        if len(parts) < 7:
            continue

        try:
            vals = tuple(float(v) for v in parts[:7])
        except (ValueError, IndexError):
            continue

        if -9999 in vals:
            continue

        corrected_sample = {
            's1x': vals[0] - b1_x, 's1y': vals[1] - b1_y, 's1z': vals[2] - b1_z,
            's2x': vals[3] - b2_x, 's2y': vals[4] - b2_y, 's2z': vals[5] - b2_z,
            'actual_force': vals[6] - b1_force
        }
        samples.append(corrected_sample)

    return samples


def load_or_init_calibration():
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE) as f:
                calibration = json.load(f)
            if "cells" not in calibration:
                calibration["cells"] = {}
        except Exception:
            calibration = {"grid_rows": GRID_ROWS, "grid_cols": GRID_COLS, "cells": {}}
    else:
        calibration = {"grid_rows": GRID_ROWS, "grid_cols": GRID_COLS, "cells": {}}
    return calibration


def save_calibration(calibration):
    for attempt in range(5):
        try:
            with open(CALIBRATION_FILE, "w") as f:
                json.dump(calibration, f, indent=2)
            return
        except PermissionError:
            print(f"    [!] Warning: JSON file '{CALIBRATION_FILE}' is locked. Retrying in 1s... ({attempt+1}/5)")
            time.sleep(1.0)
    print(f"    [ERROR] Could not write to {CALIBRATION_FILE}!")


CSV_FIELDNAMES = [
    'row', 'col', 'press', 'target_force', 'actual_force',
    's1x', 's1y', 's1z', 's2x', 's2y', 's2z'
]


def init_csv_file():
    file_exists = os.path.exists(OUTPUT_CSV)
    if file_exists:
        try:
            with open(OUTPUT_CSV, "r") as f:
                reader = csv.reader(f)
                header = next(reader, None)
            if header != CSV_FIELDNAMES:
                backup_name = f"archive_{int(time.time())}_{OUTPUT_CSV}"
                os.rename(OUTPUT_CSV, backup_name)
                print(f"    [!] Detected outdated/different CSV layout. Archived existing file to '{backup_name}' and starting fresh.")
                file_exists = False
        except Exception:
            pass

    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if not file_exists:
            writer.writeheader()


def append_batch_to_csv(rows_list):
    if not rows_list:
        return
    for attempt in range(5):
        try:
            with open(OUTPUT_CSV, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writerows(rows_list)
            return
        except PermissionError:
            print(f"    [!] Warning: CSV file '{OUTPUT_CSV}' is locked. Retrying... ({attempt+1}/5)")
            time.sleep(1.0)
    print(f"    [ERROR] Failed to write batch of {len(rows_list)} data points to {OUTPUT_CSV}!")


def run_one_press(ser, esp_ser, b1, b2, x, y, hover_z, target_force_n, row, col, press_num):
    move_to(ser, x, y, FAST_APPROACH_Z, R_FIXED)
    time.sleep(STEP_SETTLE_S)

    final_z, actual_force_instant, reached = move_to_target_force(
        ser, esp_ser, b1, x, y, start_z=FAST_APPROACH_Z, target_force_n=target_force_n
    )

    if not reached:
        print(f"    [!] Force target not reached (or overshot). Aborting this attempt.")
        move_to(ser, x, y, hover_z, R_FIXED)
        time.sleep(SETTLE_TIME_S)
        return None

    print(f"    [✔] Target met. Initiating 4-second high-density capture...")
    samples = collect_stable_samples(esp_ser, b1, b2, duration_s=STABLE_CAPTURE_TIMEOUT_S)

    move_to(ser, x, y, hover_z, R_FIXED)
    time.sleep(SETTLE_TIME_S)

    return samples


def main():
    print("=" * 60)
    print("Dobot Magician - Grid Force Calibration Sweep (USB Data with Auto-Retry)")
    if DRY_RUN:
        print(" -> MODE: SIMULATION / DRY_RUN (No physical hardware required)")
    if ENABLE_RESUME:
        print(f" -> MODE: FAST-FORWARD (Resuming at {RESUME_FORCE}N | Cell({RESUME_ROW},{RESUME_COL}) | Press {RESUME_PRESS})")
    print("=" * 60)

    dobot_ser = None
    esp_ser = None
    fast_forwarding = ENABLE_RESUME

    try:
        init_csv_file()
        calibration = load_or_init_calibration()

        b1, b2 = load_baseline()

        # Connect to Sensor via USB
        esp_ser = open_sensor_serial()

        # Connect to Dobot
        port = find_port()
        dobot_ser = connect_dobot(port)

        print("\n--- Orienting Arm to Reference Start Pose ---")
        return_to_fixed_start_pose(dobot_ser, HOVER_Z)

        targets = build_grid_targets(SENSOR_BEARING_DEG)
        sensor_center_x = SENSOR_DISTANCE * math.cos(math.radians(SENSOR_BEARING_DEG))
        sensor_center_y = SENSOR_DISTANCE * math.sin(math.radians(SENSOR_BEARING_DEG))

        move_to(dobot_ser, sensor_center_x, sensor_center_y, HOVER_Z, R_FIXED)
        time.sleep(SETTLE_TIME_S)

        for target_force in TARGET_FORCES_N:

            # FAST FORWARD: Skip entire Force Levels if we aren't there yet
            if fast_forwarding and target_force < RESUME_FORCE:
                continue

            print(f"\n=============================================")
            print(f" STARTING CYCLE FOR FORCE LEVEL: {target_force:.2f} N")
            print(f"=============================================")

            for t in targets:
                row, col = t['row'], t['col']
                x, y = t['x'], t['y']

                # FAST FORWARD: Skip entire cells if we aren't there yet
                if fast_forwarding:
                    if target_force == RESUME_FORCE and row < RESUME_ROW:
                        continue
                    if target_force == RESUME_FORCE and row == RESUME_ROW and col < RESUME_COL:
                        continue

                move_to(dobot_ser, x, y, HOVER_Z, R_FIXED)
                time.sleep(SETTLE_TIME_S)

                for press_idx in range(1, PRESSES_PER_CELL + 1):

                    # FAST FORWARD: Skip specific presses
                    if fast_forwarding:
                        if target_force == RESUME_FORCE and row == RESUME_ROW and col == RESUME_COL and press_idx < RESUME_PRESS:
                            continue

                        # We have arrived at the exact resume point! Turn the flag off.
                        fast_forwarding = False
                        print(f"\n=============================================")
                        print(f" ⏩ FAST-FORWARD COMPLETE! Resuming hardware execution...")
                        print(f"=============================================\n")

                    # --- IMPLEMENTED AUTO-RETRY LOOP ---
                    success = False
                    retry_count = 0

                    while not success:
                        if retry_count > 0:
                            print(f"\n    [RETRY {retry_count}] Re-attempting Cell ({row}, {col}) | Press {press_idx}...")
                        else:
                            print(f"\nCell ({row}, {col}) | Force: {target_force}N | Press {press_idx}/{PRESSES_PER_CELL}")

                        samples = run_one_press(dobot_ser, esp_ser, b1, b2, x, y, HOVER_Z, target_force, row, col, press_idx)

                        if samples is not None:
                            success = True  # Target hit, exit retry loop

                            # Construct a list of all raw sample data dictionaries
                            csv_rows = []
                            for s in samples:
                                csv_rows.append({
                                    'row': row, 'col': col, 'press': press_idx, 'target_force': target_force,
                                    'actual_force': s['actual_force'],
                                    's1x': s['s1x'], 's1y': s['s1y'], 's1z': s['s1z'],
                                    's2x': s['s2x'], 's2y': s['s2y'], 's2z': s['s2z']
                                })

                            # High performance I/O: Append all rows to disk in 1 call
                            append_batch_to_csv(csv_rows)

                            # Calculate and write aggregate statistics to calibration.json
                            n = len(samples)
                            if n > 0:
                                mean_force = sum(s['actual_force'] for s in samples) / n
                            else:
                                mean_force = 0.0
                                print("[!] Warning: 0 samples collected during high-density capture.")
                            mean_s1xyz = [
                                sum(s['s1x'] for s in samples) / n,
                                sum(s['s1y'] for s in samples) / n,
                                sum(s['s1z'] for s in samples) / n
                            ]
                            mean_s2xyz = [
                                sum(s['s2x'] for s in samples) / n,
                                sum(s['s2y'] for s in samples) / n,
                                sum(s['s2z'] for s in samples) / n
                            ]

                            cell_key = f"{row},{col}"
                            if cell_key not in calibration["cells"]:
                                calibration["cells"][cell_key] = []

                            calibration["cells"][cell_key].append({
                                "target_force": target_force,
                                "actual_force": mean_force,
                                "press": press_idx,
                                "s1_xyz": mean_s1xyz,
                                "s2_xyz": mean_s2xyz
                            })
                            save_calibration(calibration)
                        else:
                            # Retry triggered
                            retry_count += 1
                            time.sleep(1.5)  # Brief pause before returning for another attempt

        print("\n=============================================")
        print("Calibration completed successfully!")
        print("=============================================")

    except KeyboardInterrupt:
        print("\n[!] Loop interrupted by operator.")
    finally:
        if dobot_ser is not None:
            dobot_ser.close()
            print("Dobot connection safely terminated.")
        if esp_ser is not None:
            esp_ser.close()
            print("Sensor Serial connection closed.")


if __name__ == "__main__":
    main()
