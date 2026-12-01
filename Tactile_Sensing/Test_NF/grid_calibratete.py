"""
Dobot Magician - AUTOMATED Tactile Sensor Grid Calibration
--------------------------------------------------------------------
Combines grid_calibratete.py's robot geometry/motion control with
calibrate.py's UDP sensor-capture logic. The robot physically presses
each of the 12 cells (3 rows x 4 cols); at each press, sensor readings
are captured live over UDP, averaged, and saved to calibration.json in
the exact same format calibrate.py and live_classify.py already expect.

No manual button presses during the actual calibration run: the robot
drives every press, retract, and repeat automatically.

GEOMETRY MODEL:
    The sensor sits at a known DISTANCE (SENSOR_DISTANCE) along a known
    BEARING ANGLE (the J1 angle found by jogging the arm to point at the
    sensor's center). The 12-point grid (3 rows x 4 cols) is computed in
    the sensor's own local frame, then rotated by that bearing angle into
    robot X/Y.

    Sensor outer size: 14mm (short axis, 4 columns) x 30mm (long axis, 3 rows).

    Local frame (before rotation):
        - "radial" axis     = direction the arm points (toward/away from robot)
                               = sensor's LONG axis (30mm, 3 rows)
        - "tangential" axis = perpendicular to pointing direction (left/right)
                               = sensor's SHORT axis (14mm, 4 columns)

    Rotation into robot X/Y, given bearing angle theta and sensor distance D:
        world_x = (D + radial) * cos(theta) - tangential * sin(theta)
        world_y = (D + radial) * sin(theta) + tangential * cos(theta)

IMPORTANT: DRY_RUN mode prints every target coordinate WITHOUT moving the
arm or requiring the sensor stream, so you can sanity check all 12 points
first. Set DRY_RUN = False only after reviewing them.
"""

import math
import struct
import time
import csv
import socket
import json
import os
import sys
import serial
from serial.tools import list_ports


# ================== CONFIGURATION ==================

DRY_RUN = False  # <-- set to False only after reviewing the printed targets

SENSOR_DISTANCE = 220.0   # mm, from robot base center to sensor center

# Fixed starting joint pose -- manually positioned so the arm points
# straight at the sensor's center. Found by jogging the arm by hand and
# reading GetPose. The script always returns here before starting the grid.
START_J1 = -1.1
START_J2 = 30.49
START_J3 = 27.26
START_J4 = 1.58

# The bearing angle used to rotate the sensor grid is simply the fixed
# start pose's J1 -- this IS the direction pointing at the sensor.
SENSOR_BEARING_DEG = START_J1

SENSOR_SHORT_SIDE = 14.0  # mm, tangential axis (4 columns)
SENSOR_LONG_SIDE = 24.0   # mm, radial axis (3 rows)

# NOTE: corrected from the original script, where these two were swapped
# relative to the offset arrays and geometry description below.
GRID_ROWS = 3   # radial axis, 3 rows -> RADIAL_OFFSETS has 3 entries
GRID_COLS = 4   # tangential axis, 4 columns -> TANGENTIAL_OFFSETS has 4 entries

# Center-referenced offsets.
# Columns: 4 cells at pitch p -> +/- p/2 and +/- 3p/2 from center.
TANGENTIAL_OFFSETS = [-8.7, -2.7333 , 2.7333 , 8.7]
# Rows: 3 cells at pitch p -> -p, 0, +p from center.
RADIAL_OFFSETS = [-3.6, 0.0, 3.6]

TABLE_Z = -26.50
SENSOR_HEIGHT = 15.0
PRESS_DEPTH = 2.5

SENSOR_TOP_Z = TABLE_Z + SENSOR_HEIGHT       # 18.00
PRESS_Z = SENSOR_TOP_Z - PRESS_DEPTH          # 17.50
HOVER_Z = SENSOR_TOP_Z + 20.0                 # 38.00, safe travel height above sensor

R_FIXED = 0.0          # end-effector rotation, adjust if your gripper orientation matters
SETTLE_TIME_S = 0.5    # pause after each move before reading sensor / logging

# --- Press/capture repeats per cell (replaces manual multi-press from calibrate.py) ---
PRESSES_PER_CELL = 3        # independent press-retract-press cycles per cell
PRESS_HOLD_S = 1.0          # how long to hold each press before retracting
                              # (lengthened from the original 0.5s to allow time
                              # to collect sensor samples during the hold)
CAPTURE_DURATION_S = 5    # how long, within the hold, to actually collect UDP samples
MAX_READINGS_PER_PRESS = 3000

OUTPUT_CSV = "grid_calibration_results.csv"

# --- Sensor / UDP config (from calibrate.py) ---
UDP_PORT = 4210
BASELINE_FILE = "baseline.json"
CALIBRATION_FILE = "calibration.json"


# ================== LOW-LEVEL DOBOT COMMS (proven working) ==================

def find_port():
    available_ports = list_ports.comports()
    print(f"Available ports: {[p.device for p in available_ports]}")
    if len(available_ports) == 1:
        return available_ports[0].device
    return input("Enter the COM port to use (e.g. COM5): ").strip()


def connect(port, baud=115200):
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
    packet = build_packet(10, 0)
    raw = send_and_read(ser, packet, expect_len=38)
    if raw[:2] != b'\xaa\xaa':
        raise RuntimeError(f"Invalid response: {raw.hex(' ')}")
    return struct.unpack_from('<8f', raw, 5)


def set_ptp_cmd(ser, x, y, z, r, mode=1):
    """
    mode 1 = MOVJ_XYZ (joint-interpolated move to XYZ position)
    mode 4 = MOVJ_ANGLE (joint-interpolated move to explicit joint angles: j1,j2,j3,j4)
    For mode=4, pass (j1, j2, j3, j4) in place of (x, y, z, r).
    """
    params = struct.pack('<Bffff', mode, x, y, z, r)
    ctrl = 0b11
    packet = build_packet(84, ctrl, params)
    raw = send_and_read(ser, packet, expect_len=14)
    if raw[:2] != b'\xaa\xaa':
        raise RuntimeError(f"Invalid response to PTP command: {raw.hex(' ')}")
    return struct.unpack_from('<Q', raw, 5)[0]


def move_to_joint_angles(ser, j1, j2, j3, j4):
    """Blocking move using explicit joint angles (PTPMOVJANGLEMode = 4)."""
    idx = set_ptp_cmd(ser, j1, j2, j3, j4, mode=4)
    ok = wait_for_queue(ser, idx)
    if not ok:
        print("    Warning: joint move may not have completed within timeout.")


def get_current_queue_index(ser):
    packet = build_packet(246, 0)
    raw = send_and_read(ser, packet, expect_len=14)
    return struct.unpack_from('<Q', raw, 5)[0]


def wait_for_queue(ser, target_index, poll_interval=0.1, max_wait=10):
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
    """
    Returns a list of dicts: row, col, x, y for all GRID_ROWS x GRID_COLS
    squares, computed in the sensor's local (radial, tangential) frame and
    then rotated by bearing_deg (the J1 angle pointing at the sensor) into
    robot X/Y coordinates.
    """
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


def print_targets(targets):
    print(f"\n{'Row':<5}{'Col':<5}{'X':>10}{'Y':>10}{'Hover Z':>10}{'Press Z':>10}")
    for t in targets:
        print(f"{t['row']:<5}{t['col']:<5}{t['x']:>10.2f}{t['y']:>10.2f}{HOVER_Z:>10.2f}{PRESS_Z:>10.2f}")
    print(f"\nTotal points: {len(targets)} ({GRID_ROWS} rows x {GRID_COLS} cols)")
    print(f"Table Z: {TABLE_Z}  Sensor top Z: {SENSOR_TOP_Z}  Press Z: {PRESS_Z}  Hover Z: {HOVER_Z}")


def return_to_fixed_start_pose(ser, hover_z):
    """
    Moves the arm back to the fixed starting joint pose (START_J1..J4),
    which was manually positioned to point at the sensor's center.
    Goes via a safe hover height first to avoid dragging the tip across
    anything during the move.
    """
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

    print(f"  Moving to fixed start pose: J1:{START_J1:.2f} J2:{START_J2:.2f} "
          f"J3:{START_J3:.2f} J4:{START_J4:.2f}...")
    move_to_joint_angles(ser, START_J1, START_J2, START_J3, START_J4)

    pose = get_pose(ser)
    print(f"  New joint angles -> J1:{pose[4]:.2f} J2:{pose[5]:.2f} J3:{pose[6]:.2f} J4:{pose[7]:.2f}")
    if (abs(pose[4] - START_J1) > 1.0 or abs(pose[5] - START_J2) > 1.0 or
            abs(pose[6] - START_J3) > 1.0 or abs(pose[7] - START_J4) > 1.0):
        print("  WARNING: joint angles did not reach the fixed start pose. "
              "Check for joint limits or obstruction.")
    else:
        print("  Returned to fixed start pose successfully.")


# ================== SENSOR / UDP CAPTURE (from calibrate.py) ==================

def load_baseline():
    with open(BASELINE_FILE) as f:
        baseline = json.load(f)
    return baseline["sensor1"], baseline["sensor2"]


def open_sensor_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(0.5)
    print(f"Listening for sensor data on UDP port {UDP_PORT}...")
    return sock


def collect_for_duration(sock, duration, max_readings):
    readings = []
    start = time.time()
    while time.time() - start < duration and len(readings) < max_readings:
        try:
            data, _ = sock.recvfrom(1024)
        except socket.timeout:
            continue
        try:
            # ESP32 firmware sends 7 fields now: 6 MLX90393 axis ints
            # (x1,y1,z1,x2,y2,z2) followed by a Futek force reading formatted
            # as a decimal (e.g. "0.123"). int() on that decimal string
            # raises ValueError, which was silently dropping EVERY packet --
            # that's why 0 readings were ever captured. average_vector() only
            # uses the first 6 fields anyway, so we just slice to those.
            parts = data.decode().strip().split(",")
            vals = tuple(int(v) for v in parts[:6])
        except ValueError:
            continue
        if -9999 in vals:
            continue
        readings.append(vals)
    return readings


def average_vector(readings, b1, b2):
    n = len(readings)
    avg = [sum(r[i] for r in readings) / n for i in range(6)]
    s1x, s1y, s1z, s2x, s2y, s2z = avg
    return [s1x - b1["x"], s1y - b1["y"], s1z - b1["z"],
            s2x - b2["x"], s2y - b2["y"], s2z - b2["z"]]


def load_or_init_calibration():
    if os.path.exists(CALIBRATION_FILE):
        with open(CALIBRATION_FILE) as f:
            calibration = json.load(f)
    else:
        calibration = {"grid_rows": GRID_ROWS, "grid_cols": GRID_COLS, "cells": {}}
    return calibration


def save_calibration(calibration):
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(calibration, f, indent=2)


# ================== MAIN ROUTINE ==================

def main():
    print("=" * 60)
    print("DRY RUN MODE" if DRY_RUN else "LIVE RUN -- will move the robot AND capture sensor data")
    print("=" * 60)

    if DRY_RUN:
        print(f"\nPreviewing targets using fixed start pose bearing J1={SENSOR_BEARING_DEG:.2f} degrees:")
        targets = build_grid_targets(SENSOR_BEARING_DEG)
        print_targets(targets)
        print("\nDRY_RUN is True -- no robot movement occurred, no sensor connection made.")
        print("Review the coordinates above. If they look correct, set DRY_RUN = False and re-run.")
        return

    # --- Sensor setup: load baseline and open UDP socket BEFORE moving the robot ---
    print("\nLoading baseline...")
    b1, b2 = load_baseline()
    sock = open_sensor_socket()
    calibration = load_or_init_calibration()
    total_cells = GRID_ROWS * GRID_COLS
    already_done = len(calibration["cells"])
    print(f"Calibration file has {already_done}/{total_cells} cells already recorded.")

    port = find_port()
    print(f"\nConnecting to Dobot on {port}...")
    ser = connect(port)
    print("Connected.")

    results = []

    try:
        pose = get_pose(ser)
        start_x, start_y, start_z, start_r = pose[0], pose[1], pose[2], pose[3]
        print(f"Starting pose -> X:{start_x:.2f} Y:{start_y:.2f} Z:{start_z:.2f} R:{start_r:.2f}")

        print("\n--- Returning to fixed start pose (points at sensor center) ---")
        return_to_fixed_start_pose(ser, HOVER_Z)

        # Re-read pose after repositioning -- X/Y/Z will have changed.
        pose = get_pose(ser)
        start_x, start_y, start_z, start_r = pose[0], pose[1], pose[2], pose[3]
        print(f"Post-alignment pose -> X:{start_x:.2f} Y:{start_y:.2f} Z:{start_z:.2f} R:{start_r:.2f}")

        targets = build_grid_targets(SENSOR_BEARING_DEG)
        print(f"\nComputed grid targets at bearing J1={SENSOR_BEARING_DEG:.2f} degrees:")
        print_targets(targets)

        sensor_center_x = SENSOR_DISTANCE * math.cos(math.radians(SENSOR_BEARING_DEG))
        sensor_center_y = SENSOR_DISTANCE * math.sin(math.radians(SENSOR_BEARING_DEG))

        print(f"\nMoving to hover above SENSOR CENTER first (X={sensor_center_x:.2f}, "
              f"Y={sensor_center_y:.2f}, Z={HOVER_Z})...")
        move_to(ser, sensor_center_x, sensor_center_y, HOVER_Z, R_FIXED)
        time.sleep(SETTLE_TIME_S)
        print("  At sensor center. Proceeding to grid cells...")

        for t in targets:
            row, col, x, y = t['row'], t['col'], t['x'], t['y']
            key = f"{row},{col}"

            if key in calibration["cells"]:
                print(f"\n--- Square (row={row}, col={col}) already calibrated, skipping ---")
                continue

            print(f"\n--- Square (row={row}, col={col}) at X={x:.2f}, Y={y:.2f} "
                  f"[{len(calibration['cells'])}/{total_cells} done] ---")

            print(f"  Moving to hover above square (Z={HOVER_Z})...")
            move_to(ser, x, y, HOVER_Z, R_FIXED)
            time.sleep(SETTLE_TIME_S)

            all_readings = []
            press_vectors = []  # per-press averages, for within-cell noise estimation

            for p in range(1, PRESSES_PER_CELL + 1):
                print(f"  Press {p}/{PRESSES_PER_CELL}: pressing down to Z={PRESS_Z:.2f} "
                      f"({PRESS_DEPTH}mm into sensor)...")
                move_to(ser, x, y, PRESS_Z, R_FIXED)

                pose_at_press = get_pose(ser)
                actual_z = pose_at_press[2]
                print(f"    Actual Z reached: {actual_z:.2f}")

                # Hold the press, capturing sensor readings during the hold.
                print(f"    Capturing sensor data for {CAPTURE_DURATION_S:.1f}s...")
                readings = collect_for_duration(sock, CAPTURE_DURATION_S, MAX_READINGS_PER_PRESS)
                print(f"    -> got {len(readings)} readings "
                      f"(~{len(readings)/CAPTURE_DURATION_S:.0f} Hz)")

                remaining_hold = PRESS_HOLD_S - CAPTURE_DURATION_S
                if remaining_hold > 0:
                    time.sleep(remaining_hold)

                if len(readings) > 0:
                    press_vectors.append(average_vector(readings, b1, b2))
                all_readings.extend(readings)

                results.append({
                    'row': row, 'col': col, 'press': p, 'target_x': x, 'target_y': y,
                    'press_z': PRESS_Z, 'actual_z': actual_z, 'num_readings': len(readings),
                })

                print(f"  Retracting to hover (Z={HOVER_Z})...")
                move_to(ser, x, y, HOVER_Z, R_FIXED)
                time.sleep(SETTLE_TIME_S)

            if len(all_readings) == 0:
                print(f"  [!] No valid sensor readings captured for cell ({row},{col}). "
                      f"Cell NOT saved -- check sensor/WiFi connection.")
                continue

            vector = average_vector(all_readings, b1, b2)

            # Within-cell noise across the independent robot presses -- same
            # concept as calibrate.py's press-to-press noise, but now each
            # "press" is a fully independent, robot-consistent press-retract
            # cycle rather than a human hold, so this should be even cleaner
            # signal for the confidence-weighting used in live_classify.py.
            if len(press_vectors) >= 2:
                press_mean = [sum(pv[i] for pv in press_vectors) / len(press_vectors) for i in range(6)]
                variance = [sum((pv[i] - press_mean[i]) ** 2 for pv in press_vectors) / len(press_vectors)
                            for i in range(6)]
                within_cell_std = [v ** 0.5 for v in variance]
            else:
                within_cell_std = [0.0] * 6

            calibration["cells"][key] = vector
            calibration.setdefault("cell_noise", {})[key] = within_cell_std
            save_calibration(calibration)  # save after every cell, crash-safe

            print(f"  -> recorded from {len(all_readings)} total readings across "
                  f"{len(press_vectors)} presses: {[round(v, 1) for v in vector]}")
            print(f"  -> within-cell noise: {[round(v, 1) for v in within_cell_std]}")

        print(f"\nAll target squares processed. Returning to start position...")
        move_to(ser, start_x, start_y, HOVER_Z, R_FIXED)
        move_to(ser, start_x, start_y, start_z, start_r)

    finally:
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'row', 'col', 'press', 'target_x', 'target_y',
                'press_z', 'actual_z', 'num_readings'])
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved {len(results)} press records to {OUTPUT_CSV}")

        done = len(calibration["cells"])
        print(f"Calibration: {done}/{total_cells} cells saved to {CALIBRATION_FILE}")

        ser.close()
        sock.close()
        print("Disconnected.")


if __name__ == "__main__":
    main()