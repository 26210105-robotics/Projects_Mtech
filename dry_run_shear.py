"""
FR3 - Learning_Prmth path (DLS IK) with an alignment pause + press/slide cycle
==============================================================================
Start from HOME (run the return-home script first) for the cleanest posture.

At every waypoint marked "press":
  1. hover at the waypoint (z = 500 mm), fine-positioned to within 0.1 mm
  2. step down 1 mm and ask "press registered?"
       ENTER  -> slide +1 mm / back / -1 mm / back along SHEAR_AXIS, lift, next point
       n      -> go another 1 mm down and ask again (up to MAX_PRESS_DEPTH)
       s      -> lift and skip this point
       q      -> lift and stop

The press / slide / lift moves do NOT rely on the commander's own "goal
reached" (it has a ~0.3-0.6 mm deadband, so a 1 mm move stopped well short).
The commander is aimed NUDGE_LEAD past the real target and this script stops
the arm when the measured position reaches the real target. Depths are
measured from the actual hover position.
"""

import os
import sys
import time
import threading

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.action import ActionClient

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from franka_msgs.action import ErrorRecovery


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# DO NOT MODIFY dls_velocity_commander.py
from utils.dls_velocity_commander import DLSVelocityCommander


# ============================================================
# ROBOT / TOPICS
# ============================================================

ROBOT_NS = "/NS_1"

POSE_TOPIC = ROBOT_NS + "/franka_robot_state_broadcaster/current_pose"
JOINT_STATE_TOPIC = ROBOT_NS + "/franka/joint_states"
ERROR_RECOVERY_ACTION = ROBOT_NS + "/action_server/error_recovery"

JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]


# ============================================================
# SPEEDS
# ============================================================

TRANSIT_SPEED = 0.03       # m/s  free-air moves (above-start, approach, retract)
WORK_SPEED = 0.01          # m/s  moves at the working (hover) height
ANGULAR_SPEED = 0.10       # rad/s
DLS_DAMPING = 0.05


# ============================================================
# PATH  (flange / fr3_link8 position in mm, Desk order)
# ============================================================
# (label, x_mm, y_mm, z_mm, speed for the move INTO this point,
#  pause here?, press here?)
#
# Desk point (565.9, -36, 540.5) is left out: it is 0.5 mm from the align
# point, below the positioning tolerance.

WAYPOINTS = [
    # --- Move: go above the work area
    ("above start",          559.0, -55.0, 630.0, TRANSIT_SPEED, False, False),
    ("approach",             566.0, -42.0, 554.5, TRANSIT_SPEED, False, False),
    ("ALIGN POINT",          566.0, -36.0, 500.0, WORK_SPEED,    True,  False),

    # --- 2 x 4 press grid (serpentine) ---

    # row x = 566
    ("row 566 / y -40",      566.0, -40.0, 500.0, WORK_SPEED,    False, True),
    ("row 566 / y -45",      566.0, -45.0, 500.0, WORK_SPEED,    False, True),
    ("row 566 / y -50",      566.0, -50.0, 500.0, WORK_SPEED,    False, True),
    ("row 566 / y -55",      566.0, -55.0, 500.0, WORK_SPEED,    False, True),

    # row x = 563
    ("row 563 / y -55",      563.0, -55.0, 500.0, WORK_SPEED,    False, True),
    ("row 563 / y -50",      563.0, -50.0, 500.0, WORK_SPEED,    False, True),
    ("row 563 / y -45",      563.0, -45.0, 500.0, WORK_SPEED,    False, True),
    ("row 563 / y -40",      563.0, -40.0, 500.0, WORK_SPEED,    False, True),

    # --- retract straight up from the last point
    ("retract",              563.0, -40.0, 630.0, TRANSIT_SPEED, False, False),
]


# ============================================================
# TOLERANCES
# ============================================================

POS_TOLERANCE = 0.001      # m    1 mm (rows are 4-5 mm apart)
ANG_TOLERANCE_DEG = 1.5    # deg

SETTLE_HOLD = 0.5          # s    accept once inside tolerance this long
SETTLE_TIMEOUT = 2.0       # s    after commander reports goal reached

# If the commander's own goal threshold is looser than the tolerance above,
# it stops a little short. Accept that (with a note) up to:
ACCEPT_POS = 0.0025        # m
ACCEPT_ANG_DEG = 2.5       # deg

# ============================================================
# SAFETY
# ============================================================

POSE_TIMEOUT = 0.2         # s    pose topic silent
JOINT_TIMEOUT = 0.2        # s    joint_states topic silent

DIVERGE_POS = 0.015        # m    error grows this much beyond best seen
DIVERGE_ANG_DEG = 8.0      # deg

STALL_WINDOW = 3.0         # s
STALL_MIN_POS = 0.002      # m    (or 30 % of the remaining error)
STALL_MIN_ANG_DEG = 1.0    # deg

MAX_DQ_NORM = 1.0          # rad/s  commanded joint speed norm (from commander)
MAX_JOINT_VEL = 0.6        # rad/s  measured speed of any single joint

# FR3 joint limits (rad)
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([ 2.7437,  1.7837,  2.9007, -0.1518,  2.8065, 4.5169,  3.0159])
LIMIT_MARGIN = np.radians(8.0)        # stop this close to a joint limit

# Manipulability sqrt(det(J J^T)); about 0.08-0.10 along this path from HOME
MANIP_STOP = 0.03
MANIP_WARN = 0.05

# Self-motion guard: a joint may travel at most
# predicted travel * TRAVEL_SCALE + TRAVEL_MARGIN
# during one move before the robot is stopped.
TRAVEL_SCALE = 1.5
TRAVEL_MARGIN = np.radians(6.0)

# Cumulative guard: at the end of every move, each joint must be within this
# of the posture the pre-flight simulation predicted for that point
# (catches slow base/elbow drift that builds up over many small moves).
POSTURE_DRIFT_LIMIT = np.radians(12.0)

# Starting posture check (joints 1, 3, 5 far from HOME -> drifted elbow)
HOME_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
DRIFT_WARN = np.radians(30.0)


# ============================================================
# PRESS + SLIDE (ported from the Dobot script)
# ============================================================

PRESS_STEP = 0.001          # m    each "no" goes this much further down
MAX_PRESS_DEPTH = 0.010     # m    never go deeper than this below the hover height
                            #      -> SET THIS FOR YOUR SETUP

SHEAR_DISTANCE = 0.001      # m    slide this far each way
SHEAR_AXIS = np.array([0.0, 1.0, 0.0])   # +y then -y  ([1, 0, 0] = x)
SHEAR_CYCLES = 1            # how many +/- cycles per press

PRESS_SPEED = 0.002         # m/s  press steps and slides
LIFT_SPEED = 0.005          # m/s  back up to the hover height

# Small precise moves ("nudges") for press / slide / lift / fine positioning
NUDGE_LEAD = 0.0015         # m    commander is aimed this far PAST the real target
                            #      (must be bigger than its ~0.6 mm deadband)
NUDGE_STOP = 0.00005        # m    script stops the arm within 0.05 mm of the target
NUDGE_LATERAL_MAX = 0.0005  # m    stop if the tip wanders this far off the straight line
NUDGE_STALL_WINDOW = 1.0    # s
NUDGE_STALL_MIN = 0.0001    # m    must advance 0.1 mm per window, else "blocked"
FINE_TOL = 0.0001           # m    fine-position a press point if further off than this
PRESS_TIMEOUT_EXTRA = 4.0   # s    timeout = 3 * expected + this

# Joint travel budget for the small press/slide/lift moves
MICRO_BUDGET = np.full(7, TRAVEL_MARGIN)


# ============================================================
# QUATERNION HELPERS  ([x, y, z, w])
# ============================================================

def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=float)


def quat_about_z(deg):
    h = np.radians(deg) / 2.0
    return np.array([0.0, 0.0, np.sin(h), np.cos(h)], dtype=float)


def quat_angle_deg(q1, q2):
    """Smallest rotation angle between two orientations, in degrees."""
    d = abs(float(np.dot(quat_normalize(q1), quat_normalize(q2))))
    return float(np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0))))


def quat_to_rot(q):
    x, y, z, w = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


# ============================================================
# ORIENTATION (fixed for the whole path)
# ============================================================

# Gripper pointing straight down, same as HOME (from the return-home script)
TOOL_QUAT = np.array(
    [0.9999892034381826, -0.004130895035316344,
     -0.0005002675324319808, 0.0020684403961054496],
    dtype=float
)

# Franka Hand is mounted at -45 deg yaw on fr3_link8: flange = tool * Rz(+45)
HAND_YAW_OFFSET_DEG = 45.0

FLANGE_QUAT = quat_normalize(quat_mul(TOOL_QUAT, quat_about_z(HAND_YAW_OFFSET_DEG)))


# ============================================================
# FR3 KINEMATICS (for the pre-flight check and live monitoring)
# ============================================================
# Modified DH (Craig), identical to Panda: (a, alpha, d)

_DH = [
    (0.0,     0.0,        0.333),
    (0.0,    -np.pi / 2,  0.0),
    (0.0,     np.pi / 2,  0.316),
    (0.0825,  np.pi / 2,  0.0),
    (-0.0825, -np.pi / 2, 0.384),
    (0.0,     np.pi / 2,  0.0),
    (0.088,   np.pi / 2,  0.0),
]
_FLANGE_D = 0.107


def _dh(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,  a],
        [st * ca,  ct * ca, -sa, -d * sa],
        [st * sa,  ct * sa,  ca,  d * ca],
        [0.0,      0.0,     0.0,  1.0],
    ])


def fk_frames(q):
    T = np.eye(4)
    frames = []
    for (a, alpha, d), th in zip(_DH, q):
        T = T @ _dh(a, alpha, d, th)
        frames.append(T.copy())
    flange = T.copy()
    flange[:3, 3] += flange[:3, 2] * _FLANGE_D
    return frames, flange


def fk(q):
    return fk_frames(q)[1]


def jacobian(q):
    frames, flange = fk_frames(q)
    p = flange[:3, 3]
    J = np.zeros((6, 7))
    for i, T in enumerate(frames):
        z = T[:3, 2]
        J[:3, i] = np.cross(z, p - T[:3, 3])
        J[3:, i] = z
    return J


def manipulability(q):
    J = jacobian(q)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def limit_margin(q):
    """Smallest distance (rad) of any joint to its limit, and which joint."""
    m = np.minimum(q - Q_MIN, Q_MAX - q)
    j = int(np.argmin(m))
    return float(m[j]), j


def _rotvec(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2.0 * np.sin(a)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def wp_position(wp):
    return np.array(wp[1:4], dtype=float) / 1000.0


# ============================================================
# PRE-FLIGHT SIMULATION
# ============================================================

def simulate_path(q0, waypoints, dt=0.01, gain=2.0, max_steps=6000):
    """Plain DLS (same damping / speed caps) from q0 through the waypoints.
    The real commander may differ in detail, but for short straight moves
    the joint motion is very close. Returns a dict with per-move predictions."""

    q = np.array(q0, dtype=float)
    R_t = quat_to_rot(FLANGE_QUAT)

    out = {"travel": [], "ok": True, "problem": None,
           "min_manip": manipulability(q), "min_margin": limit_margin(q)[0],
           "min_margin_joint": limit_margin(q)[1], "final_q": []}

    for k, wp in enumerate(waypoints):

        p_t = wp_position(wp)
        speed = wp[4]
        q_start = q.copy()
        q_lo = q.copy()
        q_hi = q.copy()
        converged = False

        for step in range(max_steps):

            T = fk(q)
            e_p = p_t - T[:3, 3]
            e_r = _rotvec(R_t @ T[:3, :3].T)

            if np.linalg.norm(e_p) < 3e-4 and np.linalg.norm(e_r) < np.radians(0.3):
                converged = True
                break

            v = gain * e_p
            n = np.linalg.norm(v)
            if n > speed:
                v *= speed / n

            w = gain * e_r
            n = np.linalg.norm(w)
            if n > ANGULAR_SPEED:
                w *= ANGULAR_SPEED / n

            J = jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + DLS_DAMPING ** 2 * np.eye(6),
                                       np.concatenate([v, w]))
            q = q + dq * dt
            q_lo = np.minimum(q_lo, q)
            q_hi = np.maximum(q_hi, q)

            if step % 10 == 0:
                m = manipulability(q)
                lm, lj = limit_margin(q)
                out["min_manip"] = min(out["min_manip"], m)
                if lm < out["min_margin"]:
                    out["min_margin"], out["min_margin_joint"] = lm, lj

        travel = np.maximum(q_hi - q_start, q_start - q_lo)
        out["travel"].append(travel)
        out["final_q"].append(q.copy())

        if not converged and out["ok"]:
            out["ok"] = False
            out["problem"] = f"simulation did not reach '{wp[0]}'"

    return out


def preflight(q0):

    print("\n" + "=" * 70)
    print("[CHECK] Simulating the whole path from the current joint state...")
    print("=" * 70)

    sim = simulate_path(q0, WAYPOINTS)
    total_travel = np.sum(sim["travel"], axis=0)

    print("[CHECK] Max joint travel in any one move (deg):",
          np.round(np.degrees(np.max(sim["travel"], axis=0)), 1))
    print("[CHECK] Total joint travel over the path  (deg):",
          np.round(np.degrees(total_travel), 1))
    print(f"[CHECK] Lowest manipulability  : {sim['min_manip']:.3f} "
          f"(stop below {MANIP_STOP}, warn below {MANIP_WARN})")
    print(f"[CHECK] Closest to a joint limit: joint {sim['min_margin_joint'] + 1}, "
          f"{np.degrees(sim['min_margin']):.1f} deg "
          f"(stop below {np.degrees(LIMIT_MARGIN):.0f} deg)")

    fatal = []
    warn = []

    if not sim["ok"]:
        fatal.append(sim["problem"])
    if sim["min_manip"] < MANIP_STOP:
        fatal.append("path passes too close to a singularity")
    if sim["min_margin"] < LIMIT_MARGIN:
        fatal.append(f"joint {sim['min_margin_joint'] + 1} would get too close to its limit")

    if sim["min_manip"] < MANIP_WARN:
        warn.append("manipulability gets low along the path")

    drift = np.abs(np.asarray(q0) - HOME_Q)[[0, 2, 4]]
    if np.any(drift > DRIFT_WARN):
        warn.append("joints 1/3/5 are far from HOME "
                    f"({np.round(np.degrees(drift), 0)} deg) - elbow has drifted; "
                    "running the return-home script first is recommended")

    for f in fatal:
        print("[CHECK] FAIL:", f)
    for w in warn:
        print("[CHECK] WARNING:", w)
    if not fatal and not warn:
        print("[CHECK] OK - no singularity or joint-limit problems predicted.")

    print("=" * 70)

    return sim, (not fatal), bool(warn)


# ============================================================
# STATE (pose + joints)
# ============================================================

class RobotState:

    def __init__(self):

        self.node = rclpy.create_node("fr3_learning_prmth_monitor")

        self._lock = threading.Lock()

        self._position = np.zeros(3, dtype=float)
        self._orientation = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self._pose_stamp = None

        self._q = np.zeros(7, dtype=float)
        self._dq = np.zeros(7, dtype=float)
        self._joint_stamp = None
        self._index = None

        self.node.create_subscription(PoseStamped, POSE_TOPIC, self._pose_cb, 20)
        self.node.create_subscription(JointState, JOINT_STATE_TOPIC, self._joint_cb, 20)

    def _pose_cb(self, msg):

        p = msg.pose.position
        o = msg.pose.orientation
        q = np.array([o.x, o.y, o.z, o.w], dtype=float)

        if np.linalg.norm(q) < 1e-8:
            return

        with self._lock:
            self._position = np.array([p.x, p.y, p.z], dtype=float)
            self._orientation = q / np.linalg.norm(q)
            self._pose_stamp = time.monotonic()

    def _joint_cb(self, msg):

        names = list(msg.name)

        if self._index is None or len(self._index) != 7 or \
                max(self._index) >= len(names):
            index = []
            for jn in JOINT_NAMES:
                match = [i for i, n in enumerate(names) if n == jn or n.endswith("/" + jn)]
                if not match:
                    return
                index.append(match[0])
            self._index = index

        pos = np.array([msg.position[i] for i in self._index], dtype=float)
        if len(msg.velocity) == len(names):
            vel = np.array([msg.velocity[i] for i in self._index], dtype=float)
        else:
            vel = np.zeros(7)

        with self._lock:
            self._q = pos
            self._dq = vel
            self._joint_stamp = time.monotonic()

    # ---- pose ----
    def position(self):
        with self._lock:
            return self._position.copy()

    def orientation(self):
        with self._lock:
            return self._orientation.copy()

    def pose_age(self):
        with self._lock:
            return float("inf") if self._pose_stamp is None else time.monotonic() - self._pose_stamp

    # ---- joints ----
    def q(self):
        with self._lock:
            return self._q.copy()

    def dq(self):
        with self._lock:
            return self._dq.copy()

    def joint_age(self):
        with self._lock:
            return float("inf") if self._joint_stamp is None else time.monotonic() - self._joint_stamp

    def ready(self):
        with self._lock:
            return self._pose_stamp is not None and self._joint_stamp is not None


# ============================================================
# SAFETY MONITOR (one per move)
# ============================================================

class MoveMonitor:
    """update() returns None while everything is fine, or a reason string."""

    def __init__(self, t_start, q_start, travel_budget,
                 pos_tol=POS_TOLERANCE, ang_tol=ANG_TOLERANCE_DEG,
                 stall_window=STALL_WINDOW):

        self.q_start = np.array(q_start, dtype=float)
        self.budget = np.array(travel_budget, dtype=float)

        self.pos_tol = pos_tol
        self.ang_tol = ang_tol
        self.stall_window = stall_window

        self.best_pos = float("inf")
        self.best_ang = float("inf")

        self.window_start = t_start
        self.window_pos = None
        self.window_ang = None

        self.manip_warned = False

    def update(self, now, pos_err, ang_err_deg, pose_age, joint_age,
               q, dq_meas, dq_cmd_norm):

        # ---------- topics alive ----------
        if pose_age > POSE_TIMEOUT:
            return f"pose topic silent for {pose_age:.2f} s"
        if joint_age > JOINT_TIMEOUT:
            return f"joint_states silent for {joint_age:.2f} s"

        # ---------- joint speeds ----------
        if dq_cmd_norm is not None and dq_cmd_norm > MAX_DQ_NORM:
            return (f"IK joint speed {dq_cmd_norm:.2f} rad/s above "
                    f"{MAX_DQ_NORM:.2f} rad/s (near a singularity?)")

        j = int(np.argmax(np.abs(dq_meas)))
        if abs(dq_meas[j]) > MAX_JOINT_VEL:
            return (f"joint {j + 1} moving at {dq_meas[j]:.2f} rad/s "
                    f"(limit {MAX_JOINT_VEL:.2f})")

        # ---------- joint limits ----------
        margin, j = limit_margin(q)
        if margin < LIMIT_MARGIN:
            return (f"joint {j + 1} is {np.degrees(margin):.1f} deg from its limit "
                    f"(q = {np.degrees(q[j]):.1f} deg)")

        # ---------- singularity ----------
        m = manipulability(q)
        if m < MANIP_STOP:
            return f"manipulability {m:.3f} below {MANIP_STOP} (singularity)"
        if m < MANIP_WARN and not self.manip_warned:
            print(f"[SAFETY] WARNING: manipulability {m:.3f} is getting low")
            self.manip_warned = True

        # ---------- self-motion (base / elbow / wrist spinning) ----------
        moved = np.abs(q - self.q_start)
        over = moved - self.budget
        j = int(np.argmax(over))
        if over[j] > 0.0:
            return (f"joint {j + 1} rotated {np.degrees(moved[j]):.1f} deg in this move, "
                    f"expected at most {np.degrees(self.budget[j]):.1f} deg "
                    "(self-motion - base/elbow/wrist spinning)")

        # ---------- diverging ----------
        self.best_pos = min(self.best_pos, pos_err)
        self.best_ang = min(self.best_ang, ang_err_deg)

        if pos_err > self.best_pos + DIVERGE_POS:
            return (f"moving away from target: {pos_err * 1000:.1f} mm, "
                    f"best was {self.best_pos * 1000:.1f} mm")
        if ang_err_deg > self.best_ang + DIVERGE_ANG_DEG:
            return (f"rotating away from target: {ang_err_deg:.1f} deg, "
                    f"best was {self.best_ang:.1f} deg")

        # ---------- stalled ----------
        within_tol = pos_err < self.pos_tol and ang_err_deg < self.ang_tol

        if self.window_pos is None or within_tol:
            self.window_start = now
            self.window_pos = pos_err
            self.window_ang = ang_err_deg
            return None

        if now - self.window_start >= self.stall_window:

            pos_gain = self.window_pos - pos_err
            ang_gain = self.window_ang - ang_err_deg

            pos_needed = self.window_pos > self.pos_tol
            ang_needed = self.window_ang > self.ang_tol

            progressing = (
                (pos_needed and pos_gain >= min(STALL_MIN_POS, 0.3 * self.window_pos))
                or (ang_needed and ang_gain >= min(STALL_MIN_ANG_DEG, 0.3 * self.window_ang))
            )

            if not progressing:
                return (f"no progress in {self.stall_window:.1f} s "
                        f"(pos {pos_err * 1000:.2f} mm, angle {ang_err_deg:.1f} deg) "
                        "- blocked or in contact?")

            self.window_start = now
            self.window_pos = pos_err
            self.window_ang = ang_err_deg

        return None


# ============================================================
# DLS COMMANDER (same configuration as the return-home script)
# ============================================================

def create_robot(initial_position, initial_orientation):

    return DLSVelocityCommander(
        robot_id="fr3_learning_prmth",
        base_link="fr3_link0",
        tip_link="fr3_link8",
        joint_names=JOINT_NAMES,
        target_pos=initial_position,
        target_quat=initial_orientation,
        joint_state_topic=JOINT_STATE_TOPIC,
        velocity_command_topic=ROBOT_NS + "/joint_velocity_controller/commands",
        robot_description_topic=ROBOT_NS + "/robot_description",
        max_cartesian_vel=TRANSIT_SPEED,
        max_angular_vel=ANGULAR_SPEED,
        dt=0.01,
        damping=DLS_DAMPING
    )


# ============================================================
# HELPERS
# ============================================================

def spin_for(executor, seconds):

    t_end = time.monotonic() + seconds
    while rclpy.ok() and time.monotonic() < t_end:
        executor.spin_once(timeout_sec=0.01)


def stop_robot(robot):

    robot.custom_ds = None
    robot._zero_published = False
    robot.publish_zero_velocity()


def hold_still(robot, executor):
    """Stop, and refresh the pose/joint readings."""

    stop_robot(robot)
    time.sleep(0.2)
    spin_for(executor, 0.3)
    stop_robot(robot)


def freeze(robot, state):
    """Stop AND make the commander hold where the arm is now, so it does not
    keep driving toward an old (or deliberately overshot) target."""

    quat = FLANGE_QUAT.copy()
    if np.dot(quat, state.orientation()) < 0.0:
        quat = -quat
    robot.set_target(state.position(), quat)
    stop_robot(robot)


def read_dq_norm(robot):

    value = getattr(robot, "_last_dq_norm", None)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def recover_from_error(node, executor, timeout=10.0):

    print("\n[SAFETY] Sending error-recovery goal...")

    client = ActionClient(node, ErrorRecovery, ERROR_RECOVERY_ACTION)

    if not client.wait_for_server(timeout_sec=timeout):
        print("[SAFETY] WARNING: error-recovery action server not available.")
        return False

    goal_future = client.send_goal_async(ErrorRecovery.Goal())

    t0 = time.time()
    while not goal_future.done() and rclpy.ok():
        executor.spin_once(timeout_sec=0.01)
        if time.time() - t0 > timeout:
            print("[SAFETY] WARNING: error-recovery goal send timed out.")
            return False

    goal_handle = goal_future.result()
    if goal_handle is None or not goal_handle.accepted:
        print("[SAFETY] WARNING: error-recovery goal rejected.")
        return False

    result_future = goal_handle.get_result_async()

    t0 = time.time()
    while not result_future.done() and rclpy.ok():
        executor.spin_once(timeout_sec=0.01)
        if time.time() - t0 > timeout:
            print("[SAFETY] WARNING: error-recovery result timed out.")
            return False

    print("[SAFETY] Error recovery complete.")
    return True


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "q"


def fmt_mm(p):
    return "(" + ", ".join(f"{v * 1000:.1f}" for v in p) + ") mm"


# ============================================================
# ONE MOVE (generic: any target position)
# ============================================================

def move_to_point(robot, executor, state, target_pos, header, speed, travel_budget,
                  pos_tol=POS_TOLERANCE, ang_tol=ANG_TOLERANCE_DEG,
                  accept_pos=ACCEPT_POS, accept_ang=ACCEPT_ANG_DEG,
                  stall_window=STALL_WINDOW, timeout_extra=10.0):
    """Drive the flange to target_pos (m) at the fixed orientation.
    Returns (ok, message)."""

    target_pos = np.asarray(target_pos, dtype=float)

    start_pos = state.position()
    start_quat = state.orientation()
    q_start = state.q()

    target_quat = FLANGE_QUAT.copy()
    if np.dot(target_quat, start_quat) < 0.0:
        target_quat = -target_quat

    dist = float(np.linalg.norm(start_pos - target_pos))
    angle = quat_angle_deg(start_quat, target_quat)
    expected = max(dist / speed, np.radians(angle) / ANGULAR_SPEED)
    timeout = 2.0 * expected + timeout_extra

    print(f"\n{header} -> {fmt_mm(target_pos)}"
          f"   {dist * 1000:.1f} mm @ {speed * 1000:.0f} mm/s")

    robot.max_cartesian_vel = speed
    robot.max_angular_vel = ANGULAR_SPEED
    robot.custom_ds = None
    robot._zero_published = False

    robot.set_target(target_pos, target_quat)
    robot.reset_goal_reached()

    t0 = time.monotonic()
    monitor = MoveMonitor(t0, q_start, travel_budget,
                          pos_tol=pos_tol, ang_tol=ang_tol, stall_window=stall_window)

    last_print = t0
    goal_time = None
    inside_since = None

    while rclpy.ok():

        executor.spin_once(timeout_sec=0.005)
        now = time.monotonic()

        pos = state.position()
        quat = state.orientation()
        q = state.q()

        pos_err = float(np.linalg.norm(pos - target_pos))
        ang_err = quat_angle_deg(quat, target_quat)
        within_tol = pos_err < pos_tol and ang_err < ang_tol

        reason = monitor.update(now, pos_err, ang_err, state.pose_age(),
                                state.joint_age(), q, state.dq(), read_dq_norm(robot))
        if reason is not None:
            freeze(robot, state)
            return False, reason

        # ---------- finished? ----------
        inside_since = (inside_since or now) if within_tol else None

        if inside_since is not None and now - inside_since >= SETTLE_HOLD:
            return True, f"{pos_err * 1000:.2f} mm, {ang_err:.2f} deg"

        if robot.goal_reached():

            if goal_time is None:
                goal_time = now

            if within_tol:
                return True, f"{pos_err * 1000:.2f} mm, {ang_err:.2f} deg"

            if now - goal_time > SETTLE_TIMEOUT:
                freeze(robot, state)
                if pos_err < accept_pos and ang_err < accept_ang:
                    return True, (f"{pos_err * 1000:.2f} mm, {ang_err:.2f} deg - "
                                  "commander's own goal threshold")
                return False, (f"commander stopped {pos_err * 1000:.2f} mm / "
                               f"{ang_err:.1f} deg from the target (tolerance "
                               f"{pos_tol * 1000:.1f} mm / {ang_tol} deg)")

            robot.reset_goal_reached()   # keep it pushing toward the target

        if now - t0 > timeout:
            freeze(robot, state)
            return False, f"timeout ({timeout:.0f} s) - {pos_err * 1000:.2f} mm left"

        # ---------- progress ----------
        if now - last_print > 1.0:
            moved = np.degrees(np.abs(q - q_start))
            print(f"    t={now - t0:5.1f}s  err={pos_err * 1000:6.2f} mm {ang_err:5.1f} deg"
                  f"  |  joint travel max {moved.max():4.1f} deg (j{int(np.argmax(moved)) + 1})"
                  f"  manip {manipulability(q):.3f}")
            last_print = now

    freeze(robot, state)
    return False, "ROS shut down"


def move_to(robot, executor, state, index, travel_budget):
    """Drive the flange to WAYPOINTS[index]. Returns (ok, message)."""

    label = WAYPOINTS[index][0]
    speed = WAYPOINTS[index][4]
    header = f"[MOVE {index + 1:2d}/{len(WAYPOINTS)}] {label:<16s}"

    return move_to_point(robot, executor, state, wp_position(WAYPOINTS[index]),
                         header, speed, travel_budget)


# ============================================================
# POSTURE CHECK
# ============================================================

def posture_ok(robot, executor, state, sim, index):

    drift = np.abs(state.q() - sim["final_q"][index])
    j = int(np.argmax(drift))
    if drift[j] <= POSTURE_DRIFT_LIMIT:
        return True

    # Not retryable: continuing would only drift further
    hold_still(robot, executor)
    print("\n" + "!" * 70)
    print(f"[SAFETY] STOPPED: posture drifted - joint {j + 1} is "
          f"{np.degrees(drift[j]):.1f} deg away from the planned posture "
          f"(limit {np.degrees(POSTURE_DRIFT_LIMIT):.0f} deg).")
    print("[SAFETY] Base/elbow self-motion. Run the return-home script, "
          "then start this path again.")
    print("!" * 70)
    return False


# ============================================================
# PAUSE FOR ALIGNMENT
# ============================================================

def alignment_pause(robot, executor, state, index):

    hold_still(robot, executor)

    pos = state.position()
    q = state.q()

    print("\n" + "#" * 70)
    print(f"[PAUSE] At '{WAYPOINTS[index][0]}'  {fmt_mm(pos)}")
    print("[PAUSE] Joints (deg):", np.round(np.degrees(q), 1))
    print("[PAUSE] Robot is holding position. Align your setup now.")
    print("#" * 70)

    choice = ask("Press ENTER to continue the path, or 'q' to stop here: ")

    # The topics were not read while waiting - refresh before moving again
    spin_for(executor, 0.3)
    stop_robot(robot)

    if choice == "q":
        return False

    moved = float(np.linalg.norm(state.position() - pos))
    if moved > 0.002:
        print(f"[PAUSE] NOTE: robot moved {moved * 1000:.1f} mm during the pause; "
              "it will correct on the next move.")

    return True


# ============================================================
# PRESS + SLIDE CYCLE
# ============================================================

def nudge(robot, executor, state, target, speed, label):
    """Straight move of a few mm to `target`, stopped by THIS script when the
    measured position reaches it (not by the commander's goal deadband).
    Returns (status, message) with status 'ok', 'stalled' or 'fault'."""

    target = np.asarray(target, dtype=float)
    start = state.position()
    delta = target - start
    dist = float(np.linalg.norm(delta))

    print(f"    {label:<20s} -> {fmt_mm(target)}   "
          f"{dist * 1000:.2f} mm @ {speed * 1000:.0f} mm/s")

    if dist <= NUDGE_STOP:
        return "ok", "already there"

    u = delta / dist

    quat = FLANGE_QUAT.copy()
    if np.dot(quat, state.orientation()) < 0.0:
        quat = -quat

    robot.max_cartesian_vel = speed
    robot.max_angular_vel = ANGULAR_SPEED
    robot.custom_ds = None
    robot._zero_published = False

    # Aim past the real target so the commander's deadband never stops it early
    robot.set_target(target + u * NUDGE_LEAD, quat)
    robot.reset_goal_reached()

    t0 = time.monotonic()
    monitor = MoveMonitor(t0, state.q(), MICRO_BUDGET, stall_window=float("inf"))
    timeout = 3.0 * dist / speed + PRESS_TIMEOUT_EXTRA

    win_t, win_rem = t0, dist

    while rclpy.ok():

        executor.spin_once(timeout_sec=0.002)
        now = time.monotonic()

        pos = state.position()
        err = target - pos
        rem = float(np.dot(err, u))                  # still to go along the move
        lateral = float(np.linalg.norm(err - rem * u))
        moved = dist - rem

        # ---------- arrived: stop here ourselves ----------
        if rem <= NUDGE_STOP:
            freeze(robot, state)
            return "ok", f"moved {moved * 1000:.2f} of {dist * 1000:.2f} mm"

        # ---------- safety ----------
        reason = monitor.update(now, float(np.linalg.norm(err)),
                                quat_angle_deg(state.orientation(), quat),
                                state.pose_age(), state.joint_age(),
                                state.q(), state.dq(), read_dq_norm(robot))
        if reason is None and lateral > NUDGE_LATERAL_MAX:
            reason = f"tip drifted {lateral * 1000:.2f} mm off the straight line"
        if reason is None and now - t0 > timeout:
            reason = f"timeout ({timeout:.0f} s) - {rem * 1000:.2f} mm left"
        if reason is not None:
            freeze(robot, state)
            return "fault", reason

        # ---------- blocked (contact)? ----------
        if now - win_t >= NUDGE_STALL_WINDOW:
            if win_rem - rem < NUDGE_STALL_MIN:
                freeze(robot, state)
                return "stalled", (f"blocked after {moved * 1000:.2f} mm, "
                                   f"{rem * 1000:.2f} mm short of the target")
            win_t, win_rem = now, rem

    freeze(robot, state)
    return "fault", "ROS shut down"


def press_step(robot, executor, state, target, speed, label, origin, allow_stall):
    """nudge() plus the stop / recover prompt on failure.
    Returns 'ok', 'stalled' (only if allow_stall) or 'abort'."""

    while True:

        status, msg = nudge(robot, executor, state, target, speed, label)

        if status == "ok":
            print(f"        reached ({msg})")
            return "ok"

        if status == "stalled" and allow_stall:
            print(f"        {msg}")
            return "stalled"

        hold_still(robot, executor)

        print("\n" + "!" * 70)
        print("[SAFETY] STOPPED during press cycle:", msg)
        print("[SAFETY] Position:", fmt_mm(state.position()),
              f"  ({(origin[2] - state.position()[2]) * 1000:.2f} mm below hover)")
        print("!" * 70)

        choice = ask("'r' = recover errors and retry, "
                     "'l' = recover errors, lift back to hover and stop, "
                     "anything else = stop here: ")
        spin_for(executor, 0.3)

        if choice not in ("r", "l"):
            return "abort"

        recover_from_error(state.node, executor)
        spin_for(executor, 0.3)

        if choice == "l":
            if np.allclose(target, origin, atol=1e-6):
                continue        # this already was the lift - just retry it
            press_step(robot, executor, state, origin, LIFT_SPEED,
                       "lift to hover", origin, allow_stall=False)
            return "abort"

        # 'r' -> loop and retry the same step


def fine_position(robot, executor, state, index):
    """The grid move stops within ~1 mm. Creep the rest of the way so every
    press starts from the same hover point. Returns False to stop the run."""

    target = wp_position(WAYPOINTS[index])

    hold_still(robot, executor)
    off = float(np.linalg.norm(target - state.position()))
    if off <= FINE_TOL:
        return True

    print(f"    fine positioning ({off * 1000:.2f} mm off)")
    result = press_step(robot, executor, state, target, PRESS_SPEED,
                        "fine position", target, allow_stall=True)

    if result == "stalled":
        print("    NOTE: blocked while fine positioning - "
              "the current position is used as the hover point.")

    return result != "abort"


def press_prompt(robot, executor, depth, measured_mm, note=""):
    """Ask whether the press registered. Returns 'yes', 'deeper', 'skip' or 'stop'."""

    while True:

        ans = ask(f"[PRESS] {depth * 1000:.0f} mm down "
                  f"(measured {measured_mm:.2f} mm{note}). "
                  "Press registered?  ENTER = yes | n = 1 mm deeper | "
                  "s = lift & skip point | q = lift & stop: ")

        # The topics were not read while waiting - refresh before moving again
        spin_for(executor, 0.3)
        stop_robot(robot)

        if ans in ("", "y", "yes"):
            return "yes"
        if ans in ("n", "no"):
            return "deeper"
        if ans == "s":
            return "skip"
        if ans == "q":
            return "stop"

        print("    Not understood - press ENTER, or type n / s / q.")


def press_cycle(robot, executor, state, index):
    """Step down from the hover point until the user confirms the press,
    then slide +/- along SHEAR_AXIS and lift back to hover.
    Returns (status, measured_depth_m) with status 'done', 'skipped' or 'abort'."""

    label = WAYPOINTS[index][0]

    hold_still(robot, executor)
    origin = state.position()      # actual hover point: every press move is relative to it

    axis = SHEAR_AXIS / np.linalg.norm(SHEAR_AXIS)
    axis_name = "xyz"[int(np.argmax(np.abs(axis)))]
    shear = axis * SHEAR_DISTANCE

    max_steps = int(round(MAX_PRESS_DEPTH / PRESS_STEP))

    print("\n" + "-" * 70)
    print(f"[PRESS] '{label}' from {fmt_mm(origin)} - stepping down "
          f"{PRESS_STEP * 1000:.0f} mm at a time (max {MAX_PRESS_DEPTH * 1000:.0f} mm)")
    print("-" * 70)

    def lift():
        return press_step(robot, executor, state, origin, LIFT_SPEED,
                          "lift to hover", origin, allow_stall=False) == "ok"

    steps = 0

    # ---------------- step down until registered ----------------
    while True:

        if steps >= max_steps:
            print(f"\n[PRESS] Reached the {MAX_PRESS_DEPTH * 1000:.0f} mm depth limit "
                  "without a registered press. Lifting.")
            if not lift():
                return "abort", None
            hold_still(robot, executor)
            choice = ask("ENTER = skip this point and continue, 'q' = stop: ")
            spin_for(executor, 0.3)
            stop_robot(robot)
            return ("abort", None) if choice == "q" else ("skipped", None)

        steps += 1
        depth = steps * PRESS_STEP
        target = origin + np.array([0.0, 0.0, -depth])

        result = press_step(robot, executor, state, target, PRESS_SPEED,
                            f"down to {depth * 1000:.0f} mm", origin, allow_stall=True)
        if result == "abort":
            return "abort", None

        hold_still(robot, executor)
        measured = origin[2] - state.position()[2]
        note = ", BLOCKED before reaching it - contact?" if result == "stalled" else ""

        answer = press_prompt(robot, executor, depth, measured * 1000.0, note)

        if answer == "deeper":
            continue

        if answer in ("skip", "stop"):
            if not lift() or answer == "stop":
                return "abort", None
            return "skipped", None

        break   # "yes"

    # ---------------- slide (Dobot shear cycle) ----------------
    centre = state.position()      # slide around where the tip actually is

    print(f"\n[SHEAR] Press registered at {measured * 1000:.2f} mm. "
          f"Sliding +/-{SHEAR_DISTANCE * 1000:.1f} mm in {axis_name} "
          f"({SHEAR_CYCLES} cycle{'s' if SHEAR_CYCLES != 1 else ''}).")

    for _ in range(SHEAR_CYCLES):
        for name, offset in ((f"+{axis_name} slide", shear),
                             ("back to centre", 0.0 * shear),
                             (f"-{axis_name} slide", -shear),
                             ("back to centre", 0.0 * shear)):
            if press_step(robot, executor, state, centre + offset, PRESS_SPEED,
                          name, origin, allow_stall=False) != "ok":
                return "abort", measured

    # ---------------- lift ----------------
    if not lift():
        return "abort", measured

    return "done", measured


# ============================================================
# RUN THE PATH
# ============================================================

def run_path(robot, executor, state, sim, results):

    i = 0

    while i < len(WAYPOINTS):

        budget = sim["travel"][i] * TRAVEL_SCALE + TRAVEL_MARGIN

        ok, msg = move_to(robot, executor, state, i, budget)

        if ok:
            print(f"    reached ({msg})")

            if not posture_ok(robot, executor, state, sim, i):
                return False

            # Press points: creep the last <1 mm so every press starts from
            # the same hover point (done BEFORE the alignment pause, so you
            # align to the exact position the presses will start from).
            if WAYPOINTS[i][5] or WAYPOINTS[i][6]:
                if not fine_position(robot, executor, state, i):
                    print("[PROGRAM] Stopped during fine positioning.")
                    return False

            if WAYPOINTS[i][5]:
                if not alignment_pause(robot, executor, state, i):
                    print("[PROGRAM] Stopped by user at the align point.")
                    return False

            if WAYPOINTS[i][6]:
                status, depth = press_cycle(robot, executor, state, i)
                results.append((WAYPOINTS[i][0], status, depth))

                if status == "abort":
                    print("[PROGRAM] Press cycle stopped.")
                    return False

                # Back at the hover point - same posture check as before
                if not posture_ok(robot, executor, state, sim, i):
                    return False

            i += 1
            continue

        # ---------------- failed move ----------------
        hold_still(robot, executor)

        print("\n" + "!" * 70)
        print("[SAFETY] STOPPED:", msg)
        print("[SAFETY] Position:", fmt_mm(state.position()),
              "  joints (deg):", np.round(np.degrees(state.q()), 1))
        print("!" * 70)

        choice = ask("'r' = recover errors and retry this move, anything else = quit: ")
        spin_for(executor, 0.3)

        if choice != "r":
            return False

        recover_from_error(state.node, executor)
        spin_for(executor, 0.3)

        # Fresh prediction for the retried move from where the arm is now
        sim["travel"][i] = simulate_path(state.q(), [WAYPOINTS[i]])["travel"][0]

    return True


# ============================================================
# CLEANUP
# ============================================================

def cleanup(executor, state, robot=None):

    print("\n[CLEANUP] Stopping all velocity commands...")

    if robot is not None:
        for action in (
            lambda: stop_robot(robot),
            lambda: executor.remove_node(robot),
            robot.destroy_node,
        ):
            try:
                action()
            except Exception:
                pass

    for action in (
        lambda: executor.remove_node(state.node),
        state.node.destroy_node,
    ):
        try:
            action()
        except Exception:
            pass


# ============================================================
# MAIN
# ============================================================

def main():

    rclpy.init()

    print("\n" + "=" * 70)
    print(" All OK? Calm down Pramath.... Dont forget to breathe")
    print("=" * 70)

    state = RobotState()
    executor = MultiThreadedExecutor()
    executor.add_node(state.node)

    robot = None

    try:

        print("\n[INIT] Waiting for pose and joint states...")

        t0 = time.time()
        while time.time() - t0 < 5.0 and rclpy.ok():
            executor.spin_once(timeout_sec=0.01)
            if state.ready():
                break

        if not state.ready():
            print("[ERROR] No data on", POSE_TOPIC, "and/or", JOINT_STATE_TOPIC)
            return

        spin_for(executor, 0.2)

        q0 = state.q()
        print("[INIT] Current position :", fmt_mm(state.position()))
        print("[INIT] Current joints   :", np.round(np.degrees(q0), 1), "deg")

        fk_err = np.linalg.norm(fk(q0)[:3, 3] - state.position())
        if fk_err > 0.005:
            print(f"[INIT] WARNING: FK of the joint states is {fk_err * 1000:.1f} mm from "
                  "the pose topic - the pose topic may not be fr3_link8. Check before running.")

        print("\n[INIT] Path:")
        for k, wp in enumerate(WAYPOINTS):
            tags = []
            if wp[5]:
                tags.append("PAUSE for alignment")
            if wp[6]:
                tags.append("PRESS + SLIDE")
            tag = ("   <-- " + ", ".join(tags)) if tags else ""
            print(f"   {k + 1:2d}. {wp[0]:<16s} ({wp[1]:6.1f}, {wp[2]:6.1f}, {wp[3]:6.1f}) mm{tag}")

        print(f"\n[INIT] Press: {PRESS_STEP * 1000:.0f} mm steps, max "
              f"{MAX_PRESS_DEPTH * 1000:.0f} mm, slide +/-{SHEAR_DISTANCE * 1000:.1f} mm "
              f"along {np.round(SHEAR_AXIS, 2)}, {PRESS_SPEED * 1000:.0f} mm/s")

        sim, ok, has_warnings = preflight(q0)

        if not ok:
            print("[PROGRAM] Not starting. Move the robot HOME first and try again.")
            return

        prompt = ("\nThere are warnings above. Type 'yes' to start anyway, anything else to abort: "
                  if has_warnings else
                  "\nPress ENTER to start the path, or 'q' to abort: ")
        choice = ask(prompt)

        if (has_warnings and choice != "yes") or (not has_warnings and choice == "q"):
            print("[PROGRAM] Aborted by user.")
            return

        # Re-read: the arm may have moved while waiting for input
        spin_for(executor, 0.2)

        if np.max(np.abs(state.q() - q0)) > np.radians(2.0):
            print("[PROGRAM] Robot moved since the check. Re-run the script.")
            return

        robot = create_robot(state.position(), state.orientation())
        executor.add_node(robot)

        recover_from_error(state.node, executor)

        results = []
        done = run_path(robot, executor, state, sim, results)

        hold_still(robot, executor)

        print("\n" + "=" * 70)
        print("[PROGRAM] PATH COMPLETE" if done else "[PROGRAM] PATH NOT COMPLETED")
        print("[PROGRAM] Final position:", fmt_mm(state.position()))
        print("[PROGRAM] Final joints  :", np.round(np.degrees(state.q()), 1), "deg")

        if results:
            print("\n[PROGRAM] Press summary:")
            for label, status, depth in results:
                d = "-" if depth is None else f"{depth * 1000:.2f} mm (measured)"
                print(f"   {label:<16s} {status:<8s} press depth {d}")

        print("=" * 70)

    except KeyboardInterrupt:
        print("\n[USER] Ctrl+C received.")

    except Exception as e:
        print("\n[ERROR] Exception:", repr(e))

    finally:
        cleanup(executor, state, robot=robot)

        if rclpy.ok():
            rclpy.shutdown()

        print("\n[PROGRAM] Finished.")


if __name__ == "__main__":
    main()