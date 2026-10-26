import os
import sys
import time
import threading

import numpy as np

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.action import ActionClient

from geometry_msgs.msg import PoseStamped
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

ERROR_RECOVERY_ACTION = ROBOT_NS + "/action_server/error_recovery"


# ============================================================
# SPEEDS
# ============================================================

HOME_SPEED = 0.03          # m/s   Cartesian speed cap (DLS commander)
HOME_ANGULAR_SPEED = 0.10  # rad/s angular speed cap (DLS commander)
DLS_DAMPING = 0.05


# ============================================================
# GOAL TOLERANCE (for the settle check and final report)
# ============================================================

POS_TOLERANCE = 0.005      # m
ANG_TOLERANCE_DEG = 3.0    # deg

SETTLE_TIMEOUT = 3.0       # s   extra time after goal_reached to get within tolerance


# ============================================================
# SAFETY
# ============================================================

POSE_TIMEOUT = 0.2         # s     stop if the pose topic goes quiet this long

# Diverging: stop if the error grows this much beyond the best value seen
DIVERGE_POS = 0.02         # m     (2 cm)
DIVERGE_ANG_DEG = 10.0     # deg

# Stalled: stop if the error has not improved by at least this much
# within STALL_WINDOW seconds (while still outside tolerance)
STALL_WINDOW = 3.0         # s
STALL_MIN_POS = 0.002      # m     (2 mm)
STALL_MIN_ANG_DEG = 1.0    # deg

# IK joint speed: stop if the commander's joint velocity norm exceeds this
# (DLS can ask for very fast joint motion near singularities)
MAX_DQ_NORM = 1.0          # rad/s

LARGE_ROTATION_WARN_DEG = 90.0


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


# ============================================================
# HOME POSE
# ============================================================

HOME_POS = np.array(
    [
        0.3074074157687647,
        -0.0019513196439225823,
        0.588649434842815
    ],
    dtype=float
)

# Gripper-tip orientation measured at home (/NS_1/tool_end_effector_pose)
TOOL_HOME_QUAT = np.array(
    [
        0.9999892034381826,
        -0.004130895035316344,
        -0.0005002675324319808,
        0.0020684403961054496
    ],
    dtype=float
)

# Franka Hand is mounted at -45° yaw on fr3_link8, so flange = tool * Rz(+45°)
HAND_YAW_OFFSET_DEG = 45.0

HOME_QUAT = quat_normalize(
    quat_mul(TOOL_HOME_QUAT, quat_about_z(HAND_YAW_OFFSET_DEG))
)
# ≈ [0.922, -0.387, 0.000, 0.002]


# ============================================================
# SAFETY MONITOR
# ============================================================

class SafetyMonitor:
    """Watches the pose error during the move. update() returns None while
    everything is fine, or a reason string when the robot must stop."""

    def __init__(self, t_start):

        self.best_pos = float("inf")
        self.best_ang = float("inf")

        # Error at the start of the current stall window
        self.window_start = t_start
        self.window_pos = None
        self.window_ang = None

    def update(self, now, pos_err, ang_err_deg, pose_age, dq_norm=None):

        # ---------- pose topic alive ----------
        if pose_age > POSE_TIMEOUT:
            return (f"pose topic silent for {pose_age:.2f} s "
                    f"(limit {POSE_TIMEOUT:.2f} s)")

        # ---------- IK joint speed ----------
        if dq_norm is not None and dq_norm > MAX_DQ_NORM:
            return (f"IK joint speed {dq_norm:.2f} rad/s above "
                    f"{MAX_DQ_NORM:.2f} rad/s (near a singularity?)")

        # ---------- diverging ----------
        self.best_pos = min(self.best_pos, pos_err)
        self.best_ang = min(self.best_ang, ang_err_deg)

        if pos_err > self.best_pos + DIVERGE_POS:
            return (f"moving away from home: position error "
                    f"{pos_err * 1000:.1f} mm, best was "
                    f"{self.best_pos * 1000:.1f} mm")

        if ang_err_deg > self.best_ang + DIVERGE_ANG_DEG:
            return (f"rotating away from home: angle error "
                    f"{ang_err_deg:.1f}°, best was {self.best_ang:.1f}°")

        # ---------- stalled ----------
        within_tol = pos_err < POS_TOLERANCE and ang_err_deg < ANG_TOLERANCE_DEG

        if self.window_pos is None or within_tol:
            self.window_start = now
            self.window_pos = pos_err
            self.window_ang = ang_err_deg
            return None

        if now - self.window_start >= STALL_WINDOW:

            pos_gain = self.window_pos - pos_err
            ang_gain = self.window_ang - ang_err_deg

            pos_needed = self.window_pos > POS_TOLERANCE
            ang_needed = self.window_ang > ANG_TOLERANCE_DEG

            progressing = (
                (pos_needed and pos_gain >= STALL_MIN_POS)
                or (ang_needed and ang_gain >= STALL_MIN_ANG_DEG)
            )

            if not progressing:
                return (f"no progress in {STALL_WINDOW:.0f} s "
                        f"(pos {pos_err * 1000:.1f} mm, angle {ang_err_deg:.1f}°)")

            self.window_start = now
            self.window_pos = pos_err
            self.window_ang = ang_err_deg

        return None


# ============================================================
# POSE LOGGER
# ============================================================

class PoseLogger:

    def __init__(self):

        self.node = rclpy.create_node("fr3_return_home_pose_logger")

        self._lock = threading.Lock()
        self._position = np.zeros(3, dtype=float)
        self._orientation = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self._stamp = None

        self.node.create_subscription(
            PoseStamped,
            POSE_TOPIC,
            self._callback,
            20
        )

    def _callback(self, msg):

        p = msg.pose.position
        o = msg.pose.orientation

        q = np.array([o.x, o.y, o.z, o.w], dtype=float)

        if np.linalg.norm(q) < 1e-8:
            return  # ignore invalid orientations

        with self._lock:
            self._position = np.array([p.x, p.y, p.z], dtype=float)
            self._orientation = q / np.linalg.norm(q)
            self._stamp = time.monotonic()

    def get_position(self):
        with self._lock:
            return self._position.copy()

    def get_orientation(self):
        with self._lock:
            return self._orientation.copy()

    def has_pose(self):
        with self._lock:
            return self._stamp is not None

    def age(self):
        with self._lock:
            if self._stamp is None:
                return float("inf")
            return time.monotonic() - self._stamp


# ============================================================
# CREATE DLS (same configuration as the snap-fit script)
# ============================================================

def create_robot(initial_position, initial_orientation):

    return DLSVelocityCommander(

        robot_id="fr3_return_home",

        base_link="fr3_link0",

        tip_link="fr3_link8",

        joint_names=[
            "fr3_joint1",
            "fr3_joint2",
            "fr3_joint3",
            "fr3_joint4",
            "fr3_joint5",
            "fr3_joint6",
            "fr3_joint7"
        ],

        target_pos=initial_position,

        target_quat=initial_orientation,

        joint_state_topic="/NS_1/franka/joint_states",

        velocity_command_topic="/NS_1/joint_velocity_controller/commands",

        robot_description_topic="/NS_1/robot_description",

        max_cartesian_vel=HOME_SPEED,

        max_angular_vel=HOME_ANGULAR_SPEED,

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


def read_dq_norm(robot):
    """Joint velocity norm from the commander, if it exposes one."""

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


def confirm_start():

    print("\nPress ENTER to move to HOME, or 'q' to abort.")

    try:
        choice = input("Your choice: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False

    return choice != "q"


# ============================================================
# MOVE HOME
# ============================================================

def move_home(robot, executor, logger):

    # ---------- plan from a FRESH pose ----------
    spin_for(executor, 0.2)

    if logger.age() > POSE_TIMEOUT:
        print("[ERROR] No fresh pose before starting the move.")
        return False

    start_pos = logger.get_position()
    start_quat = logger.get_orientation()

    # Pick the sign of HOME_QUAT that is closest to the current orientation,
    # so the commander always takes the short way round.
    target_quat = HOME_QUAT.copy()
    if np.dot(target_quat, start_quat) < 0.0:
        target_quat = -target_quat

    dist = float(np.linalg.norm(start_pos - HOME_POS))
    angle_deg = quat_angle_deg(start_quat, target_quat)

    # Timeout scales with how far the robot has to go
    expected = max(dist / HOME_SPEED, np.radians(angle_deg) / HOME_ANGULAR_SPEED)
    timeout = 2.0 * expected + 15.0

    print("\n" + "=" * 70)
    print("[HOME] MOVING FR3 TO HOME (DLS IK)")
    print("=" * 70)
    print("[HOME] Start position    :", np.round(start_pos, 6))
    print("[HOME] Target position   :", np.round(HOME_POS, 6))
    print("[HOME] Target orientation:", np.round(target_quat, 6))
    print(f"[HOME] To cover          : {dist * 1000.0:.1f} mm, {angle_deg:.1f}°")
    print(f"[HOME] Timeout           : {timeout:.1f} s")
    print("=" * 70)

    robot.max_cartesian_vel = HOME_SPEED
    robot.max_angular_vel = HOME_ANGULAR_SPEED
    robot.custom_ds = None
    robot._zero_published = False

    robot.set_target(HOME_POS, target_quat)
    robot.reset_goal_reached()

    t0 = time.monotonic()
    monitor = SafetyMonitor(t0)

    last_print = 0.0
    goal_time = None
    aborted = False

    # --------------------------------------------------------
    # Move, then settle until within tolerance
    # --------------------------------------------------------

    while rclpy.ok():

        executor.spin_once(timeout_sec=0.005)

        now = time.monotonic()

        pos = logger.get_position()
        quat = logger.get_orientation()

        pos_err = float(np.linalg.norm(pos - HOME_POS))
        ang_err = quat_angle_deg(quat, target_quat)
        within_tol = pos_err < POS_TOLERANCE and ang_err < ANG_TOLERANCE_DEG

        # ---------- safety ----------
        reason = monitor.update(
            now, pos_err, ang_err, logger.age(), read_dq_norm(robot)
        )

        if reason is not None:
            stop_robot(robot)
            print("\n" + "!" * 70)
            print("[SAFETY] STOPPED:", reason)
            print("!" * 70)
            aborted = True
            break

        # ---------- finished? ----------
        if robot.goal_reached():

            if goal_time is None:
                goal_time = now

            if within_tol:
                break

            if now - goal_time > SETTLE_TIMEOUT:
                print("[HOME] WARNING: commander reports goal reached, "
                      "but pose is still outside tolerance.")
                break

            # Commander says done but we're outside tolerance: keep it active
            robot.reset_goal_reached()

        if now - t0 > timeout:
            print("[HOME] WARNING: timeout before reaching home.")
            break

        # ---------- progress ----------
        if now - last_print > 1.0:

            dq = read_dq_norm(robot)
            dq_txt = f"  |dq|={dq:5.3f} rad/s" if dq is not None else ""

            print(
                f"[HOME] t={now - t0:5.1f}s"
                f"  pos err={pos_err * 1000.0:7.1f} mm"
                f"  ang err={ang_err:6.1f}°"
                f"{dq_txt}"
            )

            last_print = now

    stop_robot(robot)
    time.sleep(0.3)

    # Spin briefly so the pose logger has the latest pose
    spin_for(executor, 0.3)
    stop_robot(robot)

    final_pos = logger.get_position()
    final_quat = logger.get_orientation()

    pos_err = float(np.linalg.norm(final_pos - HOME_POS))
    ang_err = quat_angle_deg(final_quat, target_quat)

    reached = (not aborted) and pos_err < POS_TOLERANCE and ang_err < ANG_TOLERANCE_DEG

    print("\n" + "=" * 70)
    print("[HOME] FINAL STATE")
    print("=" * 70)
    print("[HOME] Final position   :", np.round(final_pos, 6))
    print("[HOME] Final orientation:", np.round(final_quat, 6))
    print(f"[HOME] Position error   : {pos_err * 1000.0:.2f} mm")
    print(f"[HOME] Orientation error: {ang_err:.2f}°")

    if aborted:
        status = "SAFETY STOP"
    elif reached:
        status = "HOME REACHED"
    else:
        status = "NOT AT HOME"

    print("[HOME] STATUS           :", status)
    print("=" * 70)

    return reached


# ============================================================
# CLEANUP
# ============================================================

def cleanup(executor, logger, robot=None):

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
        lambda: executor.remove_node(logger.node),
        logger.node.destroy_node,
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
    print(" FR3 RETURN HOME v4 (DLS IK + safety checks)")
    print("=" * 70)

    logger = PoseLogger()
    executor = MultiThreadedExecutor()
    executor.add_node(logger.node)

    robot = None

    try:

        # ---------------- current pose ----------------
        print("\n[INIT] Waiting for current FR3 pose...")

        t0 = time.time()
        while time.time() - t0 < 5.0 and rclpy.ok():
            executor.spin_once(timeout_sec=0.01)
            if logger.has_pose():
                break

        if not logger.has_pose():
            print("[ERROR] Current FR3 pose not received on", POSE_TOPIC)
            return

        start_pos = logger.get_position()
        start_quat = logger.get_orientation()

        angle0 = quat_angle_deg(start_quat, HOME_QUAT)

        print("\n[INIT] Current position   :", np.round(start_pos, 6))
        print("[INIT] Current orientation:", np.round(start_quat, 6))
        print("[INIT] Home position      :", np.round(HOME_POS, 6))
        print("[INIT] Home orientation   :", np.round(HOME_QUAT, 6))
        print(
            f"[INIT] Distance to home   : "
            f"{np.linalg.norm(start_pos - HOME_POS) * 1000.0:.1f} mm, "
            f"{angle0:.1f}°"
        )

        if angle0 > LARGE_ROTATION_WARN_DEG:
            print(f"[INIT] WARNING: large rotation ({angle0:.0f}°). "
                  "Watch the wrist and keep a hand on the E-stop.")

        if not confirm_start():
            print("[PROGRAM] Aborted by user.")
            return

        # ---------------- robot ----------------
        # Re-read the pose: the arm may have moved while waiting for ENTER
        spin_for(executor, 0.2)

        robot = create_robot(logger.get_position(), logger.get_orientation())
        executor.add_node(robot)

        recover_from_error(logger.node, executor)

        # ---------------- move ----------------
        move_home(robot, executor, logger)

    except KeyboardInterrupt:
        print("\n[USER] Ctrl+C received.")

    except Exception as e:
        print("\n[ERROR] Exception:", repr(e))

    finally:
        cleanup(executor, logger, robot=robot)

        if rclpy.ok():
            rclpy.shutdown()

        print("\n[PROGRAM] Finished.")


if __name__ == "__main__":
    main()