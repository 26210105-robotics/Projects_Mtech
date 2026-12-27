"""Moving both arms and their grippers.

Motion: Debojit's DLSVelocityCommander (~/Debojit_WS/RC-DS/utils/dls_velocity_commander.py, imported
read-only), the same controller heal_eye_in_hand/motion.py and the RC-DS Franka scripts use:
HEAL  base_link -> end-effector  on /velocity_controller/commands
FR3   fr3_link0 -> fr3_hand_tcp  on /NS_1/joint_velocity_controller/commands
Every move blocks, ends with zero joint velocity, and returns True only when the goal was reached.

Grippers: HEAL Dynamixel through /gripper_controller/command (addverb_cobot_msgs/srv/Gripper, binary
open/closed), Franka through the franka_msgs Move / Grasp actions under /NS_1/franka_gripper.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .common import expand, make_T, pos_quat
from .plan import line_twist, Creep


def _dls_class(rc_ds_path: str):
    root = expand(rc_ds_path)
    if root not in sys.path:
        sys.path.insert(0, root)
    from utils.dls_velocity_commander import DLSVelocityCommander  # noqa: E402
    return DLSVelocityCommander


class Arm:
    """One robot: FK of its goal link (KDL from the live robot_description) and blocking moves."""

    def __init__(self, executor, node: Node, cfg: dict, which: str):
        assert which in ("heal", "franka")
        self.ex, self.node, self.which = executor, node, which
        self.c = cfg[which]
        self.rc_ds = cfg["heal"]["rc_ds_path"]
        self.base = self.c["base_link"]
        self.tip = self.c["ee_link"] if which == "heal" else self.c["tcp_link"]
        self._q = None
        self._chain = None
        node.create_subscription(JointState, self.c["joint_states_topic"], self._js, 10)

    # ----------------------------------------------------------------- state
    def _js(self, m: JointState):
        d = dict(zip(m.name, m.position))
        if all(n in d for n in self.c["joint_names"]):
            self._q = np.array([d[n] for n in self.c["joint_names"]], float)

    def _build_chain(self):
        import PyKDL as kdl
        from kdl_parser_py.urdf import treeFromUrdfModel
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        from urdf_parser_py.urdf import URDF
        got = {}
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        sub = self.node.create_subscription(String, self.c["robot_description_topic"],
                                            lambda m: got.setdefault("x", m.data), qos)
        t0 = time.monotonic()
        while "x" not in got:
            self.ex.spin_once(timeout_sec=0.05)
            if time.monotonic() - t0 > 10:
                raise RuntimeError(f"no {self.c['robot_description_topic']}")
        self.node.destroy_subscription(sub)
        model = URDF.from_xml_string(got["x"])
        jl = {j.name: j.limit for j in model.joints}
        self.limits = np.array([[jl[n].lower, jl[n].upper] for n in self.c["joint_names"]], float)
        ok, tree = treeFromUrdfModel(model)
        if not ok:
            raise RuntimeError("kdl tree failed")
        self._chain = tree.getChain(self.base, self.tip)
        self._fk = kdl.ChainFkSolverPos_recursive(self._chain)
        self._kdl = kdl

    def joints(self, timeout_s=5.0) -> np.ndarray:
        t0 = time.monotonic()
        while self._q is None:
            self.ex.spin_once(timeout_sec=0.05)
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError(f"no joint states on {self.c['joint_states_topic']}")
        return self._q.copy()

    def T_of(self, q) -> np.ndarray:
        """Pose of the goal link in this robot's base for the given joints (URDF FK)."""
        if self._chain is None:
            self._build_chain()
        a, f = self._kdl.JntArray(len(q)), self._kdl.Frame()
        for i, v in enumerate(q):
            a[i] = float(v)
        self._fk.JntToCart(a, f)
        return make_T(np.array([[f.M[i, j] for j in range(3)] for i in range(3)]), [f.p[0], f.p[1], f.p[2]])

    def T_base_tip(self) -> np.ndarray:
        """Current pose of the goal link in this robot's base, from the joint states + URDF."""
        if self._chain is None:
            self._build_chain()
        q = self.joints()
        # spin a little so the joint state is fresh
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.1:
            self.ex.spin_once(timeout_sec=0.01)
        q = self._q.copy()
        kdl = self._kdl
        jq = kdl.JntArray(len(q))
        for i, v in enumerate(q):
            jq[i] = float(v)
        f = kdl.Frame()
        self._fk.JntToCart(jq, f)
        R = np.array([[f.M[i, j] for j in range(3)] for i in range(3)])
        return make_T(R, [f.p[0], f.p[1], f.p[2]])

    def ik_path(self, T_base_list, margin_rad=0.1):
        """IK for each goal in turn, each seeded with the previous solution (starting from the current joints),
        roughly the branch the velocity controller follows. Returns [(q, [1-based joints within margin of
        a limit] or None if IK failed)]."""
        if self._chain is None:
            self._build_chain()
        kdl = self._kdl
        ik = kdl.ChainIkSolverPos_LMA(self._chain, 1e-6, 2000)
        seed, out = self.joints(), []
        for T in T_base_list:
            F = kdl.Frame(kdl.Rotation(*np.asarray(T)[:3, :3].ravel().tolist()), kdl.Vector(*np.asarray(T)[:3, 3]))
            qi, qo = kdl.JntArray(len(seed)), kdl.JntArray(len(seed))
            for i, v in enumerate(seed):
                qi[i] = float(v)
            if ik.CartToJnt(qi, F, qo) < 0:
                out.append((None, None))
                continue
            q = np.array([qo[i] for i in range(len(seed))])
            bad = [i + 1 for i in range(len(q))
                   if q[i] < self.limits[i, 0] + margin_rad or q[i] > self.limits[i, 1] - margin_rad]
            out.append((q, bad))
            seed = q
        return out

    # ----------------------------------------------------------------- motion
    def move(self, T_base_goal: np.ndarray, *, lin: float, ang: float, timeout_s: float, damping: float,
             pos_tol: float | None = None, stall_s: float = 1.5, stall_mm: float = 1.5, stall_deg: float = 1.0,
             straight: bool = False, creep: bool = False, log=print) -> bool:
        """Blocking move. Stops (False) on timeout, or on a STALL: the tip got less than stall_mm closer to
        the goal AND turned less than stall_deg closer to the goal orientation in stall_s while still > 3 mm
        away - the arm is pressing on something (table, part).
        Position progress only, no effort sensing. Ctrl-C also stops it with zero velocity."""
        DLS = _dls_class(self.rc_ds)
        p, q = pos_quat(T_base_goal)
        kw = dict(
            robot_id=f"ppa_{self.which}", base_link=self.base, tip_link=self.tip,
            joint_names=list(self.c["joint_names"]),
            target_pos=[float(v) for v in p], target_quat=[float(v) for v in q],
            joint_state_topic=self.c["joint_states_topic"],
            velocity_command_topic=self.c["velocity_command_topic"],
            robot_description_topic=self.c["robot_description_topic"], ee_pose_topic=None,
            max_cartesian_vel=float(lin), max_angular_vel=float(ang), dt=0.01, damping=float(damping))
        if self.which == "heal":   # HEAL safety options, as heal_eye_in_hand/motion.py
            kw.update(enable_output_slew=True, output_rel_step_limit=0.01, softstart_sec=1.0)
        else:
            # 2026-12-15: libfranka aborted a carry move (lift -> present_high) by reflex with
            # "joint_motion_generator_acceleration_discontinuity": an unsmoothed jump in the 100 Hz velocity command.
            # Same smoothing as HEAL: soft start + at most 0.01 rad/s change per 10 ms tick (1 rad/s^2).
            kw.update(enable_output_slew=True, output_rel_step_limit=0.01, softstart_sec=0.5)
        line = None
        if straight:
            # 2026-12-15 (user): HEAL's pre -> push curved. The commander's plain mode heads for the goal but the
            # damped IK near full reach bends the path; this twist keeps pulling the tip back onto the
            # start -> goal line (start = where the tip is when the move begins) and holds the goal orientation.
            qle = sys.modules[DLS.__module__].quaternion_log_error
            gp = np.asarray(p, float)
            gq = np.asarray(q, float) / np.linalg.norm(q)
            line = {"start": None, "max_off": 0.0}
            slow = Creep() if creep else None      # small jogs: speed up until the arm really moves
            top = min(float(lin), slow.v_max) if creep else float(lin)

            def ds(pose):
                pc = np.asarray(pose["position"], float)
                qc = np.asarray(pose["orientation_xyzw"], float)
                if line["start"] is None:
                    line["start"] = pc.copy()
                boost = slow.update(float(np.linalg.norm(gp - pc)), time.monotonic()) if slow else 0.0
                v, off = line_twist(pc, line["start"], gp, top, boost=boost)
                if time.monotonic() - line.get("t0", 0.0) > 1.0:      # ignore the soft start
                    line["max_off"] = max(line["max_off"], off)
                w = qle(gq if float(gq @ qc) >= 0 else -gq, qc)
                return np.concatenate([v, w])
            kw["custom_ds"] = ds
        self.last_stop = "timeout"
        cmd = DLS(**kw)
        if pos_tol is not None:
            cmd.pos_thresh = float(pos_tol)
        self.ex.add_node(cmd)
        ok = False
        try:
            t0 = time.monotonic()
            while not cmd._kdl_ready:
                self.ex.spin_once(timeout_sec=0.05)
                if time.monotonic() - t0 > 10:
                    raise TimeoutError("commander got no robot_description / joint_states")
            t1 = time.monotonic()           # discovery can lag the node start by a moment (2026-12-15 23:58)
            while cmd.count_subscribers(self.c["velocity_command_topic"]) == 0 and time.monotonic() - t1 < 3.0:
                self.ex.spin_once(timeout_sec=0.05)
            if cmd.count_subscribers(self.c["velocity_command_topic"]) == 0:
                raise RuntimeError(f"nobody listens on {self.c['velocity_command_topic']}: is the velocity "
                                   "controller active?")
            t0, last = time.monotonic(), -10.0
            if line is not None:
                line["t0"] = t0
            goal_p = np.asarray(p, float)
            goal_q = np.asarray(q, float) / np.linalg.norm(q)     # xyzw, same as the commander's current_pose
            win_t, win_d, win_a = None, None, None
            while True:
                self.ex.spin_once(timeout_sec=0.005)
                el = time.monotonic() - t0
                if el - last >= 2.0:
                    last = el
                    log(f"      {el:5.1f}s")
                if cmd.goal_reached():
                    ok = True
                    self.last_stop = "reached"
                    log(f"      reached in {el:.1f}s")
                    break
                if el > timeout_s:
                    log(f"      TIMEOUT after {el:.1f}s")
                    break
                cp = getattr(cmd, "current_pose", None)
                if cp is not None and el > 1.5:          # skip the soft start
                    d = float(np.linalg.norm(goal_p - np.asarray(cp["position"], float)))
                    # orientation error too: during a big wrist turn the position can sit a few mm short while
                    # the wrist is still turning - that is progress, not contact (HEAL transit_over 2026-12-15)
                    qc = np.asarray(cp.get("orientation_xyzw", goal_q), float)
                    a = 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(goal_q, qc / np.linalg.norm(qc)))))))
                    if win_t is None:
                        win_t, win_d, win_a = el, d, a
                    elif el - win_t >= stall_s:
                        if d > 0.003 and win_d - d < stall_mm / 1000.0 and win_a - a < np.radians(stall_deg):
                            log(f"      STALLED {d*1000:.1f} mm / {np.degrees(a):.1f} deg short of the goal "
                                f"(contact?) - stopping")
                            self.last_stop = "stalled"
                            break
                        win_t, win_d, win_a = el, d, a
        finally:
            self._stop(cmd)
            self.ex.remove_node(cmd)
            if line is not None:
                log(f"      straight line: at most {line['max_off'] * 1000:.1f} mm off the line")
            cmd.destroy_node()
        return ok

    def _stop(self, cmd, ramp_timeout_s=2.0):
        m = Float64MultiArray()
        m.data = [0.0] * len(self.c["joint_names"])
        if self.which == "heal":
            try:
                cmd.pub.publish(m)          # zero first, before any ramp logic
            except Exception:  # noqa: BLE001
                pass
        # Franka: no instant zero - a velocity step to 0 within one 1 kHz cycle is what libfranka aborts as
        # "joint_motion_generator_acceleration_discontinuity" (2026-12-15, at the end of present_high).
        # The commander's slew limiter ramps it down below, then zeros are sent.
        try:
            cmd.publish_zero_velocity()
            t0 = time.monotonic()
            while getattr(cmd, "_stop_mode", False) and time.monotonic() - t0 < ramp_timeout_s:
                self.ex.spin_once(timeout_sec=0.005)
        except Exception:  # noqa: BLE001
            pass
        for _ in range(5):
            try:
                cmd.pub.publish(m)
            except Exception:  # noqa: BLE001
                break
            time.sleep(0.01)


class HealGripper:
    def __init__(self, executor, node: Node, gc: dict):
        from addverb_cobot_msgs.srv import Gripper
        self.Srv, self.ex, self.gc = Gripper, executor, gc
        self.cli = node.create_client(Gripper, gc["service"])

    def _cmd(self, position: float, timeout_s=10.0):
        if not self.cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"HEAL gripper service {self.gc['service']} not available")
        fut = self.cli.call_async(self.Srv.Request(position=float(position), grasp_force=float(self.gc["force"])))
        t0 = time.monotonic()
        while not fut.done():
            self.ex.spin_once(timeout_sec=0.05)
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError("HEAL gripper did not answer")
        r = fut.result()
        if not r.success:
            raise RuntimeError(f"HEAL gripper refused: {r.message}")
        time.sleep(float(self.gc.get("settle_s", 1.0)))

    def open(self):
        self._cmd(self.gc["open_position"])

    def close(self):
        self._cmd(self.gc["close_position"])


class FrankaGripper:
    def __init__(self, executor, node: Node, gc: dict):
        from franka_msgs.action import Grasp, Move
        from rclpy.action import ActionClient
        self.ex, self.gc, self.Grasp, self.Move = executor, gc, Grasp, Move
        self.move_cli = ActionClient(node, Move, gc["move_action"])
        self.grasp_cli = ActionClient(node, Grasp, gc["grasp_action"])
        # finger width, logged after every grasp (2026-12-15: two grasps failed the width check and we need the
        # width the gripper actually reports with a pen between the pads)
        self.width = None
        js = gc.get("joint_states_topic") or gc["move_action"].rsplit("/", 1)[0] + "/joint_states"
        node.create_subscription(JointState, js, self._js, 10)

    def _js(self, m):
        if len(m.position) >= 2:
            self.width = float(m.position[0] + m.position[1])

    def width_now(self, settle_s=0.3):
        t0 = time.monotonic()
        while time.monotonic() - t0 < settle_s:
            self.ex.spin_once(timeout_sec=0.02)
        return self.width

    def _run(self, cli, goal, timeout_s=15.0):
        if not cli.wait_for_server(timeout_sec=3.0):
            raise RuntimeError("Franka gripper action server not available")
        fut = cli.send_goal_async(goal)
        t0 = time.monotonic()
        while not fut.done():
            self.ex.spin_once(timeout_sec=0.05)
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError("Franka gripper: goal not accepted")
        gh = fut.result()
        if not gh.accepted:
            raise RuntimeError("Franka gripper rejected the goal")
        rf = gh.get_result_async()
        while not rf.done():
            self.ex.spin_once(timeout_sec=0.05)
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError("Franka gripper: no result")
        return rf.result().result

    def open(self):
        g = self.Move.Goal(width=float(self.gc["open_width_m"]), speed=float(self.gc["speed"]))
        r = self._run(self.move_cli, g)
        if not r.success:
            raise RuntimeError(f"Franka gripper open failed: {r.error}")

    def grasp(self) -> bool:
        g = self.Grasp.Goal()
        g.width = float(self.gc["grasp_width_m"])
        g.speed = float(self.gc["speed"])
        g.force = float(self.gc["grasp_force_n"])
        g.epsilon.inner = float(self.gc.get("epsilon_inner_m", self.gc["epsilon_m"]))
        g.epsilon.outer = float(self.gc["epsilon_m"])
        r = self._run(self.grasp_cli, g)
        w = self.width_now()
        lo, hi = g.width - g.epsilon.inner, g.width + g.epsilon.outer
        print(f"      Franka grasp: success={bool(r.success)}  finger width "
              f"{'?' if w is None else f'{w*1000:.2f}'} mm (accepted {lo*1000:.1f}..{hi*1000:.1f} mm)"
              f"{'  error: ' + r.error if r.error else ''}", flush=True)
        return bool(r.success)
