"""Pen cap assembly, step by step (one step per run, state kept in data/state.json).

    ros2 run pen_ds_assemble pick_assemble detect            # overhead detection -> pen body + cap chosen
    ros2 run pen_ds_assemble pick_assemble franka_pick       # Franka: open, hover, descend, grasp, lift
    ros2 run pen_ds_assemble pick_assemble franka_present    # Franka: pen horizontal, nib at the assembly point
    ros2 run pen_ds_assemble pick_assemble heal_pick         # HEAL: open, hover, descend, close, lift (cap)
    ros2 run pen_ds_assemble pick_assemble heal_pre          # HEAL: carry the cap to 'pre' (before Franka comes)
    ros2 run pen_ds_assemble pick_assemble heal_cap          # HEAL: (pre if not there yet,) push the cap on along
                                                               # a straight line, release, back off
    ros2 run pen_ds_assemble pick_assemble franka_release    # Franka: move the capped pen +10 cm y, open (drop)
    ros2 run pen_ds_assemble pick_assemble all               # all of the above in order, one arm at a time
    ros2 run pen_ds_assemble pick_assemble both              # detect; then BOTH ARMS AT ONCE: Franka picks and
                                                               # waits, HEAL picks and goes to 'pre'; then
                                                               # franka_present, heal_cap, franka_release
    ros2 run pen_ds_assemble pick_assemble franka_pick franka_present   # several steps in one run
    ros2 run pen_ds_assemble pick_assemble jog_franka --dy 0.08   # move by a WORLD offset (m), straight, slow

    ros2 run pen_ds_assemble pick_assemble fast --cycles 2     # FAST: one detection, one Enter, both arms in
                                                               # parallel, no stops, no homing between pens
                                                               # (--speed 0.5 = half speed, --pause = ask before push)

Options: --dry-run (plan and print, never move), --yes (do not ask before each move), --config FILE.
Every move is printed and waits for Enter (a letter + Enter aborts, stray keys are ignored) unless --yes.
'both' asks once before the two arms start; their moves then run without prompts (each arm in its own
process, output prefixed [franka]/[heal]). franka_present, heal_cap and franka_release afterwards ask before
each move again.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.executors import SingleThreadedExecutor

from . import plan
from .common import Calibration, ask_operator, data_dir, fmt_T, inv_T, load_config, load_json, save_json

STEPS = ["detect", "franka_pick", "heal_pick", "heal_pre", "franka_present", "heal_cap", "franka_release"]


class Runner:
    def __init__(self, args):
        self.args = args
        self.cfg = load_config(args.config)
        self.calib = Calibration(self.cfg)
        self.state_path = os.path.join(data_dir(self.cfg), "state.json")
        self.state = load_json(self.state_path) if os.path.isfile(self.state_path) else {}
        self._seen = self._snap(self.state)
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C -> KeyboardInterrupt; context stays valid for the stop
        self.node = rclpy.create_node("pen_ds_assemble")
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self._arms = {}
        self._grippers = {}

    # ------------------------------------------------------------------ helpers
    def log(self, *a):
        print(*a, flush=True)

    @staticmethod
    def _snap(st):
        return {k: json.dumps(v, sort_keys=True, default=str) for k, v in st.items()}

    def save(self, replace=False):
        """Write the keys this process changed into state.json, keeping keys another process (the other arm,
        running at the same time) wrote meanwhile. replace=True writes self.state as the whole file."""
        self.state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.state_path + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if replace or not os.path.isfile(self.state_path):
                merged = dict(self.state)
            else:
                merged = load_json(self.state_path)
                now = self._snap(self.state)
                merged.update({k: self.state[k] for k, s in now.items() if self._seen.get(k) != s})
            tmp = self.state_path + ".tmp"
            save_json(tmp, merged)
            os.replace(tmp, self.state_path)
        self.state = merged
        self._seen = self._snap(merged)

    def reload(self):
        self.state = load_json(self.state_path)
        self._seen = self._snap(self.state)

    def need(self, key, step):
        if key not in self.state:
            raise RuntimeError(f"run '{step}' first (no '{key}' in {self.state_path})")
        return self.state[key]

    def arm(self, which):
        if which not in self._arms:
            from .robots import Arm
            self._arms[which] = Arm(self.ex, self.node, self.cfg, which)
        return self._arms[which]

    def gripper(self, which):
        if which not in self._grippers:
            from .robots import FrankaGripper, HealGripper
            g = self.cfg[which]["gripper"]
            self._grippers[which] = (HealGripper if which == "heal" else FrankaGripper)(self.ex, self.node, g)
        return self._grippers[which]

    def confirm(self, what: str) -> None:
        if self.args.dry_run:
            self.log(f"   [dry-run] {what}")
            return
        if self.args.yes:
            self.log(f"   -> {what}")
            return
        if ask_operator(f"   {what}\n   Enter = go, any letter + Enter = abort: "):
            raise KeyboardInterrupt("aborted by the user")

    def T_world_now(self, which):
        T = self.arm(which).T_base_tip()
        return T if which == "heal" else inv_T(self.calib.T_franka_world) @ T

    def go(self, which, name, T_world, speed_key="lin", pos_tol=None, stall_ok=False, carry=False, straight=False,
           ask=True, creep=False):
        """carry=True: a move after the grasp, at the faster carry_* speeds. ask=False: the caller already asked."""
        sp = self.cfg[which]["speed"]
        ang_key = "ang"
        if carry and "carry_lin" in sp:
            speed_key = {"lin": "carry_lin", "final_lin": "carry_final_lin"}.get(speed_key, speed_key)
            ang_key = "carry_ang"
        T_base = T_world if which == "heal" else self.calib.to_franka(T_world)
        if ask:
            self.confirm(f"{which.upper()} -> {name}: world {fmt_T(T_world)}")
        else:
            self.log(f"   {which.upper()} -> {name}: world {fmt_T(T_world)}")
        if self.args.dry_run:
            return
        ok = self.arm(which).move(T_base, lin=sp[speed_key], ang=sp[ang_key], timeout_s=sp["timeout_s"],
                                  damping=sp["damping"], pos_tol=pos_tol, straight=straight, creep=creep,
                                  log=self.log)
        if not ok:
            if stall_ok and self.arm(which).last_stop == "stalled":
                self.log(f"   '{name}' stopped short (no more progress) - accepted, continuing")
                return
            raise RuntimeError(f"{which} did not reach '{name}' - stopped here")

    def grip(self, which, action):
        self.confirm(f"{which.upper()} gripper: {action}")
        if self.args.dry_run:
            return
        g = self.gripper(which)
        if action == "open":
            g.open()
        elif which == "heal":
            g.close()
        else:
            # 2026-12-15 (user): the gripper's grasp action reports success=False with the custom pads even when the
            # pen is clamped flat (0.58-1.0 mm finger width). Do not stop on it: clamp, log the width, carry on.
            if not g.grasp():
                self.log("      (gripper reported no success - ignored, continuing with the pen clamped)")

    def check(self, goals, which):
        c = self.cfg[which]
        if which == "heal":
            plan.check_reach(goals, np.eye(4), c["max_reach_m"], "HEAL")
        else:
            plan.check_reach(goals, self.calib.franka_base_in_world(), c["max_reach_m"], "Franka")

    # ------------------------------------------------------------------ steps
    def detect(self):
        from .vision_io import CameraListener, PenDetector, lookup_camlink_to_optical, pick_part
        import threading
        tfn = rclpy.create_node("pen_ds_assemble_tf")
        try:
            T_lo = lookup_camlink_to_optical(tfn, self.cfg)     # spins its own node
        finally:
            tfn.destroy_node()
        cam = CameraListener(self.cfg)
        self.ex.add_node(cam)
        running = threading.Event()
        running.set()

        def spin():
            while running.is_set():
                self.ex.spin_once(timeout_sec=0.02)
        th = threading.Thread(target=spin, daemon=True)
        th.start()
        try:
            color, depth, K = cam.frames(int(self.cfg["camera"]["depth_frames"]))
        finally:
            running.clear()
            th.join(timeout=1)
            self.ex.remove_node(cam)
        det = PenDetector(self.cfg)
        res, _ = det.detect(color, depth, K, T_lo)
        self._res = res
        self._seen0 = (det, depth, K, T_lo)
        self.log(f"   table z (world) = {res.get('table_height_m')}  view: {res['view']}")
        for p in res["parts"]:
            if p["in_roi"]:
                c = np.asarray(p["center_base_m"]) * 1000
                self.log(f"   #{p['id']:2d} {p['label']:8s} at [{c[0]:7.1f} {c[1]:7.1f} {c[2]:6.1f}] mm  "
                         f"ends known: {p.get('direction_known')}  pickable: {p.get('pickable')} "
                         f"{p.get('pick_blocked') or ''}")
        self.log(f"   overlay: {res['overlay_path']}")
        out = dict(detection=res["out_dir"], table_z=res.get("table_height_m"))
        errs = []
        for key, label in (("pen", "housing"), ("cap", "cap")):
            try:
                out[key] = pick_part(res, label, self.cfg)
                self.log(f"   {key}: part #{out[key]['id']}")
            except RuntimeError as e:
                errs.append(str(e))
        self.state = dict(detect=out)   # a new detection starts a new run
        self.save(replace=True)
        if errs:
            raise RuntimeError("; ".join(errs))

    def _va_cfg(self):
        from .vision_io import PenDetector
        return PenDetector(self.cfg).va_cfg

    def franka_pick(self):
        d = self.need("detect", "detect")
        T_now = self.T_world_now("franka") if not self.args.dry_run or self._robot_up("franka") else None
        if T_now is None:
            T_now = plan.make_T(np.diag([1.0, -1.0, -1.0]), [-0.812, 0.235, 0.489])   # dry-run without the robot: home
        goals, info = plan.franka_pick(d["pen"], self.cfg, self._va_cfg(), T_now, d.get("table_z"))
        way = plan.transit(T_now, goals["hover"], self.transit_z("franka"))    # over the tray rims
        self.check(dict(way, **goals), "franka")
        pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], self.cfg)
        self.joint_check("franka", way + list(goals.items()) + list(pres.items()))
        self.log(f"   pen body #{d['pen']['id']}: wrist turn {info['rotation_deg']:.0f} deg, nib "
                 f"{info['nib_from_fingers_mm']:.0f} mm from the fingers")
        self.grip("franka", "open")
        for k, T in way:
            self.go("franka", k, T)
        for k in ("hover", "pregrasp"):
            self.go("franka", k, goals[k])
        self.go("franka", "grasp", goals["grasp"], "final_lin", pos_tol=0.0015)
        self.grip("franka", "grasp")
        if not self.args.dry_run:
            self.state["franka_grasp"] = info   # saved as soon as the pen is held
            self.save()
        self.go("franka", "lift", goals["lift"], "final_lin", carry=True)
        self.state["franka_grasp"] = info
        self.save()

    def franka_present(self):
        info = self.need("franka_grasp", "franka_pick")
        goals = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], self.cfg)
        self.check(goals, "franka")
        self.joint_check("franka", list(goals.items()))
        self.go("franka", "present_high", goals["present_high"], carry=True)
        if "present_back" in goals:          # taught hand-over: HEAL waits at 'pre', slide in along the pen axis
            self.go("franka", "present_back (behind the hand-over)", goals["present_back"], carry=True)
            self.go("franka", "present (pen in line with the waiting cap)", goals["present"], "final_lin", carry=True,
                    straight=True)
        else:
            self.go("franka", "present", goals["present"], "final_lin", carry=True)
        self.state["franka_presented"] = bool(self.state.get("franka_presented")) or not self.args.dry_run
        self.save()

    def heal_pick(self):
        d = self.need("detect", "detect")
        T_now = self.T_world_now("heal") if not self.args.dry_run or self._robot_up("heal") else None
        if T_now is None:
            T_now = plan.make_T(np.eye(3), [-0.3, 0.2, 0.4])
        goals, info = plan.heal_pick(d["cap"], self.cfg, self._va_cfg(), T_now, d.get("table_z"))
        # from home (fingertips beside the cap-tray rim): straight up, across high, then down onto the hover
        pre = plan.transit(T_now, goals["hover"], self.transit_z("heal"))
        self.check(dict(pre, **goals), "heal")
        self.joint_check("heal", pre + list(goals.items()))
        tz = info["surface_z_m"]          # sheet height under the cap
        plan.check_above({k: v for k, v in goals.items() if k != "grasp"}, tz + 0.01,
                         self.cfg["heal"]["tcp_offset_m"], "HEAL")
        self.log(f"   cap #{d['cap']['id']}: wrist turn {info['rotation_deg']:.0f} deg")
        for k, T in pre:
            self.go("heal", k, T)
        self.grip("heal", "open")
        for k in ("hover", "pregrasp"):
            self.go("heal", k, goals[k])
        self.go("heal", "grasp", goals["grasp"], "final_lin", pos_tol=0.0015)
        self.grip("heal", "close")
        if not self.args.dry_run:
            self.state["heal_grasp"] = info     # saved as soon as the cap is held: heal_cap needs it
            self.save()
        self.go("heal", "lift", goals["lift"], "final_lin", carry=True)
        self.state["heal_grasp"] = info
        self.save()

    def _cap_margin(self):
        """Joint-limit margin for HEAL's capping moves (approach .. retreat_up); the rest keep joint_limit_margin_rad."""
        h = self.cfg["heal"]
        return float(h.get("cap_joint_limit_margin_rad", h.get("joint_limit_margin_rad", 0.1)))

    def heal_pre(self):
        """HEAL carries the cap to 'pre' (approach, then a straight line to pre) BEFORE Franka brings the pen:
        Franka picks and waits at its lift pose until HEAL is there (2026-12-15, user)."""
        info = self.need("heal_grasp", "heal_pick")
        goals = plan.heal_insert(info["open_end_in_ee_m"], info["axis_in_ee"], self.cfg)
        self.check(goals, "heal")
        self.joint_check("heal", list(goals.items()), self._cap_margin())
        # approach is only a waypoint in the air before the straight line to pre: 5 mm is close enough. HEAL creeps
        # in very slowly there (far out, damped IK) and stalled 3.3 mm short on 2026-12-15 23:55.
        self.go("heal", "approach", goals["approach"], carry=True, pos_tol=0.005, stall_ok=True)
        self.go("heal", "pre (cap in front of the nib)", goals["pre"], "final_lin", pos_tol=0.0015, carry=True,
                straight=True)
        self.state["heal_at_pre"] = True
        self.save()

    def heal_cap(self):
        info = self.need("heal_grasp", "heal_pick")
        if not self.state.get("franka_presented") and not self.args.dry_run:
            raise RuntimeError("Franka has not presented the pen (run franka_present)")
        goals = plan.heal_insert(info["open_end_in_ee_m"], info["axis_in_ee"], self.cfg)
        self.check(goals, "heal")
        a = self.cfg["assembly"]
        if not self.state.get("heal_at_pre"):
            self.joint_check("heal", list(goals.items()), self._cap_margin())
            self.go("heal", "approach", goals["approach"], carry=True, pos_tol=0.005, stall_ok=True)   # waypoint
            self.go("heal", "pre (cap in front of the nib)", goals["pre"], "final_lin", pos_tol=0.0015, carry=True,
                    straight=True)
        else:
            self.joint_check("heal", [(k, goals[k]) for k in ("pre", "push", "retreat", "retreat_up")],
                             self._cap_margin())
        tg = a.get("taught") or {}
        stepped = tg.get("enabled") and tg.get("push_step_m")
        sp = dict(self.cfg["heal"]["speed"])
        self.cfg["heal"]["speed"]["final_lin"] = float(a["push_speed"])
        try:
            if stepped:
                self._stepped_push(goals["pre"], tg)
            else:
                self.go("heal", "push (cap onto the nib)", goals["push"], "final_lin", pos_tol=0.0015,
                        stall_ok=True, straight=True)
        finally:
            self.cfg["heal"]["speed"] = sp
        if a.get("release_after_push", True):
            self.grip("heal", "open")
            if stepped and not self.args.dry_run:    # back off from where HEAL actually stopped
                d = plan.unit(np.asarray(tg["push_dir_world"], float))
                T_now = self.T_world_now("heal")
                ret = T_now.copy()
                ret[:3, 3] -= d * float(a["retreat_m"])
                up = ret.copy()
                up[:3, 3] += -d * float(a.get("retreat_up_back_m", 0.0)) + np.array([0, 0, 1.0]) * float(
                    a.get("retreat_up_m", 0.08))
                goals = dict(goals, retreat=ret, retreat_up=up)
            self.go("heal", "retreat", goals["retreat"], "final_lin", carry=True, straight=True)
            self.go("heal", "retreat_up", goals["retreat_up"], carry=True)
        self.state["capped"] = bool(self.state.get("capped")) or not self.args.dry_run
        self.save()

    def _step_prompt(self, what):
        """Returns True = do this step, False = stop pushing (cap on). Anything else aborts."""
        if self.args.dry_run:
            self.log(f"   [dry-run] {what}")
            return True
        if self.args.yes:
            self.log(f"   -> {what}")
            return True
        a = ask_operator(f"   {what}\n   Enter = go, s = cap is on: stop pushing and release, "
                         "any other letter + Enter = abort: ")
        if a == "s":
            return False
        if a:
            raise KeyboardInterrupt("aborted by the user")
        return True

    def _stepped_push(self, pre, tg):
        """From 'pre', push the cap on in push_step_m steps along push_dir_world, one per Enter: HEAL first (up to
        push_heal_max_m), then Franka brings the pen toward the cap (up to push_franka_max_m). Every target is
        measured from the start pose, so the steps add up along one straight line. --yes: HEAL's steps only."""
        d = plan.unit(np.asarray(tg["push_dir_world"], float))
        step = float(tg["push_step_m"])
        dists = plan.push_distances(step, float(tg.get("push_heal_max_m", tg.get("push_m", 0.0))))
        n_h = len(dists)
        n_f = 0 if self.args.yes else int(round(float(tg.get("push_franka_max_m", 0.0)) / step))
        if not self.args.dry_run:                # HEAL settles up to ~1.5 mm beside 'pre': push from there, not back
            moved = plan.push_line_through(pre, self.T_world_now("heal"), d)
            self.log(f"   push line shifted {np.round((moved - pre)[:3, 3] * 1000, 1).tolist()} mm (world) to where "
                     "HEAL is")
            pre = moved
        targets = []
        for x in dists:
            T = pre.copy()
            T[:3, 3] += d * x
            targets.append(T)
        self.joint_check("heal", [(f"push {x * 1000:.0f} mm", T) for x, T in zip(dists, targets)], self._cap_margin())
        done = 0 if self.args.dry_run else plan.push_steps_done(pre, self.T_world_now("heal"), d, dists)
        if done:                                 # restarted part-way: carry on, never back up over the pen
            self.log(f"   HEAL is already {dists[done - 1] * 1000:.0f} mm into the push: carrying on from there")
        for i, T in enumerate(targets, 1):
            if i <= done:
                continue
            if not self._step_prompt(f"HEAL push step {i}/{n_h}: {dists[i - 1] * 1000:.0f} mm from pre (straight)"):
                return
            if not self.args.dry_run:
                self.go("heal", f"push {dists[i - 1] * 1000:.0f} mm", T, "final_lin", pos_tol=0.001, stall_ok=True,
                        straight=True, ask=False)
            if not self.args.dry_run and self.arm("heal").last_stop == "stalled":
                self.log("   HEAL stopped on contact - treated as seated")
                return
        if n_f == 0:
            return
        Tf0 = self.T_world_now("franka") if not self.args.dry_run else \
            plan.franka_present(self.state["franka_grasp"]["nib_in_tcp_m"],
                                self.state["franka_grasp"]["axis_in_tcp"], self.cfg)["present"]
        fts = []
        for j in range(1, n_f + 1):
            T = Tf0.copy()
            T[:3, 3] -= d * step * j            # pen toward the cap: opposite to HEAL's push direction
            fts.append(T)
        self.joint_check("franka", [(f"franka push {j + 1} cm", T) for j, T in enumerate(fts)])
        for j, T in enumerate(fts, 1):
            if not self._step_prompt(f"HEAL is at its limit - FRANKA brings the pen {step * j * 1000:.0f} mm "
                                     f"toward the cap (step {j}/{n_f})"):
                return
            if not self.args.dry_run:
                self.go("franka", f"pen toward cap {step * j * 1000:.0f} mm", T, "final_lin", pos_tol=0.001,
                        stall_ok=True, straight=True, ask=False)

    def franka_release(self):
        """After capping: carry the capped pen over the drop tray (assembly.drop, same height and orientation
        as the hand-over) and open the gripper there, so it falls in. Without assembly.drop: move
        franka_release_offset_world_m from the present pose and open."""
        info = self.need("franka_grasp", "franka_pick")
        if not self.state.get("capped") and not self.args.dry_run:
            raise RuntimeError("the cap is not on yet (run heal_cap) - not releasing the pen")
        pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], self.cfg)["present"]
        pen = (self.state.get("detect") or {}).get("pen") or {}
        L = float(pen.get("length_mm") or 134.0) / 1000.0
        rel = plan.franka_drop(info["nib_in_tcp_m"], info["axis_in_tcp"], L, self.cfg)
        if rel is None:
            rel = pres.copy()
            rel[:3, 3] += np.asarray(self.cfg["assembly"]["franka_release_offset_world_m"], float)
            what = "release (move the capped pen away)"
        else:
            what = "drop (capped pen above the drop tray)"
        goals = dict(release=rel)
        self.check(goals, "franka")
        self.joint_check("franka", list(goals.items()))
        self.log(f"   {what}: tcp at {np.round(rel[:3, 3], 4).tolist()} (world)")
        self.go("franka", what, rel, carry=True)
        self.grip("franka", "open")
        lift = float((self.cfg["assembly"].get("drop") or {}).get("lift_after_m") or 0.0)
        if lift > 0:                     # open fingers straight up out of the tray before anything heads home
            up = rel.copy()
            up[2, 3] += lift
            self.joint_check("franka", [("drop_lift", up)])
            self.go("franka", "drop_lift", up, carry=True)
        self.state["released"] = bool(self.state.get("released")) or not self.args.dry_run
        self.save()

    def joint_check(self, which, named_goals, margin=None):
        """Refuse a sequence whose IK (seeded from the live joints) runs into a joint limit."""
        if not self._robot_up(which):
            self.log("   (joint-limit check skipped: no joint states)")
            return
        Ts = [T if which == "heal" else self.calib.to_franka(T) for _, T in named_goals]
        m = float(margin if margin is not None else self.cfg[which].get("joint_limit_margin_rad", 0.1))
        for (name, _), (q, bad) in zip(named_goals, self.arm(which).ik_path(Ts, m)):
            if q is None:
                raise ValueError(f"{which} '{name}': no IK solution")
            if bad:
                raise ValueError(f"{which} '{name}' needs joint(s) {bad} at/near the limit "
                                 f"(q = {np.round(q, 2).tolist()}). Rotate the part on the sheet and re-detect.")

    def _robot_up(self, which):
        try:
            self.arm(which).joints(timeout_s=1.5)
            return True
        except RuntimeError:
            return False

    def both(self):
        """detect, then Franka (pick, then waits at its lift pose) and HEAL (pick, then cap to 'pre') at the same
        time; then Franka presents the pen (slides in toward the waiting cap), heal_cap, franka_release."""
        self.log("== detect")
        self.detect()
        self.confirm("BOTH ARMS AT ONCE: Franka pick (then waits), HEAL pick + cap to 'pre' "
                     "(no further prompts until franka_present)")
        flags = [a for a, on in (("--dry-run", self.args.dry_run), ("--yes", True)) if on]
        if self.args.config:
            flags += ["--config", self.args.config]
        jobs = {"franka": ["franka_pick"], "heal": ["heal_pick", "heal_pre"]}
        procs, pumps = {}, []
        for who, steps in jobs.items():
            p = subprocess.Popen([sys.executable, "-u", "-m", "pen_ds_assemble.pick_assemble", *steps, *flags],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            procs[who] = p

            def pump(p=p, who=who):
                for line in p.stdout:
                    if any(s in line for s in ("Unknown attribute", "Unknown tag", "warnings.warn", "UserWarning")):
                        continue
                    print(f"[{who:6s}] {line}", end="", flush=True)
            th = threading.Thread(target=pump, daemon=True)
            th.start()
            pumps.append(th)
        try:
            rc = {who: p.wait() for who, p in procs.items()}
        except KeyboardInterrupt:          # Ctrl-C reaches the children too; they stop their arm themselves
            for p in procs.values():
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.terminate()
            raise
        for th in pumps:
            th.join(timeout=2)
        bad = [who for who, r in rc.items() if r != 0]
        if bad:
            raise RuntimeError(f"{' and '.join(bad)} stopped with an error (see its lines above) - "
                               "franka_present / heal_cap not run")
        self.reload()
        self.log("== franka_present (HEAL is waiting at 'pre')")
        self.franka_present()
        self.log("== heal_cap")
        self.heal_cap()
        self.log("== franka_release")
        self.franka_release()

    def fast(self):
        """The fast cycle (fast.py): one detection, every path planned and checked first, both arms at once, one
        Enter for the whole run. --speed scales everything but the push; --pause asks before each push."""
        from . import fast
        from .trajectory import Kin
        from .vision_io import LastCheck, Tracker, pick_convenient
        n, speed = int(self.args.cycles or 1), float(self.args.speed)
        if self.args.sync:
            self.cfg["fast"]["sync"] = self.args.sync
        if self.args.turns:
            self.cfg["fast"]["turns"] = True
        self.log("== arms " + ("take turns, one at a time" if self.cfg["fast"].get("turns") else
                               f"in parallel, meeting by '{fast.sync_mode(self.cfg)}'"))
        if not 0.1 <= speed <= 1.0:
            raise ValueError("--speed must be between 0.1 and 1.0")
        self.record_home()
        self.log("== detect")
        self.detect()
        t0 = time.monotonic()
        kin = {}
        for w in ("franka", "heal"):
            a = self.arm(w)
            if a._chain is None:
                a._build_chain()
            kin[w] = Kin(a._chain, a.limits)
        lim = fast.heal_controller_limit()
        guard = self.obstacle_guard(kin)
        pl = fast.Planner(self.cfg, self.calib, self._va_cfg(), kin["franka"], kin["heal"], speed, lim, guard)
        q = {w: self.arm(w).joints() for w in kin}
        pairs, cycles, home = pl.choose_and_plan(self._res, n, pick_convenient, q["franka"], q["heal"],
                                                 self.transit_z("franka"), self.transit_z("heal"), self.log)
        est, total = fast.estimate(cycles, home, self.cfg)
        if guard is not None:
            guard.say(self.log)
        self.log(f"== plan: every path checked in {time.monotonic() - t0:.1f} s   (speed {speed * 100:.0f} %)")
        self.log(f"   HEAL's controller accepts up to {lim:.2f} rad/s: paths use "
                 f"{fast.limits(self.cfg, 'heal', speed, lim)[0]:.2f}")
        last = 0.0
        for i, (c, e) in enumerate(zip(cycles, est), 1):
            self.log(f"   assembly {i}: pen #{c.pen['id']} + cap #{c.cap['id']}   Franka ready {e['franka_ready']:.1f} s, "
                     f"HEAL at pre {e['heal_pre']:.1f} s, push {e['push']:.1f} s, dropped {e['dropped']:.1f} s "
                     f"(cycle {e['dropped'] - last:.1f} s)")
            if c.cap.get("near"):
                self.log(f"      (HEAL's open jaws pass over cap(s) {['#%d' % k for k in c.cap['near']]})")
            last = e["dropped"]
        self.log(f"   planned total with both arms home again: {total:.0f} s")
        if self.args.dry_run:
            self.log("   [dry-run] nothing moves")
            return
        if ask_operator(f"   BOTH ARMS MOVE, {n} assemblies" + ("" if self.args.pause else ", NO further prompts")
                        + ". Hand on the E-stop.\n   Enter = go, any letter + Enter = abort: "):
            raise KeyboardInterrupt("aborted by the user")
        det0 = dict(detection=self.state["detect"]["detection"], table_z=self.state["detect"].get("table_z"))
        per, cur = {0: dict(detect=dict(det0, pen=cycles[0].pen, cap=cycles[0].cap))}, [0]

        def on_state(i, d):           # state.json always describes the oldest unfinished assembly (for the single steps)
            if d is None:
                cur[0] = i + 1
            else:
                per[i].update(d)
            self.state = dict(per[cur[0]]) if cur[0] in per else dict(detect=per[i]["detect"], cycles_done=i + 1)
            self.save(replace=True)

        def ask(i):
            return not ask_operator(f"   assembly {i + 1}: nib and cap lined up?\n   Enter = push, any letter + Enter = "
                                    "stop both arms: ")
        check = bool(self.cfg["fast"]["recheck"].get("enabled", True))
        tr = Tracker(self._seen0[0], self._res, *self._seen0[1:])
        tr.take(cycles[0].pen["id"], cycles[0].cap["id"])
        cam, close = self._camera_thread() if check else (None, lambda: None)
        at = [pl.cycle(pl.start(q["franka"], q["heal"], self.transit_z("franka"), self.transit_z("heal")), 0,
                       cycles[0].pen, cycles[0].cap)[1]]

        def early_look(i):
            try:
                lines = tr.update(*cam.pair(float(self.cfg["fast"]["recheck"]["pair_dt_s"])), first=True)
                if lines:
                    self.log("   [camera] " + "; ".join(lines))
            except Exception as e:  # noqa: BLE001
                self.log(f"   [camera] early look failed ({e}): the look during the push follows")

        def new_path(which, i, part, end, off):       # the next cycle starts where the new path ends
            at[0] = (end, *at[0][1:]) if which == "franka" else (at[0][0], end, off)
            per[i]["detect"]["pen" if which == "franka" else "cap"] = part
        last = LastCheck(tr, lambda: cam.pair(float(self.cfg["fast"]["recheck"]["pair_dt_s"])), pick_convenient,
                         new_path, self.log) if check and self.cfg["fast"]["last_check"].get("enabled", True) else None

        def next_plan(i):
            if i >= n:
                return pl.go_home(at[0])
            if last is not None:
                last.sync()
            t1 = time.monotonic()
            if check:
                try:
                    lines = tr.update(*cam.frames(int(self.cfg["fast"]["recheck"]["depth_frames"]), 4.0)[:2])
                    left = [p for p in tr.parts()["parts"] if p.get("in_roi") and p["label"] in ("housing", "cap")]
                    self.log(f"   [camera] {sum(not p.get('unseen') for p in left)} of {len(left)} parts seen this cycle, "
                             + ("; ".join(lines) or "none moved"))
                except Exception as e:  # noqa: BLE001
                    self.log(f"   [camera] CHECK FAILED ({e}): going on with the last known poses")
            try:
                c, at[0] = pl.next_cycle(tr.parts(), at[0], i, pick_convenient, self.log)
            except RuntimeError as e:
                self.log(f"   no further assembly, both arms go home: {e}")
                return pl.go_home(at[0])
            tr.take(c.pen["id"], c.cap["id"])
            per[i] = dict(detect=dict(det0, pen=c.pen, cap=c.cap))
            self.log(f"   [plan] assembly {i + 1}: pen #{c.pen['id']} + cap #{c.cap['id']}   "
                     f"({time.monotonic() - t1:.1f} s, during the push)")
            return c
        try:
            s, done = fast.execute(self.cfg, cycles[0], n, next_plan, lim, on_state, self.log,
                                   ask if self.args.pause else None, early_look if check else None, last,
                                   (self.calib, self._va_cfg(), speed, dict(pl.z), guard))
        finally:
            close()
        self.log(f"   {done} of {n} assemblies in {s:.0f} s, both arms home")

    def obstacle_guard(self, kin):
        """detour.Guard for the obstacles of the config, or None when there is nothing to check."""
        import numpy as np
        from . import detour, simdrive
        g = detour.Guard.make(self.cfg, simdrive.urdfs, self.calib.franka_base_in_world())
        if g is None:
            return None
        for w, k in g.arms.kin.items():                        # the shapes come from the URDF files: same arm as the live one?
            q = np.asarray(self.cfg[w]["home_joints"], float)
            if np.abs(k.fk(q) - kin[w].fk(q)).max() > 1e-3:
                raise RuntimeError(f"{w}: the URDF file used for collision checks is not the arm that is running")
        try:
            h = g.client.ask(op="hello")
            if h.get("engine") != "cuRobo":
                raise RuntimeError(f"the planner server is '{h.get('engine')}', not cuRobo: not for the robots")
            self.log(f"== obstacles: {[n for n, _, _ in g.obstacles]}, cuRobo {h.get('version')} on {h.get('gpu')}")
        except detour.Blocked as e:
            self.log(f"== obstacles: {[n for n, _, _ in g.obstacles]}. {e}: a path that is blocked will be REFUSED")
        return g

    def _camera_thread(self):
        """(CameraListener kept up to date by its own thread, function that ends it)."""
        import threading
        from rclpy.executors import SingleThreadedExecutor
        from .vision_io import CameraListener
        cam, ex, run = CameraListener(self.cfg, "pen_camera_run"), SingleThreadedExecutor(), threading.Event()
        ex.add_node(cam)
        run.set()

        def spin():
            while run.is_set():
                ex.spin_once(timeout_sec=0.05)
        th = threading.Thread(target=spin, daemon=True)
        th.start()

        def close():
            run.clear()
            th.join(timeout=1.0)
            cam.destroy_node()
        return cam, close

    def record_home(self):
        """Poses of both arms now (they must be at home when the run starts): each cycle ends back here, so the
        next detection sees the trays without the arms in the way."""
        self.home = {}
        for who in ("heal", "franka"):
            try:
                self.arm(who).joints(timeout_s=5.0)    # 1.5 s missed HEAL's /joint_states once (2026-12-15)
                up = True
            except RuntimeError:
                up = False
            if up:
                self.home[who] = self.T_home(who)
                off = float(np.linalg.norm(self.T_world_now(who)[:3, 3] - self.home[who][:3, 3]))
                if off > 0.03 and not self.args.dry_run:
                    raise RuntimeError(f"{who} is {off * 1000:.0f} mm from its home pose - nothing moved. "
                                       f"Send it home first (home_{who})")
                self.log(f"   home {who}: {fmt_T(self.home[who])}")
            elif not self.args.dry_run:
                raise RuntimeError(f"home of {who} not recorded (no joint states in 5 s) - it would not go home "
                                   "between cycles; nothing moved")
            else:
                self.log(f"   (home {who} not recorded: no joint states)")

    def T_home(self, which):
        """World pose of the goal link at the configured home_joints."""
        T = self.arm(which).T_of(self.cfg[which]["home_joints"])
        return T if which == "heal" else inv_T(self.calib.T_franka_world) @ T

    def _home(self, which):
        """One arm to its home pose: up to the transit height, across, down. The gripper is not touched."""
        T_now, T = self.T_world_now(which), self.T_home(which)
        way = plan.transit(T_now, T, self.transit_z(which)) + [("home", T)]
        self.check(dict(way), which)
        self.joint_check(which, way)
        for k, G in way:
            self.go(which, k, G)

    def home_franka(self):
        self._home("franka")

    def home_heal(self):
        self._home("heal")

    def transit_z(self, which):
        """Safe height for the goal link (world z) when moving to/from home, or None."""
        c = self.cfg[which]
        if which == "franka":       # only the long attachment hangs near the tray rims; the short pads go straight
            a = plan.attachment(self.cfg)
            if a is None or a.get("transit_tip_z_world_m") is None or a.get("touch_tcp_above_surface_m") is None:
                return None
            return float(a["transit_tip_z_world_m"]) + float(a["touch_tcp_above_surface_m"])
        tz = c.get("transit_tip_z_world_m")
        if tz is None:
            return None
        return float(tz) + (float(c["tcp_offset_m"]) if which == "heal" else 0.0)

    def go_home(self):
        for who in ("heal", "franka"):          # HEAL is clear already (retreat_up); Franka is above the drop tray
            if who in self.home:
                T_now = self.T_world_now(who) if not self.args.dry_run else self.home[who]
                for k, T in plan.transit(T_now, self.home[who], self.transit_z(who)):
                    self.go(who, k, T, carry=True)
                self.go(who, "home", self.home[who], carry=True)

    def cycles(self, n):
        """n assemblies in a row: each = detect, both arms pick, cap, drop in the tray, both arms home.
        Stops at the first error (nothing else moves); the parts used are gone, so each detection picks new ones."""
        self.record_home()
        for i in range(1, n + 1):
            self.log(f"\n######## assembly {i}/{n}")
            self.both()
            self.log("== home")
            self.go_home()
            self.state["cycles_done"] = i
            self.save()
            self.log(f"######## assembly {i}/{n} done")

    def _jog(self, which):
        """Move one arm's goal link by (--dx, --dy, --dz) metres in the WORLD frame (HEAL base), orientation kept,
        along a straight line at the slow carry_final_lin speed. For live alignment by hand at the hand-over."""
        d = np.array([self.args.dx, self.args.dy, self.args.dz], float)
        if not np.any(d):
            raise ValueError("give --dx/--dy/--dz (metres, world frame)")
        if np.linalg.norm(d) > 0.15:
            raise ValueError(f"jog of {np.linalg.norm(d) * 1000:.0f} mm refused (max 150 mm per jog)")
        T_now = self.T_world_now(which)
        T = T_now.copy()
        T[:3, 3] += d
        self.log(f"   {which} now : {fmt_T(T_now)}")
        self.check({"jog": T}, which)
        self.joint_check(which, [("jog", T)])
        # the commander's default 3 mm "reached" threshold would swallow a small jog: 0.5 mm (or a quarter of it)
        tol = min(0.0005, float(np.linalg.norm(d)) / 4.0)
        self.go(which, f"jog {np.round(d * 1000, 1).tolist()} mm (world)", T, "final_lin", pos_tol=tol, carry=True,
                straight=True, creep=which == "franka")
        if not self.args.dry_run:
            self.log(f"   {which} now : {fmt_T(self.T_world_now(which))}")

    def jog_franka(self):
        self._jog("franka")

    def jog_heal(self):
        self._jog("heal")

    def touch_franka(self):
        """Read only: with the CLOSED attachment tips just touching the empty sheet in the pen tray, print the value
        for franka.attachment.touch_tcp_above_surface_m."""
        T = self.T_world_now("franka")
        s = plan.surface_z(self.cfg, T[0, 3], T[1, 3])
        if s is None:
            raise RuntimeError("surface_world is not configured")
        tilt = float(np.degrees(np.arccos(np.clip(-T[2, 2], -1.0, 1.0))))
        self.log(f"   franka tcp now: {fmt_T(T)}")
        self.log(f"   sheet plane here: z {s:.4f} m, hand {tilt:.1f} deg from vertical")
        if tilt > 2.0:
            raise RuntimeError("the hand is not vertical: this height would be wrong")
        self.log(f"   touch_tcp_above_surface_m: {T[2, 3] - s:.4f}")

    def run(self, steps):
        if {"both", "all", "franka_pick", "fast"} & set(steps):     # before EITHER arm moves, not halfway into 'both'
            plan.require_attachment_measured(self.cfg)
        if steps == ["both"]:
            n = int(getattr(self.args, "cycles", 1) or 1)
            if n > 1:
                self.cycles(n)
            else:
                self.both()
            self.log("done.")
            return
        if steps == ["fast"]:
            self.fast()
            self.log("done.")
            return
        if "fast" in steps:
            raise ValueError("'fast' runs on its own")
        if "both" in steps:
            raise ValueError("'both' runs on its own")
        steps = STEPS if steps == ["all"] else steps
        for s in steps:
            self.log(f"== {s}")
            getattr(self, s)()
        self.log("done.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="+", choices=STEPS + ["all", "both", "jog_franka", "jog_heal", "touch_franka",
                                                       "home_franka", "home_heal", "fast"])
    ap.add_argument("--dry-run", action="store_true", help="plan and print only, never move")
    ap.add_argument("--yes", action="store_true", help="do not ask before each move")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cycles", type=int, default=1,
                    help="with 'both' / 'fast': this many assemblies in a row, arms back home after each (start at home)")
    ap.add_argument("--speed", type=float, default=1.0, help="with 'fast': 0.1 .. 1.0 of the planned speed (the push "
                                                                "keeps its own)")
    ap.add_argument("--pause", action="store_true", help="with 'fast': ask before each push")
    ap.add_argument("--sync", choices=["ds", "events"], default=None, help="with 'fast': how the arms meet (default: "
                                                                          "fast.sync in the config)")
    ap.add_argument("--turns", action="store_true", help="with 'fast': one arm at a time, for comparison")
    for k in ("dx", "dy", "dz"):
        ap.add_argument(f"--{k}", type=float, default=0.0, help="jog_franka / jog_heal: world offset (m)")
    args, _ = ap.parse_known_args(argv)
    r = Runner(args)
    try:
        r.run(args.step)
    except KeyboardInterrupt as e:
        print(f"\nstopped: {e}")
        sys.exit(1)
    except (RuntimeError, ValueError) as e:
        print(f"\nERROR: {e}")
        sys.exit(2)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
