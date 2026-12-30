"""The fast assembly cycle: pick_assemble fast --cycles N [--speed 0.5] [--pause] [--sync events] [--turns].

fast.sync (config) or --sync chooses how the arms meet at the hand-over:
  ds      sequence B: one path per arm from the lift to the meeting (HEAL: on to the end of the push), paced by the DS
          coupling in ds_sync.py. HEAL covers the free part of the push while Franka still slides in.
  events  as in pen_pick_assemble_ws: Franka stops behind the hand-over, HEAL stops at 'pre', then the push.
--turns: only one arm moves at a time (with the stops of 'events'), to measure what working in parallel saves.

One detection and a plan of all cycles, checked (IK, joint limits, reach), before anything moves. While HEAL pushes, the
camera looks at the trays again (and once before, when HEAL has just left the cap tray, because its arm hides many caps
during the push) and the next cycle is planned from the poses it saw (vision_io.Tracker). From then on until just before
the grasp it keeps checking the two chosen parts (vision_io.LastCheck): if one moved, its arm brakes, plans again from
where it stopped and goes to the new pose. Each arm runs in its own process and they meet only where they must:

  Franka: pick pen -> stage behind the hand-over ... slide in ...... hold ............. drop -> next pen
  HEAL  : pick cap -> up ('clear') -> pre ........... push -> open -> back off -> next cap
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import ds_sync, plan
from .common import inv_T
from .trajectory import Kin, Tracker, Traj, Way, build

Z = np.array([0.0, 0.0, 1.0])
HEAL_DEFAULT_LIMIT = 0.5


# ============================================================================ planning (no motion)
def heal_controller_limit() -> float:
    """Joint speed (rad/s) above which the RUNNING HEAL velocity controller rejects a command."""
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                c = f.read().decode(errors="ignore")
            if "ros2_control_node" not in c or "addverb_cobot_control" not in c:
                continue
            with open(f"/proc/{p}/environ", "rb") as f:
                env = dict(x.split("=", 1) for x in f.read().decode(errors="ignore").split("\0") if "=" in x)
            return float(env.get("HEAL_COMMISSIONING_VELOCITY_LIMIT", HEAL_DEFAULT_LIMIT))
        except (OSError, ValueError):
            continue
    return HEAL_DEFAULT_LIMIT


def limits(cfg, which, speed=1.0, heal_limit=HEAL_DEFAULT_LIMIT):
    """(planned joint speed, planned joint acceleration, hard joint speed limit of a command)."""
    c = cfg["fast"][which]
    hard = 0.95 * heal_limit if which == "heal" else 1.3 * float(c["joint_vel"])
    v = min(float(c["joint_vel"]), 0.85 * heal_limit) if which == "heal" else float(c["joint_vel"])
    return v * speed, float(c["joint_acc"]) * speed ** 2, hard


def _up(T, dz):
    T = np.array(T, float)
    T[2, 3] += dz
    return T


def _shift(T, d):
    T = np.array(T, float)
    T[:3, 3] += d
    return T


@dataclass
class Cycle:
    pen: dict
    cap: dict
    franka: dict = field(default_factory=dict)      # name -> Traj
    heal: dict = field(default_factory=dict)
    franka_info: dict = field(default_factory=dict)
    heal_info: dict = field(default_factory=dict)
    before: tuple | None = None                     # detour.Guard.note() of the assembly before this one
    p_pre: np.ndarray | None = None                 # HEAL's position at 'pre' (world): the push is measured from here
    way: list | None = None                         # the one of fast.drop_ways it was planned with
    hold: bool = False                              # HEAL lifts its cap only when Franka is around the obstacle, at 'stage'
    seen: list | None = None                        # --look: the obstacles it was planned with (boxes as in curobo.obstacles)


class NoPart(RuntimeError):
    """The part an arm is on its way to moved to where it cannot be picked, and there is no other one."""


class PartError(RuntimeError):
    """This part cannot be used (out of reach, joint limits)."""

    def __init__(self, part, why):
        super().__init__(f"{part['label']} #{part['id']}: {why}")
        self.id = part["id"]


def choose_parts(res, cfg, n, pick_part, skip=()):
    """n (pen, cap) pairs from one detection, in picking order: each the best of what is left, parts freed by the
    earlier picks included. skip: ids not to be picked (they still lie there, in the way of others)."""
    from .vision_io import without
    gone, pairs = [], []
    for i in range(n):
        left = without(res, gone)
        left["parts"] = [p for p in left["parts"] if p["id"] not in skip]
        try:
            pen, cap = pick_part(left, "housing", cfg), pick_part(left, "cap", cfg)
        except RuntimeError as e:
            raise RuntimeError(f"{n} assemblies asked for, usable parts for only {i}: {e}") from None
        pairs.append((pen, cap))
        gone += [pen["id"], cap["id"]]
    return pairs


def sync_mode(cfg) -> str:
    m = str(cfg["fast"].get("sync", "ds"))
    if m not in ("ds", "events"):
        raise ValueError(f"fast.sync must be 'ds' or 'events', not '{m}'")
    if cfg["fast"].get("turns"):
        return "events"
    return m


USUAL = [[0.0, 0.0, 0.0], [0.0, 0.0]]                           # drop_ways: nothing moved, turned or gone around


class Planner:
    def __init__(self, cfg, calib, va_cfg, kin_franka: Kin, kin_heal: Kin, speed=1.0, heal_limit=HEAL_DEFAULT_LIMIT,
                 guard=None):
        self.drop_T = None                                     # where Franka last lets go of a pen (world)
        self.way = USUAL                                       # the one of _ways() in use
        self.guard, self.last = guard, None                    # guard: detour.Guard, None = paths are not changed
        self.cfg, self.f, self.calib, self.va = cfg, cfg["fast"], calib, va_cfg
        self.kin = dict(franka=kin_franka, heal=kin_heal)
        self.speed, self.heal_limit = speed, heal_limit
        self.ds = sync_mode(cfg) == "ds"
        self.home = {w: np.asarray(cfg[w]["home_joints"], float) for w in ("franka", "heal")}

    def world(self, which, q):
        T = self.kin[which].fk(q)
        return T if which == "heal" else inv_T(self.calib.T_franka_world) @ T

    def traj(self, which, q0, ways, name, margin=None, slow=False):
        """slow: --speed does not slow these (already slow) moves down further."""
        c = self.cfg[which]
        reach = {w.name: w.T for w in ways}
        if which == "heal":
            plan.check_reach(reach, np.eye(4), c["max_reach_m"], "HEAL")
        else:
            plan.check_reach(reach, self.calib.franka_base_in_world(), c["max_reach_m"], "Franka")
            ways = [Way(w.name, self.calib.to_franka(w.T), w.r, w.v) for w in ways]
        s = 1.0 if slow else self.speed
        ways = [Way(w.name, w.T, w.r, None if w.v is None else w.v * s) for w in ways]
        v, a, _ = limits(self.cfg, which, s, self.heal_limit)
        return build(self.kin[which], q0, ways, v_max=float(self.f[which]["v_max"]) * s, vmax=v, amax=a,
                     margin=float(c.get("joint_limit_margin_rad", 0.1) if margin is None else margin),
                     posture=self.home["franka"] if which == "franka" else None, name=f"{which} {name}")

    def _rise(self, T_from, T_to, z, r=0.04):
        """Up to z, across at z: no way over a tray rim lower than that."""
        return [Way(k, T, r) for k, T in plan.transit(T_from, T_to, z)]

    def _aside(self, T):
        """From the drop: up, then aside (drop_ways), before Franka turns to where it goes next. [] = not wanted."""
        v = self.way[1]
        if not np.any(v) or self.drop_T is None or np.linalg.norm(T[:3, 3] - self.drop_T[:3, 3]) > 0.02:
            return []
        up = _up(T, 0.05)
        return [Way("clear", up, 0.02), Way("aside", _shift(up, np.array([v[0], v[1], 0.0])), 0.04)]

    def _ways(self):
        """fast.drop_ways: other places in the drop tray and ways off it, for an obstacle near it. Without one: the usual."""
        return [USUAL] if self.guard is None or not self.guard.obstacles else self.f.get("drop_ways") or [USUAL]

    def _drop_at(self, T, y):
        """Franka's usual drop pose moved and turned about the pen's middle as self.way says. y: drop_spread_y_m."""
        dx, dy, deg, dz = (float(v) for v in [*self.way[0], 0.0][:4])                 # the height may be left out
        c, a = np.asarray(self.cfg["assembly"]["drop"]["pen_center_world"], float), np.radians(deg)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        out = np.array(T, float)
        out[:3, :3] = R @ out[:3, :3]
        # beside an obstacle there is no room to spread the pens: they fall on one another
        out[:3, 3] = R @ (out[:3, 3] - c) + c + [dx, dy + (y if self.way[0] == USUAL[0] else 0.0), dz]
        return out

    def choose_and_plan(self, res, n, pick_part, q_franka, q_heal, z_franka, z_heal, log=lambda s: None):
        """Pairs and their paths, chosen cycle by cycle as in the run: a part that cannot be reached from where the arm is
        now (HEAL's first pick starts at home) is tried again in the next cycle."""
        from .vision_io import without
        at, pairs, out = self.start(q_franka, q_heal, z_franka, z_heal), [], []
        for i in range(n):
            left = without(res, [p["id"] for pair in pairs for p in pair])
            try:
                c, at = self.next_cycle(left, at, i, pick_part, log)
            except RuntimeError as e:
                raise RuntimeError(f"{n} assemblies asked for, only {i} can be planned: "
                                   + str(e).split("usable parts for only 0: ")[-1]) from None
            pairs.append((c.pen, c.cap))
            out.append(c)
        return pairs, out, self.go_home(at)

    def start(self, q_franka, q_heal, z_franka, z_heal):
        """Where a run starts: (Franka's joints, HEAL's joints, HEAL's way off the last pen)."""
        self.z = dict(franka=z_franka, heal=z_heal)
        return np.asarray(q_franka, float), np.asarray(q_heal, float), None

    def cycle(self, at, i, pen, cap):
        """Assembly i starting where the last one ended (at). Returns (Cycle, where it ends). With an obstacle: with the first
        of drop_ways after which Franka can also get home."""
        ways, was, why = self._ways(), (self.way, self.drop_T, self.last), None
        for w in ways:
            self.way, self.drop_T, self.last = [w[0], was[0][1]], was[1], was[2]        # off the last drop: as was found for it
            try:
                c, end = self._cycle(at, i, pen, cap)
                self.way = c.way = w
                if len(ways) > 1:
                    self.go_home(end)
                return c, end
            except (PartError, ValueError, RuntimeError) as e:
                why = why or (e if isinstance(e, PartError) else PartError(pen, e))
        self.way, self.drop_T, self.last = was
        raise why

    def _cycle(self, at, i, pen, cap):
        d = plan.unit(np.asarray(self.cfg["assembly"]["taught"]["push_dir_world"], float))
        c, part = Cycle(pen, cap), pen
        try:
            qf = self._plan_franka(c, i, at[0], self.z["franka"], d)
            part = cap
            qh, off = self._plan_heal(c, i, at[1], self.z["heal"], d, at[2])
            if self.guard is not None:
                part, c.before = pen, self.guard.drops.get(i - 1)
                self.guard.cycle(c, i, "franka")
                part = cap
                self.guard.cycle(c, i, "heal")
                self.guard.note(c, i)
        except (ValueError, RuntimeError) as e:
            raise PartError(part, e) from None
        self.last = i
        return c, (qf, qh, off)

    def replan(self, which, c, i, q, part):
        """Cycle i again for one arm, standing at joints q on its way to the pick, with part instead of the planned one.
        Returns (Cycle, that arm's joints at the end, HEAL's way off the capped pen or None)."""
        d = plan.unit(np.asarray(self.cfg["assembly"]["taught"]["push_dir_world"], float))
        new = Cycle(c.pen, c.cap, dict(c.franka), dict(c.heal), c.franka_info, c.heal_info, c.before)
        self.way = new.way = c.way or USUAL                     # the drop stays where it was planned
        new.seen, new.hold = c.seen, c.hold
        if which == "franka":
            new.pen = part
            end = self._plan_franka(new, i, q, self.z["franka"], d)
            if self.guard is not None:
                self.guard.cycle(new, i, "franka", c)
            return new, end, None
        new.cap = part
        end, off = self._plan_heal(new, i, q, self.z["heal"], d, None, again=True)
        if self.guard is not None:
            self.guard.cycle(new, i, "heal")
        return new, end, off

    def next_cycle(self, res, at, i, pick, log=lambda s: None):
        """The most convenient pair of this detection that both arms can reach."""
        skip = []
        while True:
            (pen, cap), = choose_parts(res, self.cfg, 1, pick, skip)
            try:
                return self.cycle(at, i, pen, cap)
            except PartError as e:
                log(f"   left out: {e}")
                skip.append(e.id)

    def go_home(self, at):
        home_T = {w: self.world(w, self.home[w]) for w in self.home}
        Tf, off = self.world("franka", at[0]), at[2] or []
        side = self._aside(Tf)
        Th = off[-1].T if off else self.world("heal", at[1])
        cap_m = self.cfg["heal"].get("cap_joint_limit_margin_rad", 0.1)
        paths = dict(
            franka=self.traj("franka", at[0], side + self._rise(side[-1].T if side else Tf, home_T["franka"], self.z["franka"])
                             + [Way("home", home_T["franka"])], "home"),
            heal=self.traj("heal", at[1], off + self._rise(Th, home_T["heal"], self.z["heal"], 0.03)
                           + [Way("home", home_T["heal"])], "home", margin=cap_m))
        return paths if self.guard is None else self.guard.home(paths, self.last)

    def plan(self, pairs, q_franka, q_heal, z_franka, z_heal):
        """All cycles, starting at the live joints; both arms end at home."""
        at, out = self.start(q_franka, q_heal, z_franka, z_heal), []
        for i, (pen, cap) in enumerate(pairs):
            c, at = self.cycle(at, i, pen, cap)
            out.append(c)
        return out, self.go_home(at)

    def _plan_franka(self, c, i, qf, z_franka, d):
        """Franka's paths of cycle i from joints qf; returns its joints at the end."""
        f, pen, touch, tv, lift_r = self.f, c.pen, float(self.f["touch_dist_m"]), float(self.f["touch_v"]), 0.03
        Tf = self.world("franka", qf)
        g, info = plan.franka_pick(pen, self.cfg, self.va, Tf, None)
        up = float(f["pick_raise_m"])
        grasp = _up(g["grasp"], up)
        pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], self.cfg)["present"]
        stage = _shift(pres, d * float(f["stage_back_m"]))
        c.franka_info = info
        side = self._aside(Tf) if i else []
        c.franka["pick"] = self.traj("franka", qf, side + self._rise(side[-1].T if side else Tf, grasp, z_franka) + [
            Way("above", _up(grasp, touch)), Way("grasp", grasp, v=tv)], f"pick {i + 1}")
        lift = [Way("off", _up(grasp, 0.02), 0.01, 2 * tv), Way("lift", _up(grasp, 0.14), lift_r)]
        slide = Way("present", pres, v=float(f["slide_v"]))
        if self.ds:
            c.franka["meet"] = self.traj("franka", c.franka["pick"].q[-1], lift + [Way("stage", stage, 0.03), slide],
                                         f"meet {i + 1}")
            q_pres = c.franka["meet"].q[-1]
        else:
            c.franka["stage"] = self.traj("franka", c.franka["pick"].q[-1], lift + [Way("stage", stage)], f"lift {i + 1}")
            c.franka["slide"] = self.traj("franka", c.franka["stage"].q[-1], [slide], f"slide in {i + 1}")
            q_pres = c.franka["slide"].q[-1]
        L = float(pen.get("length_mm") or 134.0) / 1000.0
        drop = plan.franka_drop(info["nib_in_tcp_m"], info["axis_in_tcp"], L, self.cfg)
        ys = f.get("drop_spread_y_m") or [0.0]
        drop = self._drop_at(drop, float(ys[i % len(ys)]))
        c.franka["drop"] = self.traj("franka", q_pres, [
            Way("apart", _shift(pres, d * float(f["back_off_m"])), 0.03), Way("drop", drop)], f"drop {i + 1}")
        self.drop_T = drop
        if not f.get("park"):
            return c.franka["drop"].q[-1]
        # --look: up and back from where obstacles are put, before the cameras look and the next path starts
        up = _up(drop, float(f["park"][2]))
        c.franka["park"] = self.traj("franka", c.franka["drop"].q[-1], [
            Way("up", up, 0.02), Way("park", _shift(up, np.array([f["park"][0], f["park"][1], 0.0])))], f"step back {i + 1}")
        return c.franka["park"].q[-1]

    def _plan_heal(self, c, i, qh, z_heal, d, part_of, again=False):
        """HEAL's paths of cycle i; returns (its joints after the push, its way off the capped pen). again: it stopped on
        its way to the cap, maybe low in the tray: up to the hover height before it goes across."""
        f, cap, touch, tv, lift_r = self.f, c.cap, float(self.f["touch_dist_m"]), float(self.f["touch_v"]), 0.03
        up, cap_m = float(f["pick_raise_m"]), self.cfg["heal"].get("cap_joint_limit_margin_rad", 0.1)
        Th = self.world("heal", qh)
        g, info = plan.heal_pick(cap, self.cfg, self.va, Th, None)
        g = {k: _up(T, up) for k, T in g.items()}
        c.heal_info = info
        ways = part_of or []
        ways = ways + self._rise(ways[-1].T if ways else Th, g["hover"],
                                 z_heal if i == 0 else float(g["hover"][2, 3]) if again else None, 0.03)
        c.heal["pick"] = self.traj("heal", qh, ways + [
            Way("hover", g["hover"], 0.03), Way("above", _up(g["grasp"], touch), 0.01),
            Way("grasp", g["grasp"], v=tv)], f"pick {i + 1}", margin=min(cap_m, 0.1) if i else None)
        goals = plan.heal_insert(info["open_end_in_ee_m"], info["axis_in_ee"], self.cfg)
        goals = {k: _shift(T, np.asarray(f["heal_line_offset_world_m"], float)) for k, T in goals.items()}
        lift = [Way("off", _up(g["grasp"], 0.03), 0.015, 2 * tv), Way("lift", g["lift"], lift_r),
                Way("approach", goals["approach"], 0.03), Way("pre", goals["pre"])]
        c.p_pre = goals["pre"][:3, 3].copy()
        soft = float(f["push_m"]) - float(f["push_last_m"])               # from here on gently
        free = min(float(f["push_free_m"]), soft)
        push = [Way("near", _shift(goals["pre"], d * free), v=float(f["push_free_v"])),
                Way("soft", _shift(goals["pre"], d * soft), v=float(f["push_v"])),
                Way("push", _shift(goals["pre"], d * float(f["push_m"])), v=float(f["push_last_v"]))]
        if self.ds:                     # one path; --speed must not slow the push, as with slow=True below
            push = [Way(w.name, w.T, w.r, w.v / self.speed) for w in push]
            last = c.heal["roll"] = self.traj("heal", c.heal["pick"].q[-1], lift + push, f"push {i + 1}", margin=cap_m)
        else:
            c.heal["lift"] = self.traj("heal", c.heal["pick"].q[-1], lift, f"lift {i + 1}", margin=cap_m)
            last = c.heal["push"] = self.traj("heal", c.heal["lift"].q[-1], push, f"push {i + 1}", margin=cap_m, slow=True)
        end = _shift(goals["pre"], d * float(f["push_m"]))
        return last.q[-1], [Way("apart", _shift(end, -d * float(f["back_off_m"])), 0.02)]


def estimate(cycles, go_home, cfg, grip=None):
    """Times (s) of every hand-over event, from the planned paths and measured gripper times. Returns
    ([dict per cycle], total)."""
    g = dict(franka_close=1.2, franka_open=0.5, heal_close=2.2, heal_open=2.2, settle=0.35)
    g.update(grip or {})
    turns, t = bool(cfg["fast"].get("turns")), 0.0
    tf = th = 0.0
    out, s = [], g["settle"]
    for c in cycles:
        F, H = c.franka, c.heal
        if turns:
            f_stage = t + F["pick"].T + s + g["franka_close"] + F["stage"].T + s
            pre = f_stage + H["pick"].T + s + g["heal_close"] + H["lift"].T + s
            clear, push = pre, pre + F["slide"].T + s
            present, end = push, push + H["push"].T
        elif "roll" in H:
            p = ds_sync.params(cfg)
            grasped = tf + F["pick"].T + s + g["franka_close"]
            h_up = th + H["pick"].T + s + g["heal_close"]
            clear, f_stage = h_up + H["roll"].marks["approach"], grasped + F["meet"].marks["stage"]
            pre, near = h_up + H["roll"].marks["pre"], h_up + H["roll"].marks["near"]
            present = max(clear - f_stage, 0.0) + grasped + F["meet"].T + p["settle_s"]
            push = max(near, present)
            end = push + H["roll"].T - H["roll"].marks["near"]
        else:
            f_stage = tf + F["pick"].T + s + g["franka_close"] + F["stage"].T
            h_lift = th + H["pick"].T + s + g["heal_close"]
            clear, pre = h_lift + H["lift"].marks["approach"], h_lift + H["lift"].T + s
            present = max(clear, f_stage) + F["slide"].T + s
            push = max(pre, present)
            end = push + H["push"].T
        released = end + s + g["heal_open"]
        dropped = released + F["drop"].T + s + g["franka_open"]
        out.append(dict(franka_ready=f_stage, heal_clear=clear, heal_pre=pre, present=present, push=push,
                        released=released, dropped=dropped))
        tf, th, t = dropped, released, dropped
        if "park" in F:                                         # --look: both arms wait for the pictures and the new plan
            tf = th = t = dropped + F["park"].T + s + float(cfg["fast"].get("look_s", 3.0))
    if turns:
        return out, t + go_home["heal"].T + go_home["franka"].T
    return out, max(tf + go_home["franka"].T, th + go_home["heal"].T)


# ============================================================================ execution
class Stopped(RuntimeError):
    pass


def resistance(ref, tip, d, thr=0.0015, base_n=30, hold=5):
    """Where the push met resistance: HEAL's travel (m) from where it stays at least thr further behind its plan along the
    push than on the free part at the start. None: never. A position measure, HEAL has no force sensing."""
    lag = (np.asarray(ref, float) - np.asarray(tip, float)) @ d
    if len(lag) <= base_n + hold:
        return None
    over = lag - np.median(lag[:base_n]) > thr
    run = np.convolve(over[base_n:], np.ones(hold), "valid") >= hold
    return int(np.argmax(run)) + base_n if run.any() else None


class SideLoad:
    """Ends a push while HEAL's tip is only a little beside its line. 2026-12-29: in 10 of the 11 pushes that broke off it had been
    pushed 0.9 to 1.1 mm sideways, twice seen together with Franka's cartesian_reflex, which ends the whole launch.
    side(tip) -> None: go on; 'seated': far enough on, open; 'blocked': too early, both arms stop. The offset on the free
    part, before the cap can touch, is not counted. Two readings in a row, so that one bad one does not end a push."""

    def __init__(self, f, origin, d):
        self.o, self.d = np.asarray(origin, float), np.asarray(d, float)
        self.stop_m, self.done_m = float(f["side_stop_m"]), float(f["side_done_m"])
        self.late_from, self.late_m = (float(v) for v in f["side_late"])
        self.free, self.base, self.n, self.at, self.side = float(f["push_free_m"]) + 0.003, [], 0, 0.0, 0.0

    def __call__(self, tip):
        v = np.asarray(tip, float) - self.o
        self.at = float(v @ self.d)
        s = (v - self.at * self.d)[:2]
        if self.at < self.free:
            self.base.append(s)
            return None
        self.side = float(np.linalg.norm(s - (np.median(self.base, axis=0) if self.base else 0.0)))
        limit = self.late_m if self.late_from <= self.at < self.done_m else self.stop_m
        self.n = self.n + 1 if self.side > limit else 0
        return None if self.n < 2 else "seated" if self.at >= self.done_m else "blocked"


def side_load(f, origin, d):
    """SideLoad, or None when fast.side_stop_m is missing or 0 (switched off)."""
    return SideLoad(f, origin, d) if float(f.get("side_stop_m") or 0.0) > 0 else None


def save_push(cfg, name, rows, how, folder=None, origin=None):
    """One push as a CSV: planned travel (delayed by the arm's lag, as the contact check uses it), measured travel along
    the push, and the distance the arm is behind, plus one line in pushes.csv: how it ended and where it met resistance.
    rows: (t, planned tip position, measured tip position). origin: where travel 0 is (default: the first row). Never
    raises: a file that cannot be written must not disturb a run."""
    try:
        if not rows or not cfg["fast"].get("record_push", True):
            return None
        t, ref, tip = (np.array(v, float) for v in zip(*rows))
        d = plan.unit(np.asarray(cfg["assembly"]["taught"]["push_dir_world"], float))        # HEAL's base = world
        o = ref[0] if origin is None else np.asarray(origin, float)
        folder = os.path.join(os.path.expanduser(folder or cfg["vision"]["data_dir"]), "pushes")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}_{name.replace(' ', '_')}.csv")
        behind = 1000 * np.linalg.norm(ref - tip, axis=1)
        k = resistance(ref, tip, d, float(cfg["fast"].get("resist_lag_m", 0.0015)))
        met = "" if k is None else f"{1000 * (tip[k] - o) @ d:.1f}"
        np.savetxt(path, np.column_stack([t, 1000 * (ref - o) @ d, 1000 * (tip - o) @ d, behind, 1000 * tip]),
                   fmt="%.3f", delimiter=",", comments="",
                   header=f"# {name}: {how}; resistance at {met or 'none'} mm\n"
                          "t_s,planned_mm,measured_mm,behind_mm,tip_x_mm,tip_y_mm,tip_z_mm")
        table = os.path.join(folder, "pushes.csv")
        new = not os.path.exists(table)
        with open(table, "a") as f:
            if new:
                f.write("file,push,ended,planned_end_mm,measured_end_mm,resistance_at_mm,most_behind_mm\n")
            f.write(f"{os.path.basename(path)},{name},{how},{1000 * (ref[-1] - o) @ d:.1f},{1000 * (tip[-1] - o) @ d:.1f},"
                    f"{met},{behind.max():.2f}\n")
        return path
    except Exception as e:  # noqa: BLE001
        print(f"   (push not recorded: {e})", flush=True)
        return None


class Drive:
    """One arm: follows planned trajectories, stops both arms when something is wrong."""

    board, planner, fix, cycle, after, eta, tk = None, None, None, -1, None, 0.0, None
    syncs = ()
    hold = None        # watch.Hold: something is in the work area, stand still

    def held(self):
        return self.hold is not None and self.hold.held(self.now())

    def _still(self, t0, t1):
        """For timeouts: the time spent in a pause does not count. Returns (t0, now)."""
        now = self.now()
        return (t0 + now - t1 if self.held() else t0), now

    def __init__(self, which, cfg, stop, heal_limit, log):
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
        from .robots import Arm
        self.which, self.cfg, self.c, self.f = which, cfg, cfg[which], cfg["fast"]
        self.stop, self.log, self.Msg = stop, log, Float64MultiArray
        self.node = rclpy.create_node(f"ppa_fast_{which}")
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        arm = Arm(self.ex, self.node, cfg, which)
        arm._build_chain()
        self.kin = Kin(arm._chain, arm.limits)
        _, _, self.hard = limits(cfg, which, 1.0, heal_limit)
        self.acc = float(self.f[which]["joint_acc"])
        self.q, self.q_t, names = None, 0.0, list(self.c["joint_names"])

        def js(m):
            d = dict(zip(m.name, m.position))
            if all(n in d for n in names):
                self.q, self.q_t = np.array([d[n] for n in names], float), time.monotonic()
        self.node.create_subscription(JointState, self.c["joint_states_topic"], js, qos_profile_sensor_data)
        self.pub = self.node.create_publisher(Float64MultiArray, self.c["velocity_command_topic"], 1)
        if which == "heal":
            from .robots import HealGripper
            self.grip = HealGripper(self.ex, self.node, dict(self.c["gripper"], settle_s=self.f["heal"]["settle_s"]))
        else:
            from .robots import FrankaGripper
            self.grip = FrankaGripper(self.ex, self.node, self.c["gripper"])
        # While waiting (events, grippers): keep commanding zero. Franka's controller low-pass filters its commands, so a
        # few zeros at the end of a move leave a rest of speed in the filter and the arm creeps on.
        self.idle = True
        zero = np.zeros(len(names))
        self.node.create_timer(0.01, lambda: self.send(zero) if self.idle else None)
        t0 = time.monotonic()
        while self.q is None or self.pub.get_subscription_count() == 0:
            self.ex.spin_once(timeout_sec=0.02)
            if time.monotonic() - t0 > 10.0:
                raise RuntimeError(f"{which}: no joint states, or its velocity controller is not active")

    def now(self):
        return time.monotonic()

    def spin(self):
        self.ex.spin_once(timeout_sec=0.005)
        self.share()

    def close(self):
        import rclpy
        rclpy.try_shutdown()

    def world(self, q):
        return self.planner.world(self.which, q)

    def share(self):
        """Tells the other arm where this one is (at most every 10 ms)."""
        t = self.now()
        if self.board is None or t - getattr(self, "_shared", -1.0) < 0.0099:
            return
        self._shared = t
        dev = self.after() if self.after is not None else ()
        self.board.put(self.which, self.cycle, max(self.eta, t) if self.cycle >= 0 else -1.0, self.q_t, *dev)

    def tk_lagged(self, t):
        """Phase of the plan the arm should be at now, its lag taken into account."""
        ts, ss = zip(*self.tk.past_s)
        return float(np.interp(t - self.tk.lag, ts, ss))

    def send(self, qd):
        m = self.Msg()
        m.data = [float(v) for v in qd]
        self.pub.publish(m)

    def spin_until(self, t):
        while True:
            left = t - time.monotonic()
            self.ex.spin_once(timeout_sec=max(min(left, 0.005), 0.0))
            self.share()
            if left <= 0:
                return

    def _nap(self, dt):
        self.spin_until(self.now() + dt)

    def wait(self, ev, what, timeout=90.0):
        t0 = t1 = self.now()
        while not ev.is_set():
            self.spin()
            t0, t1 = self._still(t0, t1)
            if self.stop.is_set():
                raise Stopped(f"{self.which} stopped while waiting for {what}")
            if self.now() - t0 > timeout:
                raise RuntimeError(f"{self.which}: waited {timeout:.0f} s for {what}")

    def next_plan(self, plans, timeout=60.0):
        t0 = t1 = self.now()
        while True:
            t0, t1 = self._still(t0, t1)
            try:
                return plans.get_nowait()
            except queue.Empty:
                self.spin()
            if self.stop.is_set():
                raise Stopped(f"{self.which} stopped while waiting for its next path")
            if self.now() - t0 > timeout:
                raise RuntimeError(f"{self.which}: no next path after {timeout:.0f} s")

    def run(self, tr: Traj, tol=0.001, marks=None, contact=None, interrupt=None, sync=None, contact_from=None,
            origin=None, side=None):
        """Follow tr and settle within tol (m) of its end. marks: {time: function called then}. contact: this far
        behind the plan ends the move ('contact') instead of being an error. interrupt(t): asked every step, True brakes
        the arm where it is ('interrupted'). sync: paces the move (ds_sync). contact_from: contact counts from this mark
        on. origin: zero of the recorded push. side: SideLoad, ends a push ('side') before the sideways load gets too high.
        Returns 'reached', 'contact', 'side' or 'interrupted'."""
        if np.abs(self.q - tr.q[0]).max() > 0.05:
            raise RuntimeError(f"{tr.name}: the arm is not where this move starts (off by "
                               f"{np.degrees(np.abs(self.q - tr.q[0]).max()):.1f} deg)")
        lag = float(self.f[self.which]["lag_s"])
        lim, ki = (np.full(len(self.q), self.hard), np.full(len(self.q), self.acc)), 6.0 if contact is None else 0.0
        if sync is None:                                       # a push must not press harder and harder at its end
            tk = Tracker(tr, *lim, lag, ki=ki)
        else:
            tk = ds_sync.PhaseTracker(tr, *lim, lag, sync, self.kin.jac, ki_end=ki, ramp=sync.p["ramp_per_s"])
        self.tk, s_contact = tk, tr.marks[contact_from] if contact_from else 0.0
        todo = sorted((marks or {}).items(), key=lambda m: m[0])
        t0 = nxt = last = self.now()
        ahead = 0.0                                            # time in the plan; stands still during a pause
        if self.held():
            tk.pace = tk.rate = 0.0
        how, why, held, rec = "reached", None, 0, []
        self.idle = False
        try:
            while True:
                nxt += 0.01
                self.spin_until(nxt)
                now = self.now()
                nxt = max(nxt, now - 0.02)
                if sync is None:
                    if self.hold is not None:
                        tk.pace = tk.next_pace(ahead, self.held(), min(now - last, 0.03))
                        ahead += (now - last) * tk.pace
                        t = ahead
                    else:
                        t = now - t0
                else:
                    t, tk.pace = now - t0, 0.0 if self.held() else 1.0
                last = now
                if self.stop.is_set():
                    raise Stopped(f"{tr.name}: stopped")
                if now - self.q_t > 0.2:
                    raise RuntimeError(f"{tr.name}: no joint states for {now - self.q_t:.2f} s")
                if interrupt is not None and interrupt(t):
                    how = "interrupted"
                    break
                cmd = tk.step(t, self.q)
                s = tk.where(t)
                pressing = contact is not None and s >= s_contact
                while todo and s >= todo[0][0]:
                    todo.pop(0)[1]()
                q_ref = self.q + tk.e
                p_ref, p_now = self.kin.fk(q_ref)[:3, 3], self.kin.fk(self.q)[:3, 3]
                off = float(np.linalg.norm(p_ref - p_now))
                if pressing:
                    rec.append((t, p_ref, p_now))
                    if side is not None and side(p_now):
                        how = "side"
                        break
                if pressing and off > contact:
                    how = "contact"
                    break
                if off > float(self.f["max_lag_m"]):
                    raise RuntimeError(f"{tr.name}: {off * 1000:.0f} mm behind its plan (blocked?)")
                over = tk.over(t)
                if over > lag:
                    err = self.kin.err(self.q, tr.T_end)
                    p, a = np.linalg.norm(err[:3]), np.linalg.norm(err[3:])
                    held = held + 1 if p < tol and a < 0.01 else 0
                    if held >= 3:
                        break
                    if contact is not None and over > lag + 0.3:
                        why = f"pressing, {p * 1000:.1f} mm short"
                        break
                    if over > lag + 2.5:
                        if p < 0.003 and a < 0.02:
                            why = f"settled {p * 1000:.1f} mm off"
                            break
                        raise RuntimeError(f"{tr.name}: ended {p * 1000:.1f} mm / {np.degrees(a):.1f} deg off its goal")
                self.send(cmd)
        finally:
            self.brake(tk)
            if contact is not None:
                save_push(self.cfg, tr.name, rec, how, origin=origin)
        for _, fn in todo:
            fn()
        self.log(f"{tr.name}: {self.now() - t0:.1f} s ({how}{', ' + why if why else ''})")
        return how

    def plan_again(self, c, i, cands):
        """Paths of cycle i from where this arm stands, for the first of cands it can reach. The zeros keep going out."""
        out, why, q0 = [], [], self.q.copy()

        def work():
            for p in cands:
                try:
                    out.append((*self.planner.replan(self.which, c, i, q0, p), p))
                    return
                except Exception as e:  # noqa: BLE001
                    why.append(f"{p['label']} #{p['id']}: {e}")
        t0, th = self.now(), threading.Thread(target=work, daemon=True)
        th.start()
        while th.is_alive():
            self.spin()
            if self.stop.is_set():
                raise Stopped(f"{self.which} stopped while planning again")
        if not out:
            raise RuntimeError(f"pick {i + 1}: the part moved and no new path works ({'; '.join(why)}). Nothing grasped")
        self.log(f"pick {i + 1}: new path to {out[0][3]['label']} #{out[0][3]['id']} ({self.now() - t0:.1f} s)")
        return out[0]

    def brake(self, tk):
        t = self.now()
        while np.abs(tk.last).max() > 1e-3 and self.now() - t < 3.0:
            v = tk.brake()
            self.send(v)
            self._nap(0.01)
        for _ in range(3):
            self.send(np.zeros_like(tk.last))
            self._nap(0.002)
        self.idle = True


def _pick(a, i, c, ev, q):
    """The move onto the part. Until just before the last centimetres the camera may send a new pose (LastCheck)."""
    if a.fix is None:
        a.run((c.franka if a.which == "franka" else c.heal)["pick"])
        return c
    closed, gate = ev["closed_" + a.which][i], float(a.f["last_check"]["gate_s"])
    while True:
        tr, got = (c.franka if a.which == "franka" else c.heal)["pick"], []
        t0, t1 = tr.marks.get("apart", 0.0), tr.marks["above"] - gate       # HEAL first gets clear of the capped pen

        def moved(t):
            if t > t1:
                closed.set()
            elif t >= t0:
                try:
                    k, cands = a.fix.get_nowait()
                    if k == i:                                              # else: came too late for its own cycle
                        got.append(cands)
                except queue.Empty:
                    pass
            return bool(got)
        if a.run(tr, interrupt=moved) != "interrupted":
            closed.set()
            return c
        a.spin_until(a.now() + 0.3)                                # standing still, fresh joint angles
        c, end, off, part = a.plan_again(c, i, got[0])
        if a.planner.guard is not None:
            only_one(a, i, c, ev["replans"])
        q.put(("replanned", a.which, i, part, end, off))


def only_one(a, i, c, notes):
    """With obstacles: when both arms have planned assembly i again, neither path was checked against the other's new one. If
    one of them is a detour both arms stop. notes: per assembly and arm 0 = as planned, 1 = planned again, 2 = and a detour."""
    k = 0 if a.which == "franka" else 1
    paths = c.franka if a.which == "franka" else c.heal
    with notes.get_lock():
        mine = notes[2 * i + k] = 2 if any("(detour)" in t.name for t in paths.values()) else 1
        other = notes[2 * i + 1 - k]
    if other and max(mine, other) == 2:
        raise RuntimeError(f"pick {i + 1}: pen and cap both moved and an obstacle is in the way: the two new paths were not "
                           "checked against each other. Nothing grasped")


def _child(which, cfg, plans, ev, stop, heal_limit, q, fix=None, again=None, board=None, make=None):
    """Process of one arm. plans: queue of ('cycle', i, Cycle) and at last ('home', None, Traj). ev: hand-over events.
    make: another Drive (simulation)."""
    signal.signal(signal.SIGINT, lambda *_: stop.set())        # Ctrl-C: brake along the ramp, never a hard kill
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    work(which, cfg, plans, ev, stop, heal_limit, q, fix, again, board, make)


def work(which, cfg, plans, ev, stop, heal_limit, q, fix=None, again=None, board=None, make=None):
    """One arm's whole run."""
    a, t0 = None, [time.monotonic()]

    def log(s):
        q.put(("log", f"[{which:6s} {(a.now() if a else time.monotonic()) - t0[0]:6.1f}] {s}"))
    try:
        a = (make or Drive)(which, cfg, stop, heal_limit, log)
        a.fix, a.say, a.hold = fix, q.put, ev.get("watch")
        a.board = None if board is None else ds_sync.Board.__new__(ds_sync.Board)
        if board is not None:
            a.board.a = board
        calib, va, speed, a_z, *guard = again
        a.planner = Planner(cfg, calib, va, a.kin, a.kin, speed, heal_limit,      # only this arm's paths are asked of it
                            guard[0] if guard else None)
        a.planner.z = a_z
        q.put(("up", which))
        a.wait(ev["go"], "the start")
        t0[0] = a.now()
        a.grip.open()                                           # Franka: part-closed to 24 mm before it leaves
        turns, done = bool(cfg["fast"].get("turns")), -1
        while True:
            what, i, c = a.next_plan(plans, float(cfg["fast"].get("plan_wait_s", 60.0)))
            if what == "cycle" and c.seen is not None and a.planner.guard is not None:
                a.planner.guard.now(c.seen)                     # a new path on the way to the pick knows them, too
            if what == "home":
                if turns and which == "heal" and done >= 0:     # one at a time: HEAL first, Franka stands over the bin
                    a.wait(ev["dropped"][done], "Franka to drop the pen", 700.0)
                if turns and which == "franka":
                    a.wait(ev["heal_home"], "HEAL to be home")
                a.run(c, tol=0.004)
                if which == "heal":
                    ev["heal_home"].set()
                break
            a.cycle, a.after = i, None
            (_franka if which == "franka" else _heal)(a, i, c, ev, q)
            done = i
        q.put(("done", which))
    except Stopped as e:
        q.put(("stopped", str(e)))
    except BaseException as e:  # noqa: BLE001
        stop.set()
        q.put(("error", f"{which}: {e}"))
    finally:
        try:                                                    # let the zeros take effect before the topic closes
            if a is not None:
                a.spin_until(a.now() + 0.5)
                a.close()
        except Exception:  # noqa: BLE001
            pass


def _franka(a, i, c, ev, q):
    turns = bool(a.f.get("turns"))
    grip_s = float(a.f["franka"].get("close_s", 1.35)) + 0.35
    if "meet" in c.franka:                                      # first guess of the meeting, for HEAL's pace
        a.eta = a.now() + c.franka["pick"].T + grip_s + c.franka["meet"].T + ds_sync.params(a.cfg)["settle_s"]
    c = _pick(a, i, c, ev, q)
    if "meet" in c.franka:
        a.eta = a.now() + grip_s - 0.35 + c.franka["meet"].T + ds_sync.params(a.cfg)["settle_s"]
    a.grip.grasp()
    q.put(("state", dict(franka_grasp=c.franka_info), i))
    if "meet" in c.franka:
        tr = c.franka["meet"]
        T0 = inv_T(a.planner.calib.T_franka_world) @ tr.T_end
        sync = ds_sync.FrankaMeet(a, i, tr, ev["clear"][i], T0, c.franka_info["nib_in_tcp_m"])
        sync.first = ev["staged"][i] if c.hold else None
        a.run(tr, tol=0.0008, sync=sync)
    else:
        a.run(c.franka["stage"], tol=0.004)
        ev["staged"][i].set()
        if turns:
            a.wait(ev["at_pre"][i], "HEAL to bring its cap")
        a.wait(ev["clear"][i], "HEAL's hand to be out of the tray")
        a.run(c.franka["slide"], tol=0.0008)
    a.share()
    ev["present"][i].set()
    q.put(("state", dict(franka_presented=True), i))
    a.wait(ev["released"][i], "HEAL to release the cap", 700.0)
    a.after = None
    a.run(c.franka["drop"], tol=0.005)
    a.grip.open()
    if "park" in c.franka:
        a.run(c.franka["park"], tol=0.005)
    ev["dropped"][i].set()
    q.put(("cycle", i))


def _heal(a, i, c, ev, q):
    turns = bool(a.f.get("turns"))
    if turns:
        a.wait(ev["staged"][i], "Franka to bring its pen")
    if "roll" in c.heal:                                        # first guess of the meeting, for Franka's pace
        a.eta = a.now() + c.heal["pick"].T + 0.35 + float(a.f["heal"].get("close_s", 2.2)) + c.heal["roll"].marks["near"]
    c = _pick(a, i, c, ev, q)
    a.grip.close()
    q.put(("state", dict(heal_grasp=c.heal_info), i))
    contact, d = float(a.f["contact_stop_m"]), plan.unit(np.asarray(a.cfg["assembly"]["taught"]["push_dir_world"], float))

    side = side_load(a.f, c.p_pre, d)

    def clear():
        ev["clear"][i].set()
        q.put(("clear", i))
    if "roll" in c.heal:
        def opened():
            q.put(("state", dict(heal_at_pre=True), i))
            q.put(("pushing", i))
        tr = c.heal["roll"]
        sync = ds_sync.HealRoll(a, i, tr, ev["present"][i], ev["push"][i], c.heal_info["open_end_in_ee_m"], d, opened)
        sync.first = ev["staged"][i] if c.hold else None
        how = a.run(tr, tol=0.001, marks={tr.marks["approach"]: clear}, contact=contact, sync=sync, contact_from="near",
                    origin=c.p_pre, side=side)
        a.syncs = (*a.syncs, (i, sync))[-20:]
        if sync.log:
            a.log(f"push {i + 1}: nib and cap at most {1000 * max(r[2] for r in sync.log):.2f} mm / "
                  f"{np.degrees(max(r[3] for r in sync.log)):.2f} deg off their planned line")
    else:
        lift = c.heal["lift"]
        a.run(lift, tol=0.0008, marks={lift.marks["approach"]: clear})
        ev["at_pre"][i].set()
        q.put(("state", dict(heal_at_pre=True), i))
        a.wait(ev["present"][i], "Franka's pen")
        q.put(("ready", i))
        a.wait(ev["push"][i], "the go for the push", 600.0)
        q.put(("pushing", i))
        how = a.run(c.heal["push"], tol=0.001, contact=contact, origin=c.p_pre, side=side)
    if how == "contact":
        done = float((a.kin.fk(a.q)[:3, 3] - c.p_pre) @ d)
        if done < float(a.f["push_min_m"]):
            raise RuntimeError(f"push {i + 1}: blocked after {done * 1000:.0f} mm - the cap is probably not going "
                               "onto the nib. Nothing released")
    if how == "side":
        at = f"HEAL pushed {side.side * 1000:.1f} mm sideways after {side.at * 1000:.0f} mm"
        if side.at < side.done_m:
            raise RuntimeError(f"push {i + 1}: {at} - pen and cap rub or are not in line. Stopped before Franka's reflex. "
                               "Nothing released")
        a.log(f"push {i + 1}: {at}: ended there, counted as on. LOOK at this cap, it may sit a little less deep")
    a.grip.open()
    q.put(("state", dict(capped=True), i))
    ev["released"][i].set()


EVENTS = ("clear", "present", "push", "released", "staged", "at_pre", "dropped")


def execute(cfg, first, n, next_plan, heal_limit, on_state, log, ask=None, early_look=None,
            last_check=None, again=None, make=None, watcher=False, resume=None, stand=False, place=None):
    """stand (--look): next_plan(i) is called only when both arms have finished assembly i-1 and stand still with empty hands,
    instead of during its push. place(i) -> bool: asked before that (None: not); False stops the run.
    watcher: pause while something that is not an arm is in the work area (watch.py); resume() -> bool: asked
    before the arms go on after a pause (None: they go on by themselves). Runs both arms for up to n assemblies. first: Cycle 0. next_plan(i): the Cycle for assembly i, or the paths home
    (dict) when there is none; called while assembly i-1 is being pushed. ask(i): before the push of i (--pause).
    early_look(i): called when HEAL has its cap out of the tray. last_check: vision_io.LastCheck, asked over and over until
    both arms are about to touch their part; again: (calib, va_cfg, speed, transit heights) for the new paths. Returns (seconds, assemblies done). Raises when an arm stopped."""
    ctx = mp.get_context("spawn")
    stop, q = ctx.Event(), ctx.Queue()
    ev = {k: [ctx.Event() for _ in range(n)] for k in EVENTS}
    ev["go"], ev["heal_home"] = ctx.Event(), ctx.Event()
    board = ctx.Array("d", ds_sync.Board.size())
    ds_sync.Board(board)
    ev["replans"] = ctx.Array("i", 2 * n)
    for w in ("franka", "heal"):
        ev["closed_" + w] = [ctx.Event() for _ in range(n)]
    fix = {w: ctx.Queue() if last_check is not None else None for w in ("franka", "heal")}
    if ask is None:
        for e in ev["push"]:
            e.set()
    plans = {w: ctx.Queue() for w in ("franka", "heal")}
    eye, ready = None, not watcher
    if watcher:
        from . import watch as wa
        ev["watch"] = wa.Hold(ctx, wa.params(cfg)["stale_s"])
        ev["watch"].ask = resume is not None
        eye = ctx.Process(target=wa.child, args=(cfg, ev["watch"], stop, q), name="watch", daemon=True)
    procs = {w: ctx.Process(target=_child, args=(w, cfg, plans[w], ev, stop, heal_limit, q, fix[w], again, board, make),
                            name=w) for w in plans}

    def give(i, c):
        for w in plans:
            plans[w].put(("home", None, c[w]) if isinstance(c, dict) else ("cycle", i, c))

    turn = threading.Lock()                                    # the early look ends before the next plan is made

    def look(i):
        with turn:
            early_look(i)

    def parts_watch(i, c):
        """Checks the two parts of assembly i until the arms are about to touch them."""
        last_check.start(c)
        failed = 0
        while failed < 3:
            with turn:
                todo = [w for w in fix if not ev["closed_" + w][i].is_set()]
                if stop.is_set() or not todo:
                    break
                try:
                    for w, cands in last_check.look(todo).items():
                        fix[w].put((i, cands))
                except NoPart:
                    raise
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    q.put(("log", f"[camera] check before the grasp failed ({e})"))
        for s in last_check.summary():
            q.put(("log", f"[camera] assembly {i + 1}: {s}"))

    placed = [threading.Event() for _ in range(n + 1)]

    def next_one(i):
        try:
            if stand:
                while not (ev["dropped"][i - 1].wait(0.05) and ev["released"][i - 1].is_set()):
                    if stop.is_set():
                        return
                time.sleep(0.3)                                # the last of the movement
                if place is not None:
                    q.put(("place?", i))
                    while not placed[i].wait(0.05):
                        if stop.is_set():
                            return
            with turn:
                pass
            try:
                c = next_plan(i)
            except BaseException:                              # finish the running assembly first: no half pressed cap
                while not (stop.is_set() or ev["dropped"][i - 1].wait(0.1)):
                    pass
                raise
            give(i, c)
            if last_check is not None and isinstance(c, Cycle):
                parts_watch(i, c)
        except BaseException as e:  # noqa: BLE001
            stop.set()
            q.put(("error", f"planning assembly {i + 1}: {e}"))

    def watch_first():
        try:
            parts_watch(0, first)
        except BaseException as e:  # noqa: BLE001
            stop.set()
            q.put(("error", f"assembly 1: {e}"))
    old = signal.signal(signal.SIGINT, lambda *_: stop.set())
    errors, up, t0, last, done = [], set(), None, 0.0, 0
    try:
        give(0, first)
        if eye is not None:                                    # before the arms: it has to see the empty scene
            eye.start()
        for p in procs.values():
            p.start()
        if last_check is not None:
            threading.Thread(target=watch_first, daemon=True).start()
        while any(p.is_alive() for p in procs.values()) or not q.empty():
            try:
                m = q.get(timeout=0.1)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in procs.values()):
                    stop.set()
                if eye is not None and eye.exitcode is not None and not stop.is_set():
                    errors.append("the watcher ended unexpectedly")
                    stop.set()
                continue
            if m[0] == "log":
                log("   " + m[1])
            elif m[0] in ("up", "watching"):
                if m[0] == "up":
                    up.add(m[1])
                else:
                    ready = True
                if len(up) == 2 and ready and t0 is None:
                    t0 = time.monotonic()
                    ev["go"].set()
            elif m[0] == "place?":
                if place(m[1]):
                    placed[m[1]].set()
                else:
                    stop.set()
            elif m[0] == "clear?":
                if resume():
                    ev["watch"].yes.set()
                else:
                    stop.set()
            elif m[0] == "watch_error":
                errors.append(m[1])
                stop.set()
            elif m[0] == "state":
                on_state(m[2], m[1])
            elif m[0] == "replanned":
                last_check.used(*m[1:])
            elif m[0] == "ready" and ask is not None:
                if ask(m[1]):
                    ev["push"][m[1]].set()
                else:
                    stop.set()
            elif m[0] == "clear" and early_look is not None and m[1] + 1 < n:
                threading.Thread(target=look, args=(m[1],), daemon=True).start()
            elif m[0] == "pushing":
                threading.Thread(target=next_one, args=(m[1] + 1,), daemon=True).start()
            elif m[0] == "cycle":
                on_state(m[1], None)
                done += 1
                t = time.monotonic() - t0
                log(f"######## assembly {m[1] + 1}/{n} dropped at {t:.1f} s (cycle {t - last:.1f} s)")
                last = t
            elif m[0] in ("error", "stopped"):
                errors.append(m[1])
    finally:
        stop.set()
        for p in procs.values():
            p.join(timeout=6.0)
        for x in (*plans.values(), *fix.values()):              # an arm that ended early leaves unread plans: do not wait
            if x is not None:
                x.cancel_join_thread()
        if eye is not None and eye.pid:
            eye.join(timeout=3.0)
            if eye.is_alive():
                eye.terminate()
        signal.signal(signal.SIGINT, old)
    if errors or any(p.exitcode != 0 for p in procs.values()):
        raise RuntimeError("; ".join(errors) or "an arm's process ended unexpectedly")
    return time.monotonic() - t0, done
