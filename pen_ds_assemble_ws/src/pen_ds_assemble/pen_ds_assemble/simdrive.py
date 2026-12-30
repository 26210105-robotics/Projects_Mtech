"""Simulated arms for the fast cycle: the real code of fast.py and ds_sync.py, with joints instead of a robot. No ROS.

The joints answer as the planner was tuned for: HEAL follows a velocity command 70 ms later, Franka 20 ms later through the
10 % command filter, and both stick below 1.5 mrad/s. Virtual clock: both arms run in threads that wait for each other, so
a run is as fast as the computer allows."""
from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from . import ds_sync, fast
from .common import franka_description
from .trajectory import Kin

HEAL_URDF = "~/Debojit_WS/addverb_ws/src/cobot_ros2/addverb_cobot_description/urdf/heal.urdf"


def heal_urdf(text):
    """heal.urdf with joint 4 turning the way the running robot's does. The robot publishes heal.urdf.xacro (joint 4 axis
    0 1 0, checked 2026-12-28 against a recorded pose of the arm); the older heal.urdf next to it says 0 -1 0."""
    root = ET.fromstring(text)
    ax = root.find("joint[@name='joint4']/axis")
    if [float(v) for v in ax.get("xyz").split()] not in ([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]):
        raise RuntimeError("heal.urdf: joint 4 is not the one this was written for")
    ax.set("xyz", "0 1 0")
    return ET.tostring(root, encoding="unicode")


def urdfs():
    f = os.path.join(franka_description(), "robots", "fr3", "fr3.urdf.xacro")
    r = subprocess.run(["xacro", f, "hand:=true"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"xacro {f}: {r.stderr.strip()}")
    return dict(heal=heal_urdf(open(os.path.expanduser(HEAL_URDF)).read()), franka=r.stdout)


def kins(cfg, urdf=None):
    from kdl_parser_py.urdf import treeFromUrdfModel
    from urdf_parser_py.urdf import URDF
    out = {}
    for w, u in (urdf or urdfs()).items():
        m, c = URDF.from_xml_string(u), cfg[w]
        jl = {j.name: j.limit for j in m.joints}
        _, tree = treeFromUrdfModel(m)
        out[w] = Kin(tree.getChain(c["base_link"], c["ee_link"] if w == "heal" else c["tcp_link"]),
                     [[jl[k].lower, jl[k].upper] for k in c["joint_names"]])
    return out


class Clock:
    """Virtual time for a fixed set of threads: it moves on when all of them wait."""

    def __init__(self, names):
        self.t, self.cv, self.wake = 0.0, threading.Condition(), {n: None for n in names}

    def until(self, me, t):
        with self.cv:
            self.wake[me] = t
            self._go()
            while self.t < t - 1e-9:
                self.cv.wait()
            self.wake[me] = None

    def leave(self, me):
        with self.cv:
            self.wake.pop(me, None)
            self._go()

    def _go(self):
        if self.wake and all(v is not None for v in self.wake.values()):
            self.t = max(self.t, min(self.wake.values()))
            self.cv.notify_all()


class Grip:
    def __init__(self, a, close_s, open_s):
        self.a, self.close_s, self.open_s, self.n = a, close_s, open_s, 0

    def _do(self, s, what):
        self.a.spin_until(self.a.now() + s)
        self.a.events.append((self.a.now(), what, self.a.cycle))

    def open(self):
        self._do(self.open_s, "open")

    def close(self):
        self._do(self.close_s, "close")

    grasp = close


class SimDrive(fast.Drive):
    """Drive without ROS. sim: dict(q0, clock or None = real time, grip_s=(close, open), faults=[f(arm, t, cmd) -> cmd],
    stale=f(t) -> bool: no joint states now)."""

    def __init__(self, which, cfg, stop, heal_limit, log, sim=None):
        sim = sim or {}
        self.which, self.cfg, self.c, self.f = which, cfg, cfg[which], cfg["fast"]
        self.stop, self.log, self.sim = stop, log, sim
        self.kin = kins(cfg, {which: (sim.get("urdf") or urdfs())[which]})[which]
        _, _, self.hard = fast.limits(cfg, which, 1.0, heal_limit)
        self.acc = float(self.f[which]["joint_acc"])
        self.true = np.array(sim["q0"][which] if "q0" in sim else self.c["home_joints"], float)
        n = len(self.true)
        self.q, self.idle, self.events, self.rows = self.true.copy(), True, [], []
        self.clock, self.t = sim.get("clock"), None
        self.buf, self.filt = [np.zeros(n)] * (7 if which == "heal" else 2), np.zeros(n)
        self.cmd, self.faults, self.stale = np.zeros(n), sim.get("faults") or [], sim.get("stale") or (lambda w, t: False)
        self.t = self.t0 = self.now()
        self.q_t = self.t
        self.grip = Grip(self, *sim.get("grip_s", dict(franka=(1.34, 1.40), heal=(2.2, 2.2)))[which])
        self.limit = 0.5 if which == "heal" else 2.0
        sim.get("arms", {})[which] = self

    def now(self):
        return self.clock.t if self.clock else time.monotonic()

    def send(self, qd):
        qd = np.asarray(qd, float)
        if self.which == "heal" and np.abs(qd).max() > self.limit:
            raise RuntimeError("HEAL's controller would reject this command")
        self.cmd = qd.copy()

    def _tick(self):
        """10 ms of the joints."""
        self.t += 0.01
        u = np.zeros_like(self.cmd) if self.idle else self.cmd
        for f in self.faults:
            u = f(self, self.t - self.t0, u)
        self.buf = self.buf[1:] + [u]
        self.filt = self.buf[0] if self.which == "heal" else 0.1 * self.buf[0] + 0.9 * self.filt
        self.true = self.true + 0.01 * np.where(np.abs(self.filt) < 0.0015, 0.0, self.filt)
        if not self.stale(self.which, self.t - self.t0):
            self.q, self.q_t = self.true.copy(), self.t
        self.rows.append((self.t - self.t0, self.cycle, *self.true))

    def spin(self):
        self.spin_until(self.now() + 0.01)

    def spin_until(self, t):
        while True:
            t1 = min(t, self.t + 0.01)
            if self.clock:
                self.clock.until(self.which, t1)
            else:
                time.sleep(max(t1 - time.monotonic(), 0.0))
            while self.t + 0.01 <= self.now() + 1e-9:
                self._tick()
            self.share()
            if t <= self.now() + 1e-9:
                return

    def close(self):
        if self.clock:
            self.clock.leave(self.which)


def make_real_time(which, cfg, stop, heal_limit, log):
    """For fast.execute(make=...): simulated arms in the real processes, in real time."""
    return SimDrive(which, cfg, stop, heal_limit, log)


class _Q(queue.Queue):
    def __init__(self, on):
        super().__init__()
        self.on = on

    def put(self, m, *a, **k):
        super().put(m)
        self.on(m)


def simulate(pl, first, n, next_plan, heal_limit, **sim):
    """fast.execute() with simulated arms on a virtual clock; planning takes no time. Returns dict(errors, arms, log, t)."""
    from multiprocessing import Array
    cfg = pl.cfg
    clock = sim["clock"] = Clock(["franka", "heal"])
    arms = sim["arms"] = {}
    stop = threading.Event()
    ev = {k: [threading.Event() for _ in range(n)] for k in fast.EVENTS}
    ev.update(go=threading.Event(), heal_home=threading.Event(), replans=Array("i", 2 * n))
    if sim.get("watch") is not None:                            # object with held(t) -> bool: pause
        ev["watch"] = sim["watch"]
    for w in arms.keys() | {"franka", "heal"}:
        ev["closed_" + w] = [threading.Event() for _ in range(n)]
    for e in ev["push"]:
        e.set()
    ev["go"].set()
    board = Array("d", ds_sync.Board.size())
    ds_sync.Board(board)
    plans = {w: queue.Queue() for w in ("franka", "heal")}
    msgs, errors, times = [], [], {}

    def give(i, c):
        for w in plans:
            plans[w].put(("home", None, c[w]) if isinstance(c, dict) else ("cycle", i, c))

    def on(m):
        msgs.append((clock.t, m))
        if sim.get("stand") and m[0] == "cycle":                # --look: planned with both arms standing
            give(m[1] + 1, next_plan(m[1] + 1) if m[1] + 1 < n else next_plan(n))
        if m[0] == "pushing" and sim.get("stand"):
            times.setdefault("pushing", {})[m[1]] = clock.t
        elif m[0] == "pushing":
            times.setdefault("pushing", {})[m[1]] = clock.t
            give(m[1] + 1, next_plan(m[1] + 1) if m[1] + 1 < n else next_plan(n))
        elif m[0] == "cycle":
            times.setdefault("dropped", {})[m[1]] = clock.t
        elif m[0] in ("error", "stopped"):
            errors.append(m[1])
    q = _Q(on)
    give(0, first)
    urdf = sim["urdf"] = sim.get("urdf") or urdfs()
    again = (pl.calib, pl.va, pl.speed, dict(pl.z), pl.guard)

    def make(which, cfg, stop, heal_limit, log):
        return SimDrive(which, cfg, stop, heal_limit, log, sim)

    def run(w):
        try:
            fast.work(w, cfg, plans[w], ev, stop, heal_limit, q, None, again, board, make)
        finally:
            clock.leave(w)
    th = [threading.Thread(target=run, args=(w,), daemon=True) for w in plans]
    for t in th:
        t.start()
    for t in th:
        t.join(600)
        if t.is_alive():
            raise RuntimeError("the simulation hangs")
    return dict(errors=errors, arms=arms, t=clock.t, times=times, log=[m[1] for _, m in msgs if m[0] == "log"], msgs=msgs)
