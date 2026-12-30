"""DS coupling: the whole cycle with simulated arms, and what happens when something goes wrong (no ROS graph, no robot)."""
import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("PyKDL")
from pen_ds_assemble import ds_sync, fast, simdrive  # noqa: E402
from pen_ds_assemble.common import Calibration, load_config  # noqa: E402

if not os.path.exists(os.path.expanduser(simdrive.HEAL_URDF)):
    pytest.skip("robot descriptions not on this computer", allow_module_level=True)
D = np.array([-1.0, 0.0, 0.0])
URDF = simdrive.urdfs()


def planned(tmp, n=1, **f):
    from pen_ds_assemble.pick_assemble import Runner
    from pen_ds_assemble.vision_io import PenDetector, pick_convenient
    cfg = load_config()
    cfg["fast"].update(f)
    cfg["vision"]["data_dir"] = str(tmp)
    k = simdrive.kins(cfg, URDF)
    pl = fast.Planner(cfg, Calibration(cfg), PenDetector(cfg).va_cfg, k["franka"], k["heal"], 1.0, 0.5)
    z = {w: Runner.transit_z(NS(cfg=cfg), w) for w in k}
    res = json.load(open(os.path.join(os.path.dirname(__file__), "layout.json")))
    _, cyc, home = pl.choose_and_plan(res, n, pick_convenient, pl.home["franka"], pl.home["heal"], z["franka"], z["heal"])
    return pl, cyc, home


def go(tmp, n=1, f=None, **sim):
    pl, cyc, home = planned(tmp, n, **(f or {}))
    r = simdrive.simulate(pl, cyc[0], n, lambda i: cyc[i] if i < n else home, 0.5, urdf=URDF, **sim)
    r["cyc"], r["pl"] = cyc, pl
    return r


def released(r):
    return any(w == "open" and c >= 0 for _, w, c in r["arms"]["heal"].events)


def travel(a, c):
    return float((a.kin.fk(a.true)[:3, 3] - c.p_pre) @ D)


def test_lead_rate_never_speeds_up_and_never_slows_the_slower_arm():
    assert ds_sync.lead_rate(-3.0) == 1.0 and ds_sync.lead_rate(0.0) == 1.0
    r = [ds_sync.lead_rate(x) for x in np.linspace(0, 5, 50)]
    assert max(r) <= 1.0 and min(r) >= 0.0 and np.all(np.diff(r) < 0)


def test_gate():
    p = ds_sync.DEFAULTS
    assert ds_sync.alignment_gate(0.0003, 0.002, p) > 0.99
    assert ds_sync.alignment_gate(0.003, 0.0, p) < 0.01 and ds_sync.alignment_gate(0.0, np.radians(2), p) < 0.01


def test_cycle_order_speed_and_push(tmp_path):
    r = go(tmp_path, 2)
    assert r["errors"] == [] and len(r["times"]["dropped"]) == 2
    for w, vmax in (("heal", 0.475), ("franka", 1.2 * 1.3)):
        q = np.array(r["arms"][w].rows)[:, 2:]
        assert np.abs(np.diff(q, axis=0)).max() / 0.01 <= vmax + 1e-6
    a = r["arms"]["heal"]
    X = np.array(a.rows)
    X = X[X[:, 1] == 0]
    x = np.array([(a.kin.fk(q)[:3, 3] - r["cyc"][0].p_pre) for q in X[:, 2:]])
    on_line = np.linalg.norm(x[:, 1:], axis=1) < 0.004
    before = X[:, 0] + a.t0 < r["times"]["pushing"][0]
    assert (x @ D)[before & on_line].max() < 0.0165                       # not past the free part before the gate opened
    rec = open(os.path.join(tmp_path, "pushes", "pushes.csv")).read().splitlines()
    assert len(rec) == 3 and rec[1].split(",")[5] == ""                   # free push: no resistance


def test_ds_is_not_slower_than_events(tmp_path):
    t = {m: go(tmp_path, 3, dict(sync=m))["times"]["dropped"][2] for m in ("ds", "events")}
    assert t["ds"] < t["events"]


def test_late_franka_makes_heal_wait_not_fail(tmp_path):
    r = go(tmp_path, 1, grip_s=dict(franka=(6.0, 1.4), heal=(2.2, 2.2)))
    assert r["errors"] == [] and released(r)


def test_late_heal_keeps_franka_behind_the_tray_line(tmp_path):
    r = go(tmp_path, 1, grip_s=dict(franka=(1.3, 1.4), heal=(7.0, 2.2)))
    assert r["errors"] == []
    f, c = r["arms"]["franka"], r["cyc"][0]
    clear = next(t for t, m in r["msgs"] if m[0] == "clear")
    tr = c.franka["meet"]
    stage = f.kin.fk(tr.at(tr.marks["stage"])[0])[:3, 3]
    end = f.kin.fk(tr.q[-1])[:3, 3]
    ax = (end - stage) / np.linalg.norm(end - stage)
    rows = np.array([q for q in f.rows if q[0] + f.t0 < clear])
    assert max((f.kin.fk(q)[:3, 3] - stage) @ ax for q in rows[-300:, 2:]) < 0.004


def past_gate(r_arms, c):
    h = r_arms["heal"]
    return h.tk is not None and "roll" in c.heal and h.tk.tr is c.heal["roll"] and h.tk.s > c.heal["roll"].marks["near"] + 0.3


class Faulty:
    """A fault that starts once HEAL is past the gate."""

    def __init__(self, tmp, kind, mm=0.0, **f):
        self.pl, self.cyc, self.home = planned(tmp, 1, **f)
        self.kind, self.mm, self.left = kind, mm, mm / 1000
        self.sim = dict(urdf=URDF, faults=[self.fault], stale=self.stale)
        self.c = self.cyc[0]

    def on(self):
        a = self.sim_arms()
        return len(a) == 2 and past_gate(a, self.c)

    def sim_arms(self):
        return self.arms if hasattr(self, "arms") else {}

    def fault(self, a, t, u):
        self.arms = a.sim["arms"]
        if self.kind == "shove" and a.which == "franka" and self.left > 0 and self.on():
            self.left -= 0.0002
            R = self.pl.calib.T_franka_world[:3, :3]
            J = a.kin.jac(a.true)
            a.true = a.true + J.T @ np.linalg.solve(J @ J.T, np.r_[R @ [0, 0.0002, 0], 0, 0, 0])
        if self.kind == "wall" and a.which == "heal" and self.on() and travel(a, self.c) >= self.mm / 1000:
            return np.zeros_like(u)
        if self.kind == "stuck" and a.which == "heal" and a.tk is not None and a.tk.tr is self.c.heal["roll"] and a.tk.s > 0.8:
            return np.zeros_like(u)
        return u

    def stale(self, w, t):
        return self.kind == "lost" and w == "franka" and self.on()

    def run(self):
        return simdrive.simulate(self.pl, self.c, 1, lambda i: self.home, 0.5, **self.sim)


def test_heal_follows_a_small_shove_of_franka(tmp_path):
    r = Faulty(tmp_path, "shove", 1.5, side_stop_m=0).run()                # the coupling alone, without the sideways check
    assert r["errors"] == [] and released(r)
    lat = np.array([x[2] for x in r["arms"]["heal"].syncs[0][1].log])
    assert 0.0013 < lat.max() < 0.0018 and lat[-300:].max() < 0.0002       # the shove is seen, then followed


@pytest.mark.parametrize("kind,mm,why", [("shove", 6.0, "not in line"), ("lost", 0, "news from Franka"),
                                         ("wall", 30.0, "blocked after"), ("stuck", 0, "behind its plan")])
def test_faults_stop_both_arms_and_release_nothing(tmp_path, kind, mm, why):
    r = Faulty(tmp_path, kind, mm, **(dict(side_stop_m=0) if kind == "shove" else {})).run()
    assert any(why in e for e in r["errors"]), r["errors"]
    assert not released(r) and "dropped" not in r["times"]
    for a in r["arms"].values():
        q = np.array(a.rows)[-10:, 2:]
        assert np.abs(np.diff(q, axis=0)).max() < 2e-4                    # standing still at the end


def test_contact_near_the_end_counts_as_seated_and_is_recorded(tmp_path):
    r = Faulty(tmp_path, "wall", 48.0).run()
    assert r["errors"] == [] and released(r)
    row = open(os.path.join(tmp_path, "pushes", "pushes.csv")).read().splitlines()[1].split(",")
    assert row[2] == "contact" and abs(float(row[5]) - 48.0) < 1.5


def test_sideways_push_stops_both_arms_before_the_cap_is_on(tmp_path):
    r = Faulty(tmp_path, "shove", 1.5).run()
    assert any("sideways" in e for e in r["errors"]), r["errors"]
    assert not released(r) and "dropped" not in r["times"]


def test_side_load():
    f = dict(side_stop_m=0.0007, side_late=[0.045, 0.0008], side_done_m=0.050, push_free_m=0.015)

    def push(side_at, offset=0.0):
        s = fast.SideLoad(f, np.zeros(3), D)
        for x in np.arange(0.014, 0.0542, 0.0001):
            how = s([-x, offset + side_at(x), 0.0])
            if how:
                return how, s.at
        return None, s.at
    assert push(lambda x: 0.0006)[0] is None and push(lambda x: 0.0, 0.0015)[0] is None
    assert push(lambda x: 0.0009 * (x > 0.035)) == ("blocked", pytest.approx(0.0351, abs=2e-4))
    assert push(lambda x: 0.00075 * (x > 0.047)) == ("seated", pytest.approx(0.0500, abs=3e-4))
    assert push(lambda x: 0.0009 * (x > 0.047))[0] == "blocked"
    assert fast.side_load(dict(f, side_stop_m=0), np.zeros(3), D) is None


def test_taking_turns_moves_one_arm_at_a_time(tmp_path):
    r = go(tmp_path, 2, dict(turns=True))
    assert r["errors"] == [] and len(r["times"]["dropped"]) == 2
    v = [np.abs(np.diff(np.array(r["arms"][w].rows)[:, 2:], axis=0)).max(1) / 0.01 for w in ("franka", "heal")]
    n = min(map(len, v))
    assert np.sum((v[0][:n] > 0.01) & (v[1][:n] > 0.01)) <= 25            # only the last ripple of one move (<= 0.25 s)
