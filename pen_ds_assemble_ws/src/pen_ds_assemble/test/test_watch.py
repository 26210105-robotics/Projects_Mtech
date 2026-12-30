"""Pause for something new in the work area: the whole cycle with simulated arms, and the detector with made-up pictures."""
import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("PyKDL")
from pen_ds_assemble import fast, simdrive, watch  # noqa: E402
from pen_ds_assemble.common import Calibration, load_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    URDF = simdrive.urdfs()
except (OSError, RuntimeError):
    pytest.skip("robot descriptions not on this computer", allow_module_level=True)
MODELS = os.path.join(HERE, "..", "..", "..", "curobo_server", "robots")


def transit(cfg, w):
    a = cfg[w].get("attachment") or {}
    z = float(a.get("transit_tip_z_world_m") or cfg[w].get("transit_tip_z_world_m"))
    return z + float(a["touch_tcp_above_surface_m"] if w == "franka" else cfg[w]["tcp_offset_m"])


@pytest.fixture(scope="module")
def plan1(tmp_path_factory):
    from pen_ds_assemble.vision_io import pick_convenient
    cfg = load_config()
    cfg["vision"]["data_dir"] = str(tmp_path_factory.mktemp("d"))
    k = simdrive.kins(cfg, URDF)
    pl = fast.Planner(cfg, Calibration(cfg), {}, k["franka"], k["heal"], 1.0, 0.5)
    res = json.load(open(os.path.join(HERE, "layout.json")))
    _, cyc, home = pl.choose_and_plan(res, 1, pick_convenient, pl.home["franka"], pl.home["heal"], transit(cfg, "franka"),
                                      transit(cfg, "heal"))
    return pl, cyc, home


class Pauses:
    """held(t) in given spans of the run."""

    def __init__(self, *spans):
        self.spans = spans

    def held(self, now):
        return any(a <= now < b for a, b in self.spans)


def go(plan1, w=None):
    pl, cyc, home = plan1
    return simdrive.simulate(pl, cyc[0], 1, lambda i: home, 0.5, urdf=URDF, watch=w)


def path(r, w):
    return np.array(r["arms"][w].rows)


def off_path(a, c, home):
    """Largest distance (rad) of the joints of a run from the planned ways of its arm."""
    from scipy.spatial import cKDTree
    B = np.vstack([t.q for t in [*c.values(), home]])
    B = np.vstack([B[:-1] + u * (B[1:] - B[:-1]) for u in (0, .25, .5, .75)])
    return cKDTree(B).query(a[:, 2:])[0].max()


def test_watching_without_a_pause_changes_nothing(plan1):
    a, b = go(plan1), go(plan1, Pauses())
    assert a["errors"] == b["errors"] == [] and abs(a["t"] - b["t"]) < 0.05
    for w in ("franka", "heal"):
        n = min(len(path(a, w)), len(path(b, w)))
        assert np.abs(path(b, w)[:n, 2:] - path(a, w)[:n, 2:]).max() < 0.02           # one 10 ms step


@pytest.mark.parametrize("at", [0.0, 1.5, 3.0, 6.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0])
def test_a_pause_at_any_time(plan1, at):
    """Both arms stop within a second, stand still, and finish on the same way."""
    b, usual = go(plan1, Pauses((at, at + 8.0))), go(plan1)
    c, home = plan1[1][0], plan1[2]
    assert b["errors"] == [], b["errors"]
    assert b["times"]["dropped"] and any(w == "open" and c >= 0 for _, w, c in b["arms"]["heal"].events)
    for w in ("franka", "heal"):
        X = path(b, w)
        still = X[(X[:, 0] > at + 1.2) & (X[:, 0] < at + 7.9)]
        assert np.abs(still[:, 2:] - still[0, 2:]).max() < 6e-3, w
        ways = (c.franka if w == "franka" else c.heal), home[w]
        assert off_path(X, *ways) < off_path(path(usual, w), *ways) + 2e-3, w


def test_many_and_long_pauses(plan1):
    r = go(plan1, Pauses(*[(t, t + 1.0) for t in range(1, 60, 3)], (62, 262)))
    assert r["errors"] == [] and r["times"]["dropped"]


# ---------------------------------------------------------------------------- the detector
def room(cfg, q, hand=None, seed=0):
    """Depth picture (m) of a table at z 0.30, both arms, and a ball (x, y, z, r). Rays against spheres. Half resolution x 2."""
    rng, H, W = np.random.default_rng(seed), 360, 640
    K = np.array([[646.9, 0, 643.5], [0, 645.7, 374.9], [0, 0, 1.0]])
    T = np.array(json.load(open(os.path.join(HERE, "layout.json")))["T_world_cam"])
    cal = Calibration(cfg)
    S, M = (np.vstack([watch.Shape(MODELS, "franka", cal.franka_base_in_world(), a, b).spheres(q["franka"]),
                       watch.Shape(MODELS, "heal", np.eye(4), a).spheres(q["heal"])]) for a, b in ((0.0, 0.0), (0.08, 0.04)))
    v, u = np.mgrid[0:H, 0:W] * 2
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ T[:3, :3].T
    d = (0.30 - T[2, 3]) / r[..., 2]
    for x, y, z, rad in np.vstack([S[:, :4], [hand]] if hand is not None else [S[:, :4]]):
        c = T[:3, 3] - [x, y, z]
        A, B, C = (r * r).sum(-1), (r @ c), c @ c - rad * rad
        D = B * B - A * C
        t = np.where(D > 0, (-B - np.sqrt(np.maximum(D, 0))) / A, 9.0)
        d = np.where((t > 0.1) & (t < d), t, d)
    d = d + rng.normal(0, 0.012, d.shape)
    return np.kron(d, np.ones((2, 2))).astype(np.float32), K, T, M


def finder(cfg):
    q = {w: cfg[w]["home_joints"] for w in ("franka", "heal")}
    d, K, T, _ = room(cfg, q)
    f = watch.Finder(watch.params(dict(watch=dict(models=MODELS))), K, T)
    f.start([d] * 3)
    return f


def test_moving_arms_are_not_an_obstacle_but_a_hand_is(plan1):
    pl = plan1[0]
    r, f = go(plan1), finder(pl.cfg)
    X = {w: path(r, w) for w in ("franka", "heal")}
    n = min(map(len, X.values()))
    wrong, missed, tried = [], [], 0
    for k in range(0, n, 100):
        q = {w: X[w][k, 2:] for w in X}
        d, _, _, S = room(pl.cfg, q, seed=k)
        found, _ = f.look(d, S)
        if found:
            wrong.append((k, found))
        hand = np.array([-0.55, 0.62, 0.48, 0.05])                       # a fist over the table, away from the arms
        if np.min(np.linalg.norm(S[:, :2] - hand[:2], axis=1) - S[:, 3]) > 0.14:
            tried += 1
            found, _ = f.look(room(pl.cfg, q, hand, seed=k + 1)[0], S)
            if not found or np.linalg.norm(np.array(found["xyz"])[:2] - hand[:2]) > 0.08:
                missed.append((k, found))
    assert not wrong and tried > 5 and not missed, (wrong, missed, tried)


def test_pause_after_two_pictures_and_go_on_after_a_clear_time():
    d = watch.Decide(watch.params({}))
    small, big = dict(area=200), dict(area=5000)
    assert d(small, 0.0) is None and d(None, 0.2) is None and d(small, 0.4) is None and d(small, 0.6) == "pause"
    assert d(None, 1.0) is None and d(small, 2.0) is None and d(None, 4.9) is None and d(None, 5.1) == "go"
    assert watch.Decide(watch.params({}))(big, 0.0) == "pause"


def test_a_silent_watcher_is_a_pause():
    import multiprocessing as mp
    h = watch.Hold(mp.get_context("spawn"), 1.0)
    h.beat.value = 10.0
    assert not h.held(10.5) and h.held(11.5)
    h.ev.set()
    assert h.held(10.0)


def test_something_near_the_pen_is_seen(plan1):
    """Franka at the hand-over with its pen: a fist in front of the nib and beside it, 10 cm from the pen."""
    pl, cyc, _ = plan1
    q = dict(franka=cyc[0].franka["meet"].q[-1], heal=pl.home["heal"])
    f = finder(pl.cfg)
    nib = np.array([-0.4074 + 0.127, 0.348, 0.47])
    for off in ([0.10, 0, 0], [0.0, -0.10, 0], [0.0, 0.10, 0]):
        hand = np.r_[nib + off, 0.04]
        d, _, _, S = room(pl.cfg, q, hand)
        found, _ = f.look(d, S)
        assert found and np.linalg.norm(np.array(found["xyz"])[:2] - hand[:2]) < 0.08, (off, found)
