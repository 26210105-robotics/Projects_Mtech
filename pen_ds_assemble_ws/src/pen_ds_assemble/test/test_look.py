"""'fast --look': both cameras before every pick (obstacles.Scene, cam2.py), planning with both arms standing, and the run."""
import json
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

pytest.importorskip("PyKDL")
import test_detour as td  # noqa: E402
import test_obstacles as to  # noqa: E402
import test_watch as tw  # noqa: E402
from pen_ds_assemble import cam2, detour, fast, obstacles, pick_assemble, simdrive, vision_io  # noqa: E402
from pen_ds_assemble.vision_io import pick_convenient  # noqa: E402

HOME, K, T1 = to.HOME, to.K, to.T
T2 = to.CAL.franka_base_in_world() @ vision_io.T_from_pos_quat(
    to.CFG["camera2"]["T_franka_cam"]["position"], np.roll(to.CFG["camera2"]["T_franka_cam"]["quaternion_wxyz"], -1))
P = dict(obstacles.params(to.CFG), ignore=[])
BOX = (-.69, -.57, .50, .60, .53)


def view(which, boxes=(), q=HOME, seed=0, hide=None):
    """View of a camera of the made-up table. hide: what is behind this box (u0, u1, v0, v1) gives no depth."""
    T, was = (T1, T2)[which], to.T
    to.T = T
    try:
        d, _ = to.picture(boxes, q, seed)
    finally:
        to.T = was
    if hide:
        d[hide[2]:hide[3], hide[0]:hide[1]] = 0
    m = float(P["arm_margin_m"] if which == 0 else P["arm_margin2_m"])
    S = np.vstack([to.watch.Shape(to.MODELS, "franka", to.CAL.franka_base_in_world(), m).spheres(q["franka"]),
                   to.watch.Shape(to.MODELS, "heal", np.eye(4), m).spheres(q["heal"])])
    return obstacles.View(P, d, K, T, S)


def encloses(b, box, much=0.06):
    lo, hi, top = to.corners(b)
    x0, x1, y0, y1, z = box
    assert lo[0] <= x0 + .006 and lo[1] <= y0 + .006 and hi[0] >= x1 - .006 and hi[1] >= y1 - .006 and top >= z
    assert lo[0] > x0 - much and lo[1] > y0 - much and hi[0] < x1 + much and hi[1] < y1 + much and top < z + .04


def test_nothing_there_is_nothing_for_both():
    rng = np.random.default_rng(2)
    for i in range(6):
        q = {w: np.asarray(HOME[w]) + rng.uniform(-0.4, 0.4, len(HOME[w])) * (i > 0) for w in HOME}
        assert obstacles.Scene(P).look(view(0, q=q, seed=i), view(1, q=q, seed=i + 9))[0] == []


def test_seen_remembered_and_forgotten():
    s, blind = obstacles.Scene(P), (0, 1280, 0, 720)
    assert s.look(view(0), view(1))[0] == []
    seen = s.look(view(0, [BOX]), view(1, [BOX]))[0]
    assert len(seen) == 1
    encloses(seen[0], BOX)
    for i in range(3):                                                    # hidden from both: it is still there
        kept = s.look(view(0, [BOX], hide=blind, seed=i), view(1, [BOX], hide=blind, seed=i))[0]
        assert len(kept) == 1
        encloses(kept[0], BOX)
    assert s.look(view(0), view(1, hide=blind))[0] == []                  # cam1 looks through its place


def test_what_an_arm_hides_from_above_is_seen_from_the_side():
    u = K @ (np.linalg.inv(T1) @ [-.63, .55, .5, 1])[:3]
    u = (u[:2] / u[2]).astype(int)
    hide = (u[0] - 130, u[0] + 130, 0, u[1] + 170)
    assert obstacles.Scene(P).look(view(0, [BOX], hide=hide))[0] == []
    seen = obstacles.Scene(P).look(view(0, [BOX], hide=hide), view(1, [BOX]))[0]
    assert len(seen) == 1 and np.hypot(*(np.array(seen[0]["xyz"][:2]) - [-.63, .55])) < .10


def test_a_ghost_of_cam2_is_not_believed():
    """cam2 sees a box where cam1 sees the bare table."""
    assert obstacles.Scene(P).look(view(0), view(1, [BOX]))[0] == []


def test_an_ignored_spot_is_left_out_and_the_rest_is_not():
    cup, p = (-.24, -.16, .63, .69, .50), dict(P, ignore=[dict(name="cup", x=[-.32, -.06], y=[.61, .90])])
    a, b = view(0, [BOX, cup]), view(1, [BOX, cup])
    seen = obstacles.Scene(p).look(a, b)[0]
    assert len(seen) == 1 and abs(seen[0]["xyz"][0] + .63) < .05
    assert len(obstacles.Scene(dict(P, ignore=[])).look(a, b)[0]) == 2


def test_same_or_changed():
    b = dict(size=[.14, .13, .27], xyz=[-.64, .58, .435], rpy_deg=[0, 0, 43])
    turned = dict(size=[.13, .14, .27], xyz=[-.63, .585, .435], rpy_deg=[0, 0, -47])         # the same box, named the other way
    away = dict(b, xyz=[-.57, .58, .435])
    assert obstacles.same([], []) and obstacles.same([b], [turned]) and obstacles.same([b, away], [away, b])
    assert not obstacles.same([b], [away]) and not obstacles.same([b], []) and not obstacles.same([b, b], [b, away])


def test_a_small_nudge_is_noticed_and_noise_is_not():
    p = dict(P, margin_m=0.010)
    round_pile = [(-.69, -.59, .53, .63, .56), (-.67, -.61, .515, .645, .50)]
    for box in ([BOX], round_pile):
        wrong = 0
        for i in range(8):
            s = obstacles.Scene(p)
            a = s.look(view(0, box, seed=2 * i))[0]
            m = obstacles.middles(s.things)
            b = s.look(view(0, box, seed=2 * i + 1))[0]
            wrong += not (obstacles.same(a, b) and obstacles.covered(a, s.things)) or obstacles.moved(m, obstacles.middles(s.things))
        assert wrong <= 1
        for dx, dy in [(k * a, k * b) for k in (.015, .02, .03) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]:
            s = obstacles.Scene(p)
            s.look(view(0, box))
            m = obstacles.middles(s.things)
            s.look(view(0, [(x0 + dx, x1 + dx, y0 + dy, y1 + dy, z) for x0, x1, y0, y1, z in box], seed=5))
            assert obstacles.moved(m, obstacles.middles(s.things)), (dx, dy)


def test_cam2_is_found_again():
    cfg, cal = to.CFG, to.CAL
    k, B, rng = simdrive.kins(cfg, tw.URDF), cal.franka_base_in_world(), np.random.default_rng(0)
    E = np.eye(4)
    E[:3, :3] = Rot.from_rotvec([0.02, -0.015, 0.02]).as_matrix()
    E[:3, 3] = [0.01, 0.0, -0.01]
    true, grabs = E @ T2, []
    for s in (0.0, 0.3):
        q = {w: np.asarray(HOME[w]) + s for w in HOME}
        arms = {w: cam2.arm_surface(cfg[w], k[w], tw.URDF[w], B if w == "franka" else np.eye(4), q[w], seed=7) for w in q}
        table = np.c_[rng.uniform([-1.2, 0], [0.2, 0.9], (20000, 2)), np.full(20000, .30)]
        N = np.tile([0, 0, 1.0], (20000, 1))
        parts = dict(arms, table=(table, N))
        X, M = np.vstack([v[0] for v in parts.values()]), np.vstack([v[1] for v in parts.values()])
        see = ((true[:3, 3] - X) * M).sum(1) > 0
        X, M = X[see] + rng.normal(0, .004, (see.sum(), 3)), M[see]
        grabs.append((cam2.Target(parts), ((X - true[:3, 3]) @ true[:3, :3], M @ true[:3, :3])))
    T = cam2.fit([g[1] for g in grabs], [g[0] for g in grabs], T2)
    assert cam2.apart(T2, true) > 0.015 and cam2.apart(T, true) < 0.003


def test_without_a_fit_there_is_no_cam2(tmp_path):
    with pytest.raises(RuntimeError, match="tune_cam2"):
        cam2.pose(dict(camera2=dict(pose_file=str(tmp_path / "none.json"))))


def test_an_idle_guard_changes_nothing_and_asks_nobody():
    cfg = td.scene_cfg()
    k, cal = simdrive.kins(cfg, td.URDF), to.CAL
    g = detour.Guard.make(cfg, td.URDF, cal.franka_base_in_world(), None,
                          td.Fake(cfg["curobo"], lambda m: pytest.fail("asked")), always=True)
    out = []
    for guard in (None, g):
        pl = fast.Planner(cfg, cal, {}, k["franka"], k["heal"], 1.0, 0.5, guard)
        out.append(pl.choose_and_plan(td.RES, 2, pick_convenient, pl.home["franka"], pl.home["heal"], tw.transit(cfg, "franka"),
                                      tw.transit(cfg, "heal"))[1:])
    for a, b in zip(out[0][0], out[1][0]):
        assert all(np.array_equal(t.q, td.paths(b)[n].q) for n, t in td.paths(a).items())


class Pictures:
    """A camera listener that shows the made-up table with the simulated arms where they are."""

    def __init__(self, which, world):
        self.which, self.world = which, world

    def frames(self, n, timeout_s=0):
        q = {w: a.true for w, a in self.world.arms.items()} or HOME
        if self.world.script:                                             # what each look finds, one after the other
            self.world.boxes = self.world.script.pop(0)
        was, to.T = to.T, (T1, T2)[self.which]
        try:
            d = to.picture(self.world.boxes, q, self.world.seed())[0]
            # cam2 runs with a smaller picture than cam1
            return (None, d, K) if self.which == 0 else (None, d[::2, ::2].copy(), K * [[.5], [.5], [1]])
        finally:
            to.T = was


HAND = [(-.60, -.50, .60, .64, .60)], [(-.66, -.56, .56, .62, .62)]
NUDGED = (-.64, -.52, .55, .65, .53)
WALL = (-.80, -.20, .26, .34, .75)                                       # nobody gets past this


@pytest.mark.parametrize("alone", [False, True, "suspense", "blocked"])
def test_the_whole_command(tmp_path, monkeypatch, alone):
    """fast --look --stop-before 2 with everything but the robots and the cameras: a box is placed at the stop, seen, and
    kept clear of; it is taken away before 3."""
    from pen_ds_assemble.scene import nearest, prepare
    count = iter(range(10 ** 6))
    world = NS(arms={}, boxes=[], script=[], seed=lambda: next(count))
    prompts = alone in (False, True)
    scripts = dict(suspense=[[], HAND[0], HAND[1], [BOX], [BOX], [NUDGED], [NUDGED], [NUDGED], [NUDGED]],
                   blocked=[[WALL], [WALL], [WALL], [BOX], [BOX], [BOX], [BOX]])
    r = pick_assemble.Runner.__new__(pick_assemble.Runner)
    r.args = NS(cycles=3, speed=1.0, sync=None, turns=False, watch=False, look=True, cam1_only=bool(alone), look_wait=0.0 if prompts else 0.2, stop_before=[2] if prompts else None, dry_run=False, pause=False)
    r.cfg = td.scene_cfg()
    r.cfg["vision"]["data_dir"] = str(tmp_path)
    r.cfg["watch"] = dict(r.cfg.get("watch") or {}, models=to.MODELS)
    r.cfg["fast"]["recheck"]["enabled"] = False
    pose = tmp_path / "cam2.json"
    if not alone:
        pose.write_text(json.dumps(dict(T_world_cam=T2.tolist())))
    r.cfg["camera2"]["pose_file"] = str(pose)
    r.calib, said, asked = to.CAL, [], []
    r.log = lambda *a: said.append(" ".join(map(str, a)))
    r.record_home = lambda: None
    r._va_cfg = lambda: {}
    r.arm = lambda w: NS(joints=lambda: np.asarray(r.cfg[w]["home_joints"], float), _chain=1, limits=1)
    r._camera_thread = lambda cfg=None, name="": (Pictures(0 if cfg is None else 1, world), lambda: None)
    r.save = lambda **k: None

    def detect():
        r._res, r.state = dict(td.RES, out_dir=str(tmp_path)), dict(detect=dict(detection="d"))
        T_lo = np.linalg.inv(to.CAL.T_heal_camlink) @ T1
        r._seen0 = (NS(calib=to.CAL), Pictures(0, world).frames(1)[1], K, T_lo)
    r.detect = detect

    class Parts:
        def __init__(self, *a):
            self.gone = set()

        def take(self, *ids):
            self.gone |= set(ids)

        def parts(self):
            return vision_io.without(r._res, self.gone)
    monkeypatch.setattr(vision_io, "Tracker", Parts)
    kin = simdrive.kins(r.cfg, td.URDF)
    import pen_ds_assemble.trajectory as tr
    monkeypatch.setattr(tr, "Kin", lambda chain, limits: next(it))
    it = iter([kin["franka"], kin["heal"]])
    monkeypatch.setattr(fast, "heal_controller_limit", lambda: 0.5)
    make = detour.Guard.make
    monkeypatch.setattr(detour.Guard, "make", staticmethod(
        lambda cfg, urdf, T, kin=None, client=None, always=False: make(cfg, td.URDF, T, None, NamedCuRobo(cfg["curobo"]), always)))

    def operator(prompt):
        asked.append(prompt)
        if "Place the obstacle" in prompt:
            world.boxes = [BOX]
        return ""
    monkeypatch.setattr(pick_assemble, "ask_operator", operator)
    got = {}

    def execute(cfg, first, n, next_plan, lim, on_state, log, ask, early, last, again, watcher, resume, stand, place):
        assert stand and last is None
        pl = NS(cfg=cfg, calib=again[0], va=again[1], speed=again[2], z=again[3], guard=again[4])

        def plan(i):
            if place is not None:
                assert place(i)
            if i == 1 and not prompts:
                world.script = list(scripts[alone])
            if i == 2:
                world.boxes, world.script = [], []
            return next_plan(i)
        # the arms of simulate() are filled in while it runs
        old = simdrive.SimDrive.__init__

        def init(self, which, *a, **k):
            old(self, which, *a, **k)
            world.arms[which] = self
        monkeypatch.setattr(simdrive.SimDrive, "__init__", init)
        got.update(simdrive.simulate(pl, first, n, plan, lim, urdf=td.URDF, stand=True))
        assert got["errors"] == [], (got["errors"], said)
        return got["t"], len(got["times"]["dropped"])
    monkeypatch.setattr(fast, "execute", execute)
    r.fast()
    text = "\n".join(said)
    assert got["errors"] == [] and sorted(got["times"]["dropped"]) == [0, 1, 2], text
    looks = [s for s in said if "[cameras] look" in s]
    want = [True, False, True, True] if prompts else [True, False, False, True, True]    # start, 2 (twice: changed), 3, home
    assert ["no obst" in s for s in looks] == want, text
    assert len(asked) == (2 if prompts else 1) and "3 of 3 assemblies" in text
    assert ("table changed meanwhile" in text) == (alone == "suspense") and ("NO FREE WAY" in text) == (alone == "blocked")
    if not prompts:
        assert text.count("STAND STILL") == text.count("THE ARMS MOVE") == 3
    g = make(r.cfg, td.URDF, to.CAL.franka_base_in_world(), None, None, True)
    x0, x1, y0, y1, z = NUDGED if alone == "suspense" else BOX
    g.now([dict(name="box", size=[x1 - x0, y1 - y0, z - .3], xyz=[(x0 + x1) / 2, (y0 + y1) / 2, (z + .3) / 2])])
    a, b = got["times"]["dropped"][0], got["times"]["dropped"][1]
    for w, arm in got["arms"].items():
        for row in arm.rows[int(a / .01):int(b / .01):10]:
            assert nearest(prepare(g.bodies(w, row[2:], None)), g.boxes(g.obstacles))[0] > 0.005


class NamedCuRobo(td.Direct):
    def _ask(self, msg):
        return dict(ok=True, engine="cuRobo", version="test", gpu="none") if msg["op"] == "hello" else super()._ask(msg)


def test_real_processes_wait_for_the_stop_and_the_plan(tmp_path):
    """fast.execute with simulated arms in their own processes, in real time: the next plan is made only after the drop."""
    cfg = td.scene_cfg()
    cfg["vision"]["data_dir"] = str(tmp_path)
    k, cal = simdrive.kins(cfg, td.URDF), to.CAL
    pl = fast.Planner(cfg, cal, {}, k["franka"], k["heal"], 1.0, 0.5)
    at = pl.start(pl.home["franka"], pl.home["heal"], tw.transit(cfg, "franka"), tw.transit(cfg, "heal"))
    c, end = pl.next_cycle(td.RES, at, 0, pick_convenient)
    order = []

    def next_plan(i):
        order.append(f"plan {i}")
        return pl.go_home(end)
    s, done = fast.execute(cfg, c, 1, next_plan, 0.5, lambda *a: None, lambda m: order.append(m),
                           again=(cal, {}, 1.0, dict(pl.z)), make=simdrive.make_real_time, stand=True,
                           place=lambda i: order.append("stop") or True)
    i = [k for k, m in enumerate(order) if "dropped at" in m][0]
    assert done == 1 and i < order.index("plan 1") and order.index("stop") < order.index("plan 1")


def test_cam2_is_received_only_while_it_is_needed(monkeypatch):
    import threading
    import time
    n = vision_io.DepthOnCall.__new__(vision_io.DepthOnCall)
    n._br, n._c = NS(imgmsg_to_cv2=lambda m, desired_encoding: m), dict(depth_topic="d", info_topic="i")
    n._want, n._subs, n._got, n._K, log = threading.Event(), [], [], None, []
    monkeypatch.setattr(vision_io.DepthOnCall, "create_subscription", lambda s, t, topic, f, q: log.append("+" + topic) or f, raising=False)
    monkeypatch.setattr(vision_io.DepthOnCall, "destroy_subscription", lambda s, f: log.append("-"), raising=False)
    run = threading.Event()
    run.set()

    def spin():
        while run.is_set():
            n.tick()
            for f in list(n._subs):
                f(np.full((4, 6), 1500, np.uint16) if f == n._depth else NS(k=np.eye(3).ravel()))
            time.sleep(0.005)
    n.tick()
    assert log == []
    th = threading.Thread(target=spin)
    th.start()
    for _ in range(2):
        _, d, k = n.frames(3, 5.0)
        assert d.shape == (4, 6) and np.allclose(d, 1.5) and k.shape == (3, 3)
        time.sleep(0.05)
        assert not n._subs
    run.clear()
    th.join()
    assert log == ["+d", "+i", "-", "-"] * 2
    with pytest.raises(RuntimeError, match="0/3"):
        n.frames(3, 0.1)


def test_taking_turns_around_an_obstacle():
    """One arm at a time: Franka goes around, HEAL's ways are what they were, and each keeps clear of the other standing."""
    from pen_ds_assemble.scene import nearest
    cfg, out = td.scene_cfg(), []
    cfg["fast"].update(turns=True, park=[0.0, -0.10, 0.05])
    k, cal = simdrive.kins(cfg, td.URDF), to.CAL
    for bars in ([], [td.BAR]):
        g = detour.Guard.make(cfg, td.URDF, cal.franka_base_in_world(), None, td.Direct(cfg["curobo"]), always=True)
        g.now(bars)
        pl = fast.Planner(cfg, cal, {}, k["franka"], k["heal"], 1.0, 0.5, g)
        at = pl.start(pl.home["franka"], pl.home["heal"], tw.transit(cfg, "franka"), tw.transit(cfg, "heal"))
        out.append(pl.next_cycle(td.RES, at, 0, pick_convenient)[0])
    a, b = out
    assert "(detour)" in b.franka["stage"].name and not any("(detour)" in t.name for t in b.heal.values())
    assert all(np.array_equal(t.q, b.heal[n].q) for n, t in a.heal.items())
    stand = g.bodies("heal", b.heal["pick"].q[0], None)
    for q in b.franka["stage"].q[::15]:
        assert nearest(g.bodies("franka", q, g.part(b, "franka", "stage")), stand)[0] > 0.02
        assert nearest(g.bodies("franka", q, g.part(b, "franka", "stage")), g.boxes(g.obstacles))[0] >= 0.0145


def test_heal_waits_for_franka_and_the_meeting_is_still_coupled(plan1=None):
    """Cycle.hold with the DS coupling: both pick at the same time, HEAL lifts its cap when Franka stands at 'stage'."""
    cfg = td.scene_cfg()
    k, cal, out = simdrive.kins(cfg, td.URDF), to.CAL, []
    for hold in (False, True):
        pl = fast.Planner(cfg, cal, {}, k["franka"], k["heal"], 1.0, 0.5)
        at = pl.start(pl.home["franka"], pl.home["heal"], tw.transit(cfg, "franka"), tw.transit(cfg, "heal"))
        c, end = pl.next_cycle(td.RES, at, 0, pick_convenient)
        c.hold = hold
        r = simdrive.simulate(pl, c, 1, lambda i: pl.go_home(end), 0.5, urdf=td.URDF)
        assert r["errors"] == [] and len(r["times"]["dropped"]) == 1
        off = [m for m in r["log"] if "off their planned line" in m]
        assert off and float(off[0].split("at most ")[1].split(" mm")[0]) < 0.3
        out.append((r["t"], np.array(r["arms"]["heal"].rows), np.array(r["arms"]["franka"].rows), c))
    t, H, F, c = out[1]
    low = np.abs(H[:, 2:] - c.heal["pick"].q[-1]).max(1) < 0.01                       # HEAL at its cap
    stage = c.franka["meet"].q[int(c.franka["meet"].marks["stage"] / 0.01)]
    there = F[np.abs(F[:, 2:] - stage).max(1) < 0.02][0, 0]
    assert H[low][-1, 0] > there - 0.3 and t < out[0][0] + 8.0
