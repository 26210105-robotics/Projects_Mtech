"""Obstacles: detour.py with the CPU stand-in for cuRobo's server, and with servers that answer nonsense."""
import json
import os
import pickle
import sys
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(ROOT, "curobo_server")]
import server  # noqa: E402
import standin  # noqa: E402
from pen_ds_assemble import detour, fast, simdrive  # noqa: E402
from pen_ds_assemble.common import Calibration, load_config  # noqa: E402
from pen_ds_assemble.pick_assemble import Runner  # noqa: E402
from pen_ds_assemble.vision_io import PenDetector, pick_convenient  # noqa: E402

BAR = dict(name="bar", size=[.03, .30, .03], xyz=[-.69, .36, .46])      # across Franka's way from the pens to HEAL
LOW = dict(name="low", size=[.03, .20, .04], xyz=[-.09, .36, .43])      # between HEAL's home and the cap tray
FAR = dict(name="far", size=[.1, .1, .2], xyz=[-.5, .9, .5])
URDF = simdrive.urdfs()
RES = json.load(open(os.path.join(HERE, "layout.json")))


def scene_cfg():
    """The config with the table as it was on 24 December: these tests bring their own obstacles, and must not depend on
    what stands on the real table today."""
    cfg = load_config(os.path.join(HERE, "..", "config", "pick_assemble.yaml"))
    cfg["curobo"].update(obstacles=[], fixed=[
        dict(name="board", size=[1.30, 0.60, 0.30], xyz=[-0.45, 0.45, 0.150]),
        dict(name="pen tray", size=[0.38, 0.38, 0.085], xyz=[-0.84, 0.42, 0.3425]),
        dict(name="cap tray", size=[0.30, 0.38, 0.085], xyz=[-0.20, 0.405, 0.3425]),
        dict(name="drop tray", size=[0.215, 0.104, 0.05], xyz=[-0.523, 0.402, 0.325], rpy_deg=[0, 0, 6.4])])
    cfg["assembly"]["drop"]["pen_center_world"] = [-0.523, 0.402, 0.41]
    cfg["heal"]["gripper"]["housing_m"] = [0.09, 0.14, 0.13]
    return cfg


class Direct(detour.Client):
    """The stand-in without a socket."""
    engine = None

    def _ask(self, msg):
        Direct.engine = Direct.engine or standin.Engine()
        return server.answer(Direct.engine, json.dumps(msg))


class Fake(detour.Client):
    def __init__(self, c, f):
        super().__init__(c)
        self.f = f

    def _ask(self, msg):
        return self.f(msg)


def planner(obstacles, client=Direct, **cu):
    cfg = scene_cfg()
    cfg["curobo"].update(obstacles=obstacles, **cu)
    k, cal = simdrive.kins(cfg, URDF), Calibration(cfg)
    g = detour.Guard.make(cfg, URDF, cal.franka_base_in_world(), None, client(cfg["curobo"]))
    pl = fast.Planner(cfg, cal, PenDetector(cfg).va_cfg, k["franka"], k["heal"], 1.0, 0.5, g)
    z = {w: Runner.transit_z(NS(cfg=cfg), w) for w in k}
    return pl, pl.start(pl.home["franka"], pl.home["heal"], z["franka"], z["heal"])


def paths(c):
    return {**{"franka " + n: t for n, t in c.franka.items()}, **{"heal " + n: t for n, t in c.heal.items()}}


@pytest.fixture(scope="module")
def plain():
    pl, at = planner([])
    return pl, *pl.next_cycle(RES, at, 0, pick_convenient)


@pytest.fixture(scope="module")
def mended():
    pl, at = planner([BAR, LOW])
    return pl, at, *pl.next_cycle(RES, at, 0, pick_convenient)


def test_nothing_configured_means_nothing_changes(plain):
    pl, c, _ = plain
    assert pl.guard is None
    pl2, at = planner([FAR], client=lambda c: Fake(c, lambda m: pytest.fail("asked without need")))
    c2, _ = pl2.next_cycle(RES, at, 0, pick_convenient)
    for n, t in paths(c).items():
        assert np.array_equal(t.q, paths(c2)[n].q), n


def test_a_blocked_path_goes_around(plain, mended):
    pl, at, c, end = mended
    old, new, g = paths(plain[1]), paths(c), pl.guard
    changed = {n for n, t in new.items() if "(detour)" in t.name}
    assert {"franka meet", "heal pick"} <= changed
    for n, t in new.items():
        w, name = n.split()
        assert g.distance(w, t, g.part(c, w, name), g.boxes(g.obstacles))[0] >= 0.015
        v, a, hard = fast.limits(pl.cfg, w, 1.0, 0.5)
        assert np.abs(t.qd).max() <= hard and np.abs(np.diff(t.q, axis=0)).max() < 0.02
        assert np.abs(np.diff(t.qd, axis=0)).max() / 0.01 < 4.0
    for n in ("franka meet",):                                  # grasp, slide in and hand-over are where they were
        assert np.allclose(new[n].q[0], old[n].q[0]) and np.allclose(new[n].q[-1], old[n].q[-1], atol=1e-9)
        assert {"stage", "present"} <= set(new[n].marks)
    assert {"approach", "pre", "near", "soft", "push"} <= set(new["heal roll"].marks)


def test_the_push_is_not_touched(plain, mended):
    a, b = plain[1].heal["roll"], mended[2].heal["roll"]
    qa, qb = (t.q[int(t.marks["near"] / 0.01):] for t in (a, b))
    n = min(len(qa), len(qb))
    assert abs(len(qa) - len(qb)) <= 1 and np.abs(qa[-n:] - qb[-n:]).max() < 1e-3


def test_push_and_slide_are_never_replaced(plain):
    """events + faster: they are paths of their own there. A planner that is always 'faster' must not get them."""
    cfg = scene_cfg()
    cfg["fast"]["sync"] = "events"
    cfg["curobo"].update(use="faster", clearance_m=0.015)
    k, cal, asked = simdrive.kins(cfg, URDF), Calibration(cfg), []
    g = detour.Guard.make(cfg, URDF, cal.franka_base_in_world(), None,
                          Fake(cfg["curobo"], lambda m: asked.append(m) or bad_line(m)))
    out = []
    for guard in (None, g):
        pl = fast.Planner(cfg, cal, PenDetector(cfg).va_cfg, k["franka"], k["heal"], 1.0, 0.5, guard)
        z = {w: Runner.transit_z(NS(cfg=cfg), w) for w in k}
        out.append(pl.next_cycle(RES, pl.start(pl.home["franka"], pl.home["heal"], z["franka"], z["heal"]), 0,
                                 pick_convenient)[0])
    assert asked
    for a, b in ((out[0].heal["push"], out[1].heal["push"]), (out[0].franka["slide"], out[1].franka["slide"])):
        assert a.name == b.name and np.array_equal(a.q, b.q)


def test_an_obstacle_at_the_cap_end_of_the_drop_is_seen():
    """The cap makes the pen 18 mm longer: this box is 16 mm from the bare pen and touches the cap."""
    pl, at = planner([dict(name="b", size=[.012, .03, .03], xyz=[-.4366, .4013, .3819])],
                     client=lambda c: Fake(c, lambda m: dict(ok=False, why="none")))
    pl.f["drop_ways"] = None                                    # only the usual drop: the others would avoid it
    with pytest.raises(fast.PartError):
        pl.cycle(at, 0, *(next(p for p in RES["parts"] if p["id"] == i) for i in (4, 7)))


def test_every_question_starts_and_ends_free_in_the_sphere_model(plain):
    pl, at = planner([FAR])
    g, m = pl.guard, {w: standin.Model(w) for w in ("franka", "heal")}
    res = RES
    for i in range(3):
        c, at = pl.next_cycle(res, at, i, pick_convenient)
        res = dict(res, parts=[p for p in res["parts"] if p["id"] not in (c.pen["id"], c.cap["id"])])
        for n, t in paths(c).items():
            w = n.split()[0]
            a, b = g.window(w, t)
            assert min(m[w].gap(t.raw["Q"][k], None) for k in (a, b)) > 0, n


def test_heal_keeps_clear_of_the_drop_before(mended):
    """Also when that drop was not changed: it is among the boxes cuRobo gets."""
    pl, _, c, end = mended
    boxes, _ = pl.guard.drops[0]
    left = dict(RES, parts=[p for p in RES["parts"] if p["id"] not in (c.pen["id"], c.cap["id"])])
    c2, _ = pl.next_cycle(left, end, 1, pick_convenient)
    assert boxes and c2.before[0] is boxes


def test_both_arms_planned_again():
    from multiprocessing import Array
    notes, T = Array("i", 4), lambda n: NS(name=n)
    say = lambda w, i, name: fast.only_one(NS(which=w), i, NS(franka={"a": T(name)}, heal={"a": T(name)}), notes)  # noqa: E731
    say("franka", 0, "x")
    say("heal", 0, "x")
    say("franka", 1, "x (detour)")
    with pytest.raises(RuntimeError, match="both moved"):
        say("heal", 1, "x")


def test_replan_keeps_clear_too(mended):
    pl, at, c, _ = mended
    part = [p for p in RES["parts"] if p["label"] == "housing" and p["id"] != c.pen["id"]][0]
    new, _, _ = pl.replan("franka", c, 0, c.franka["pick"].q[60], c.pen)
    g = pl.guard
    for n, t in new.franka.items():
        assert g.distance("franka", t, g.part(new, "franka", n), g.boxes(g.obstacles))[0] >= 0.015, n
    assert part


def bad_line(m):                                                # straight through whatever is there
    return dict(ok=True, path=np.linspace(m["start"], m["goal"], 40).tolist())


@pytest.mark.parametrize("name,f", [
    ("through the obstacle", bad_line),
    ("nan", lambda m: dict(ok=True, path=[m["start"], [float("nan")] * len(m["start"]), m["goal"]])),
    ("wrong width", lambda m: dict(ok=True, path=[[0.0], [1.0]])),
    ("other goal", lambda m: dict(ok=True, path=[m["start"], m["start"]])),
    ("jump", lambda m: dict(ok=True, path=[m["start"], (np.array(m["start"]) + 1.5).tolist(), m["goal"]])),
    ("no path", lambda m: dict(ok=False, why="no path found")),
])
def test_a_wrong_answer_is_refused(name, f):
    pl, at = planner([BAR], client=lambda c: Fake(c, f))
    with pytest.raises(fast.PartError):
        pen = next(p for p in RES["parts"] if p["id"] == 4)
        cap = next(p for p in RES["parts"] if p["id"] == 7)
        pl.cycle(at, 0, pen, cap)


def test_no_server_refuses_only_what_is_blocked():
    nobody = lambda c: detour.Client(dict(c, port=1))  # noqa: E731
    pen, cap = (next(p for p in RES["parts"] if p["id"] == i) for i in (4, 7))
    pl, at = planner([FAR], client=nobody)
    pl.cycle(at, 0, pen, cap)
    pl, at = planner([BAR], client=nobody)
    with pytest.raises(fast.PartError, match="did not answer"):
        pl.cycle(at, 0, pen, cap)


@pytest.mark.parametrize("b", [dict(size=[.1, .1], xyz=[0, 0, 0]), dict(size=[.1, .1, 0], xyz=[0, 0, 0]),
                               dict(xyz=[0, 0, 0]), dict(size=[.1] * 3, xyz=[0, 0, 0], yaw=3)])
def test_a_wrong_obstacle_is_an_error(b):
    with pytest.raises(ValueError):
        planner([b])


def test_swept_boxes_enclose_the_arm(mended):
    pl, _, c, _ = mended
    g, tr = pl.guard, c.heal["pick"]
    B = g.swept("heal", [(tr, None, 0, len(tr.raw["Q"]) - 1)])
    for q in tr.q[::25]:
        P = []
        for _, s, T in g.bodies("heal", q, None):
            lo, hi = np.array(s.aabb_local.min_).ravel(), np.array(s.aabb_local.max_).ravel()
            P.append((lo + hi) / 2 @ T[:3, :3].T + T[:3, 3])
        for p in P:
            assert any((np.abs((p - T[:3, 3]) @ T[:3, :3]) <= np.asarray(s) / 2 + 1e-6).all() for _, s, T in B)


def test_guard_goes_to_another_process(mended):
    g = pickle.loads(pickle.dumps(mended[0].guard))
    assert g._arms is None and g.obstacles[0][0] == "bar"


def test_robot_files_are_the_robots():
    cfg = scene_cfg()
    for w, k in simdrive.kins(cfg, URDF).items():
        m, rng = standin.Model(w), np.random.default_rng(0)
        assert m.gap(np.array(cfg[w]["home_joints"]), None) > 0
        for _ in range(50):
            q = rng.uniform(m.lim[:, 0], m.lim[:, 1])
            assert np.abs(m.fk(q)[-1] - k.fk(q)).max() < 1e-6
        d, names = server.robot_dict(w)
        kin = d["robot_cfg"]["kinematics"]
        assert names == cfg[w]["joint_names"] and set(kin["collision_link_names"]) == set(kin["collision_spheres"])


def test_socket_and_bad_questions():
    e = NS(name="test", plan=lambda r: dict(ok=True, path=[r["start"], r["goal"]]))
    s = server.serve(e, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    c = detour.Client(dict(port=s.server_address[1]))
    q = dict(op="plan", robot="heal", start=[0.0] * 6, goal=[0.1] * 6, boxes=[])
    assert c.ask(op="hello")["engine"] == "test" and len(c.ask(**q)["path"]) == 2
    for bad in (dict(q, robot="x"), dict(q, goal=[0.1] * 5), dict(q, boxes=[dict(dims=[1, 1, 0], xyz=[0] * 3, xyzw=[0, 0, 0, 1])])):
        assert not c.ask(**bad)["ok"]
    s.shutdown()


def test_abandoned_questions_are_skipped():
    import socket
    import time
    asked = []

    def slow(r):
        asked.append(1)
        time.sleep(0.6)
        return dict(ok=True, path=[r["start"], r["goal"]])
    s = server.serve(NS(name="test", plan=slow), "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    q = json.dumps(dict(op="plan", robot="heal", start=[0.0] * 6, goal=[0.1] * 6, boxes=[])) + "\n"
    for _ in range(3):
        with socket.create_connection(s.server_address) as c:
            c.sendall(q.encode())
            time.sleep(0.05)
    t = time.time()
    assert detour.Client(dict(port=s.server_address[1])).ask(op="hello")["ok"] and time.time() - t < 1.0 and len(asked) == 1
    s.shutdown()


def test_an_obstacle_behind_the_drop_tray():
    """The usual drop is too close to it: the pen turned a little, and a step aside before the way home."""
    pl, at = planner([dict(name="near", size=[0.10, 0.40, 0.40], xyz=[-0.607, 0.69, 0.50])])
    c, at = pl.next_cycle(RES, at, 0, pick_convenient)
    assert pl.way != fast.USUAL
    home, g = pl.go_home(at), pl.guard
    for n, t in {**c.franka, "home": home["franka"]}.items():
        assert g.distance("franka", t, g.part(c, "franka", n), g.boxes(g.obstacles))[0] >= 0.015, n
    # both ends of the capped pen are still inside the drop tray
    T = pl.world("franka", c.franka["drop"].q[-1])
    end, ax, L, _ = g.part(c, "franka", "drop")
    a = np.radians(6.4)
    for p in (end, np.asarray(end) - np.asarray(ax) * L):
        d = (T[:3, :3] @ p + T[:3, 3])[:2] - [-0.523, 0.402]
        x, y = d[0] * np.cos(a) + d[1] * np.sin(a), -d[0] * np.sin(a) + d[1] * np.cos(a)
        assert abs(x) < 0.1075 and abs(y) < 0.052, (x, y)
    pl, at = planner([])
    pl.next_cycle(RES, at, 0, pick_convenient)
    assert pl.way == fast.USUAL


def test_a_new_path_during_the_run_keeps_the_drop():
    """A pen that moved: the arm's own process plans again with a planner of its own, and drops where it was planned."""
    near = [dict(name="near", size=[0.10, 0.40, 0.40], xyz=[-0.607, 0.69, 0.50])]
    pl, at = planner(near)
    c, _ = pl.next_cycle(RES, at, 0, pick_convenient)
    own, at = planner(near)
    pen = json.loads(json.dumps(c.pen))
    for k in ("center_base_m", "assembly_end_base_m", "other_end_base_m"):
        pen[k][0] -= 0.01
    pen["grasp"]["position_base_m"][0] -= 0.01
    q = c.franka["pick"].q[len(c.franka["pick"].q) // 3]
    new, _, _ = own.replan("franka", c, 0, q, pen)
    assert np.allclose(new.franka["drop"].T_end, c.franka["drop"].T_end, atol=2e-3)
