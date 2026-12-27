"""Fast cycle: trajectory limits, tracking of a lagged and sticky arm, choice of parts (no ROS, no robot)."""
import numpy as np
import pytest

from pen_ds_assemble import fast
from pen_ds_assemble.trajectory import Kin, Traj, Tracker, Way, build, sample_path

kdl = pytest.importorskip("PyKDL")


def arm():
    """6-joint arm, 0.4 + 0.4 m links, spherical-like wrist."""
    c = kdl.Chain()
    J, F, V = kdl.Joint, kdl.Frame, kdl.Vector
    for ax, tip in ((J.RotZ, V(0, 0, 0.3)), (J.RotY, V(0, 0, 0.4)), (J.RotY, V(0, 0, 0.4)), (J.RotZ, V(0, 0, 0)),
                    (J.RotY, V(0, 0, 0.1)), (J.RotZ, V(0, 0, 0))):
        c.addSegment(kdl.Segment(J(ax), F(tip)))
    return Kin(c, [[-3.0, 3.0]] * 6)


Q0 = np.array([0.2, 0.5, 1.2, 0.1, 0.9, 0.0])


def shifted(T, d):
    T = T.copy()
    T[:3, 3] += d
    return T


def plan3(kin, **kw):
    A = kin.fk(Q0)
    ways = [Way("up", shifted(A, [0, 0, 0.1]), 0.03), Way("over", shifted(A, [-0.1, 0.15, 0.1]), 0.03),
            Way("down", shifted(A, [-0.1, 0.15, 0.0]), v=0.05)]
    return A, ways, build(kin, Q0, ways, v_max=0.5, vmax=0.6, amax=1.5, **kw)


def test_corners_are_rounded_and_ends_exact():
    kin = arm()
    A, ways, _ = plan3(kin)
    T, cap, idx = sample_path(A, ways, 0.5)
    P = np.array([t[:3, 3] for t in T])
    assert np.allclose(P[0], A[:3, 3]) and np.allclose(P[-1], ways[-1].T[:3, 3])
    assert 0.005 < np.linalg.norm(P - ways[0].T[:3, 3], axis=1).min() < 0.02     # passes near the corner, not over it
    assert idx["up"] < idx["over"] < idx["down"]
    assert cap[-1] == 0.05


def test_trajectory_keeps_joint_limits_and_starts_and_ends_at_rest():
    kin = arm()
    _, ways, tr = plan3(kin)
    assert np.abs(tr.qd).max() <= 0.6 * 1.02
    assert np.abs(np.diff(tr.qd, axis=0) / 0.01).max() < 1.5 * 2.0
    assert np.allclose(tr.q[0], Q0) and np.abs(tr.qd[[0, -1]]).max() == 0
    assert np.linalg.norm(kin.err(tr.q[-1], ways[-1].T)) < 1e-4
    assert 0 < tr.marks["up"] < tr.marks["over"] < tr.marks["down"] <= tr.T
    # the last, slow segment is straight down at its own speed
    P = np.array([kin.fk(q)[:3, 3] for q in tr.q[tr.t > tr.marks["over"] + 0.6]])
    assert np.linalg.norm(P[:, :2] - P[-1, :2], axis=1).max() < 0.001
    assert np.abs(np.diff(P[:, 2])).max() / 0.01 < 0.055


def test_out_of_reach_is_refused_before_moving():
    kin = arm()
    with pytest.raises(ValueError):
        build(kin, Q0, [Way("far", shifted(kin.fk(Q0), [1.0, 0, 0]))], v_max=0.5, vmax=0.6, amax=1.5)


@pytest.mark.parametrize("lag,alpha", [(0.07, 1.0), (0.12, 0.1)])      # HEAL; Franka with its 10 % command filter
def test_tracker_arrives_within_half_a_mm(lag, alpha):
    kin = arm()
    _, ways, tr = plan3(kin)
    q, f, buf = Q0 + 0.003, np.zeros(6), [np.zeros(6)] * (2 if alpha < 1 else 7)
    tk = Tracker(tr, [0.8] * 6, [1.5] * 6, lag)
    worst, last = 0.0, np.zeros(6)
    for k in range(int((tr.T + 2.0) / 0.01)):
        cmd = tk.step(k * 0.01, q)
        assert np.abs(cmd).max() <= 0.8 + 1e-9
        assert np.abs(cmd - last).max() <= 1.6 * 1.5 * 0.01 + 1e-9
        last = cmd
        buf = buf[1:] + [cmd]
        f = alpha * buf[0] + (1 - alpha) * f
        q = q + 0.01 * np.where(np.abs(f) < 0.0015, 0.0, f)            # joints stick at very low speed
        if k > 50:
            worst = max(worst, np.linalg.norm(kin.fk(q + tk.e)[:3, 3] - kin.fk(q)[:3, 3]))
    assert worst < 0.012
    assert np.linalg.norm(kin.err(q, ways[-1].T)[:3]) < 0.0005


def test_heal_never_plans_above_what_its_controller_accepts():
    cfg = dict(fast=dict(heal=dict(joint_vel=0.85, joint_acc=1.0), franka=dict(joint_vel=1.2, joint_acc=2.0)))
    v, a, hard = fast.limits(cfg, "heal", 1.0, 0.5)
    assert v < hard < 0.5
    v, _, hard = fast.limits(cfg, "heal", 1.0, 1.0)
    assert v == 0.85 and hard < 1.0
    assert fast.limits(cfg, "heal", 0.5, 0.5)[1] == 0.25


def test_each_assembly_gets_its_own_parts():
    from pen_ds_assemble.vision_io import pick_part
    cfg = dict(vision=dict(require_direction=[]))
    res = dict(parts=[dict(id=i, label=k, in_roi=True, pickable=True, confidence=0.9 - 0.1 * i)
                      for i, k in enumerate(["housing", "housing", "cap", "cap"])])
    assert [(p["id"], c["id"]) for p, c in fast.choose_parts(res, cfg, 2, pick_part)] == [(0, 2), (1, 3)]
    with pytest.raises(RuntimeError, match="only 2"):
        fast.choose_parts(res, cfg, 3, pick_part)


def test_part_freed_by_an_earlier_pick_and_near_ones_last():
    from pen_ds_assemble.vision_io import pick_part
    cfg = dict(vision=dict(require_direction=[]))
    def cap(i, **k):
        return dict(id=i, label="cap", in_roi=True, pickable=True, confidence=0.9 - 0.1 * i, **k)
    pens = [dict(id=10 + i, label="housing", in_roi=True, pickable=True, confidence=0.9) for i in range(3)]
    caps = [cap(0, near=[1], blocked_by=[]), cap(1, near=[], blocked_by=[]),
            dict(cap(2, near=[], blocked_by=[1]), pickable=False, pick_blocked="jaws would hit cap #1")]
    res = dict(parts=pens + caps)
    assert [c["id"] for _, c in fast.choose_parts(res, cfg, 3, pick_part)] == [1, 0, 2]
    assert caps[2]["pickable"] is False                                   # the detection itself is not changed
    with pytest.raises(RuntimeError, match="only 0"):                     # a skipped part still lies in the way
        fast.choose_parts(dict(parts=pens + caps[1:]), cfg, 1, pick_part, skip=[1])


def _tracker(parts):
    from types import SimpleNamespace
    from pen_ds_assemble.vision_io import Tracker as T
    t = T.__new__(T)
    t.det = SimpleNamespace(_neighbours=lambda res: None)
    t.res, t.gone, t.K = dict(parts=parts), set(), None
    t.f = dict(match_m=0.05, same_m=0.0015, same_deg=2.0)
    return t


def _part(i, x, y, label="cap", deg=0.0, **k):
    a = np.radians(deg)
    return dict(dict(id=i, label=label, center_base_m=[x, y, 0.32], in_roi=True, direction_known=True, pickable=True,
                     grasp={}, R_base_part=[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), **k)


def test_recheck_moved_hidden_lost_missed_and_new_parts():
    t = _tracker([_part(i, 0.1 * i, 0.0) for i in range(8)])
    t.take(7)
    found = [_part(0, 0.0003, 0.0), _part(1, 0.108, 0.0), _part(2, 0.2, 0.0, deg=10), _part(3, 0.5, 0.0), _part(4, 0.6, 0.0),
             _part(5, 0.7, 0.0), _part(6, 0.9, 0.3)]                      # 3 hidden, 4 gone, 7 still there, one new
    log = t.merge(found, lambda p: abs(p["center_base_m"][0] - 0.3) < 0.01, np.zeros((2, 2)))
    P = {p["id"]: p for p in t.parts()["parts"]}
    assert P[0]["center_base_m"][0] == 0.0 and P[1]["center_base_m"][0] == 0.108          # noise ignored, move taken
    assert P[2]["R_base_part"][0][0] < 0.99
    assert P[3]["unseen"] and P[3]["pickable"] and not P[1]["unseen"]
    assert not P[4]["pickable"] and P[4]["lost"]
    assert 7 not in P and sorted(P) == [0, 1, 2, 3, 4, 5, 6, 8, 9]
    assert any("pick missed" in s for s in log) and any("is new" in s for s in log)


def test_recheck_that_finds_almost_nothing_is_not_believed():
    t = _tracker([_part(i, 0.1 * i, 0.0) for i in range(6)])
    with pytest.raises(RuntimeError, match="not found at once"):
        t.merge([_part(0, 0.0, 0.0)], lambda p: False, np.zeros((2, 2)))
    assert all(p["pickable"] and not p.get("lost") for p in t.parts()["parts"])


def test_a_lost_part_comes_back_when_seen_again():
    t = _tracker([_part(i, 0.1 * i, 0.0) for i in range(4)])
    f = [_part(i, 0.1 * i, 0.0) for i in range(4)]
    t.merge(f[1:], lambda p: False, np.zeros((2, 2)))
    assert not t.parts()["parts"][0]["pickable"]
    t.merge(f, lambda p: False, np.zeros((2, 2)))
    assert all(p["pickable"] for p in t.parts()["parts"])


def test_detect_uses_the_mask_it_is_given(monkeypatch):
    from types import SimpleNamespace
    from pen_ds_assemble import vision_io as V
    d = V.PenDetector.__new__(V.PenDetector)
    d.cfg = dict(vision=dict(paper_only=dict(enabled=True)))
    monkeypatch.setattr(V, "paper_mask", lambda *a: pytest.fail("looked for the sheets again"))
    d.va = dict(Intrinsics=lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))      # stop right after the mask step
    m = np.zeros((4, 4), np.uint8)
    m[1:3, 1:3] = 1
    with pytest.raises(KeyboardInterrupt):
        d.detect(np.full((4, 4, 3), 200, np.uint8), np.ones((4, 4), np.float32), np.eye(3), np.eye(4), mask=m)
    assert d.last_mask is m


def test_early_look_only_adds_and_counts_as_seen():
    t = _tracker([_part(i, 0.1 * i, 0.0) for i in range(4)])
    log = t.merge([_part(0, 0.0, 0.0), _part(1, 0.11, 0.0), _part(9, 0.9, 0.0)], lambda p: False, np.zeros((2, 2)), first=True)
    P = t.parts()["parts"]
    assert len(P) == 4 and all(p["pickable"] for p in P) and len(log) == 1            # 2, 3 not declared lost, 9 not new
    assert P[1]["center_base_m"][0] == 0.11
    t.merge([_part(3, 0.3, 0.0)], lambda p: p["center_base_m"][0] < 0.29, np.zeros((2, 2)))
    U = {p["id"]: bool(p["unseen"]) for p in t.parts()["parts"]}
    assert U == {0: False, 1: False, 2: True, 3: False}


def test_part_out_of_reach_now_is_tried_again_next_cycle():
    from pen_ds_assemble.vision_io import pick_part
    pl = fast.Planner.__new__(fast.Planner)
    pl.cfg = dict(vision=dict(require_direction=[]))
    pl.start, pl.go_home = lambda *a: 0, lambda at: at

    def cycle(at, i, pen, cap):
        if cap["id"] == 0 and i == 0:
            raise fast.PartError(cap, "joint limit")
        return fast.Cycle(pen, cap), at + 1
    pl.cycle = cycle
    def part(i, label):
        return dict(id=i, label=label, in_roi=True, pickable=True, confidence=0.9 - 0.01 * i)
    res = dict(parts=[part(0, "cap"), part(1, "cap"), part(2, "housing"), part(3, "housing")])
    pairs, cycles, home = pl.choose_and_plan(res, 2, pick_part, 0, 0, 0, 0)
    assert [c["id"] for _, c in pairs] == [1, 0] and len(cycles) == home == 2
    with pytest.raises(RuntimeError, match="only 2 can be planned"):
        pl.choose_and_plan(res, 3, pick_part, 0, 0, 0, 0)


def _last_check(parts, pen=0, cap=10, **f):
    from types import SimpleNamespace
    from pen_ds_assemble.vision_io import LastCheck
    t = _tracker(parts)
    t.det.cfg = dict(fast=dict(last_check=dict(dict(move_m=0.003, move_deg=3.0, max_corrections=2), **f)))
    t.take(pen, cap)
    seen = {}

    def update(color, depth, first):
        assert first
        return t.merge(seen["found"], seen.get("hidden", lambda p: False), np.zeros((2, 2)), first)
    t.update = update

    def pick(res, label, cfg):
        c = [p for p in res["parts"] if p["label"] == label and p["pickable"]]
        if not c:
            raise RuntimeError("none")
        return c[0]
    used = []
    lc = LastCheck(t, lambda: (None, None), pick, lambda *a: used.append(a))
    P = {p["id"]: p for p in parts}
    lc.start(SimpleNamespace(pen=dict(P[pen]), cap=dict(P[cap])))

    def look(found, hidden=lambda p: False, arms=("franka", "heal")):
        seen.update(found=found, hidden=hidden)
        return lc.look(arms)
    return t, lc, look, used


def _scene(**at):
    """Two pens (0, 1) and two caps (10, 11); at: p0=(x, y, deg)."""
    w = dict(p0=(0.0, 0.0, 0), p1=(0.2, 0.0, 0), p10=(0.5, 0.0, 0), p11=(0.7, 0.0, 0))
    w.update(at)
    return [_part(int(k[1:]), x, y, "housing" if int(k[1:]) < 10 else "cap", deg) for k, (x, y, deg) in w.items() if x is not None]


def test_last_check_leaves_parts_alone_that_did_not_move():
    t, lc, look, _ = _last_check(_scene())
    for _ in range(4):
        assert look(_scene(p0=(0.002, 0.0, 1.0))) == {}
    assert t.gone == {0, 10} and lc.seen == dict(franka=4, heal=4)


def test_last_check_needs_two_pictures_at_the_same_new_pose():
    t, lc, look, used = _last_check(_scene())
    assert look(_scene(p0=(0.01, 0.0, 0))) == {}
    assert look(_scene(p0=(0.03, 0.0, 0))) == {}                          # still being pushed
    out = look(_scene(p0=(0.03, 0.0, 0)))
    assert list(out) == ["franka"] and [p["id"] for p in out["franka"]] == [0, 1]
    assert out["franka"][0]["center_base_m"][0] == 0.03
    assert look(_scene(p0=(0.04, 0.0, 0))) == {}                          # its arm is still planning
    lc.used("franka", 0, out["franka"][0], "end", None)
    assert look(_scene(p0=(0.03, 0.0, 0))) == {} and t.gone == {0, 10} and used[0][0] == "franka"


def test_last_check_turned_part_and_one_moved_back():
    _, _, look, _ = _last_check(_scene())
    assert look(_scene(p10=(0.5, 0.0, 10))) == {} and look(_scene()) == {} and look(_scene(p10=(0.5, 0.0, 10))) == {}
    assert list(look(_scene(p10=(0.5, 0.0, 10)))) == ["heal"]


def test_last_check_cannot_judge_a_hidden_part():
    _, lc, look, _ = _last_check(_scene())
    for _ in range(3):
        assert look(_scene(p10=(None, 0, 0)), hidden=lambda p: p["label"] == "cap") == {}
    assert lc.seen["heal"] == 0 and lc.seen["franka"] == 3


def test_last_check_takes_another_part_when_one_is_gone():
    t, lc, look, _ = _last_check(_scene())
    gone = _scene(p10=(None, 0, 0))
    assert look(gone) == {}
    out = look(gone)["heal"]
    assert [p["id"] for p in out] == [11, 10]                             # last choice: where it was
    lc.used("heal", 0, out[0], "end", [])
    look(gone)
    assert t.gone == {0, 11}
    _, _, look, _ = _last_check([p for p in _scene() if p["id"] != 11])   # no other one: keep the path
    assert look([p for p in gone if p["id"] != 11]) == {} and look([p for p in gone if p["id"] != 11]) == {}


def test_last_check_stops_when_the_part_cannot_be_picked_any_more():
    t, _, look, _ = _last_check([p for p in _scene() if p["id"] != 1])
    def blocked(res):
        for p in res["parts"]:
            if p["id"] == 0:
                p.update(pickable=False, pick_blocked="tray wall")
    t.det._neighbours = blocked
    new = [p for p in _scene(p0=(0.03, 0.0, 0)) if p["id"] != 1]
    assert look(new) == {}
    with pytest.raises(fast.NoPart, match="tray wall"):
        look(new)


def test_last_check_limits_its_corrections():
    _, lc, look, _ = _last_check(_scene(), max_corrections=1)
    look(_scene(p0=(0.01, 0.0, 0)))
    out = look(_scene(p0=(0.01, 0.0, 0)))
    lc.used("franka", 0, out["franka"][0], "end", None)
    assert look(_scene(p0=(0.03, 0.0, 0))) == {} and look(_scene(p0=(0.03, 0.0, 0))) == {}


def test_a_push_is_saved_and_a_failed_save_never_stops_a_run(tmp_path):
    cfg = dict(fast={}, assembly=dict(taught=dict(push_dir_world=[-1.0, 0.0, 0.0])), vision=dict(data_dir=str(tmp_path)))
    rows = [(0.01 * k, np.array([-0.001 * k, 0.1, 0.2]), np.array([-0.0008 * k, 0.1, 0.2])) for k in range(50)]
    f = fast.save_push(cfg, "heal push 3", rows, "contact")
    a = np.loadtxt(f, delimiter=",", skiprows=2)
    assert a.shape == (50, 7) and np.allclose(a[-1, 1:4], [49.0, 39.2, 9.8]) and "contact" in open(f).readline()
    assert fast.save_push(cfg, "x", [], "reached") is None                                 # stopped before the first step
    assert fast.save_push(cfg, "x", rows, "reached", folder=f) is None                     # the folder is a file
    cfg["fast"]["record_push"] = False
    assert fast.save_push(cfg, "x", rows, "reached") is None
