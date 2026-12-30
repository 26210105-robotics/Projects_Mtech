"""Offline geometry checks (no ROS): python3 -m pytest test/ -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pen_ds_assemble import plan  # noqa: E402
from pen_ds_assemble.common import Calibration, inv_T, load_config, make_T  # noqa: E402

CFG = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "config", "pick_assemble.yaml"))
# the geometric tests check the nib-point planner; the taught hand-over has its own test below
CFG["assembly"].setdefault("taught", {})["enabled"] = False
# the old-pad tests run without the long attachment; it has its own tests below
CFG["franka"].setdefault("attachment", {})["enabled"] = False
CFG["heal"].setdefault("attachment", {})["enabled"] = False
VA = {"true_dims": {"housing": {"outer_diameter": 8.36, "length": 134.12},
                    "cap": {"outer_diameter": 10.22, "length": 41.51}}}


def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def part(label, center, yaw_deg, length_m, grasp_off_m, radius_m, table_z=0.0):
    R_part = rz(yaw_deg)                                   # x toward the assembly end, z up
    c = np.array([center[0], center[1], table_z + radius_m])
    x = R_part[:, 0]
    R_grasp = np.c_[x, -R_part[:, 1], -R_part[:, 2]]      # z down, y across, x toward the assembly end
    return dict(label=label, width_mm=2000 * radius_m, R_base_part=R_part.tolist(),
                center_base_m=c.tolist(),
                assembly_end_base_m=(c + x * length_m / 2).tolist(),
                other_end_base_m=(c - x * length_m / 2).tolist(),
                grasp=dict(position_base_m=(c + x * grasp_off_m).tolist(), R_base_grasp=R_grasp.tolist()))


@pytest.mark.parametrize("yaw", [0, 37, 120, -150])
def test_franka_present_puts_nib_on_target(yaw):
    xy = [-0.85, 0.45]                                                   # in the pen tray
    zs = plan.surface_z(CFG, *xy)
    p = part("housing", xy, yaw, 0.134, -0.055, 0.00418, table_z=zs or 0.0)
    T_now = make_T(np.diag([1.0, -1.0, -1.0]), [-0.4, 0.0, 0.4])
    goals, info = plan.franka_pick(p, CFG, VA, T_now, 0.2958)
    G = goals["grasp"]
    assert np.allclose(G[:3, 2], [0, 0, -1], atol=1e-9)            # tcp z down
    assert abs(G[:3, 0] @ np.asarray(p["R_base_part"])[:, 0]) > 0.999   # tcp x along the pen
    fg = CFG["franka"]["grasp"]                                          # pads just clear the table
    want = fg.get("grasp_tcp_z_world_m")                                 # fixed height wins over the plane
    gxy = G[:2, 3]
    if want is None and fg.get("grasp_tcp_above_surface_m") is not None and zs is not None:
        want = plan.surface_z(CFG, *gxy) + fg["grasp_tcp_above_surface_m"]   # follows the sheet plane
    elif want is None:
        want = 0.2958 + fg["fingertip_below_tcp_m"] + fg["fingertip_clearance_m"]
    assert abs(G[2, 3] - want) < 1e-9
    assert info["nib_in_tcp_m"][0] > 0.05                               # nib out of the hand FRONT (+x)
    pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], CFG)["present"]
    nib = pres[:3, :3] @ np.asarray(info["nib_in_tcp_m"]) + pres[:3, 3]
    assert np.allclose(nib, CFG["assembly"]["nib_point_world"], atol=1e-9)
    axis = pres[:3, :3] @ np.asarray(info["axis_in_tcp"])
    assert np.allclose(axis, CFG["assembly"]["nib_axis_world"], atol=1e-9)
    assert np.allclose(pres[:3, 2], [0, 0, -1], atol=1e-9)


@pytest.mark.parametrize("yaw", [0, 64, -100, 179])
def test_heal_cap_lines_up_with_nib(yaw):
    xy = [-0.25, 0.36]                                                   # near half of the cap tray
    zs = plan.surface_z(CFG, *xy)
    p = part("cap", xy, yaw, 0.0415, -0.010, 0.00511, table_z=(zs or 0.0) + 0.006)   # depth reads it 6 mm high
    T_now = make_T(rz(30), [-0.3, -0.1, 0.45])
    goals, info = plan.heal_pick(p, CFG, VA, T_now, 0.2958)
    G = goals["grasp"]
    assert np.allclose(G[:3, 2], [0, 0, 1], atol=1e-9)              # z_ee up, gripper down
    hg = CFG["heal"]["grasp"]
    gp = np.asarray(p["grasp"]["position_base_m"])
    if hg.get("grasp_ee_z_world_m") is not None:                     # fixed height wins over the plane
        assert abs(G[2, 3] - hg["grasp_ee_z_world_m"]) < 1e-9
        assert abs(goals["hover"][2, 3] - G[2, 3] - (hg["hover_m"] - hg["tip_clearance_m"])) < 1e-6
    elif hg.get("grasp_ee_above_surface_m") is not None and zs is not None:
        assert abs(G[2, 3] - plan.surface_z(CFG, gp[0], gp[1]) - hg["grasp_ee_above_surface_m"]) < 1e-9
        assert abs(goals["hover"][2, 3] - G[2, 3] - (hg["hover_m"] - hg["tip_clearance_m"])) < 1e-6
        # hover / lift step toward the HEAL base, pregrasp -> grasp is vertical
        assert np.allclose(goals["pregrasp"][:2, 3], G[:2, 3], atol=1e-9)
        for k, key in (("hover", "hover_toward_base_m"), ("lift", "lift_toward_base_m")):
            d = np.linalg.norm(G[:2, 3]) - np.linalg.norm(goals[k][:2, 3])
            assert abs(d - hg.get(key, 0.0)) < 2e-3, k
        # the cap's open end is put on the sheet plane (its own depth was 6 mm high), not at table_z
        oe = G[:3, :3] @ np.asarray(info["open_end_in_ee_m"]) + G[:3, 3]
        assert abs(oe[2] - (plan.surface_z(CFG, gp[0], gp[1]) + 0.00511)) < 2e-3
    else:
        assert abs(G[2, 3] - CFG["heal"]["tcp_offset_m"] - hg["tip_clearance_m"]) < 1e-9
    ins = plan.heal_insert(info["open_end_in_ee_m"], info["axis_in_ee"], CFG)
    a = np.asarray(CFG["assembly"]["nib_axis_world"], float)
    nib = np.asarray(CFG["assembly"]["nib_point_world"], float)
    nib = nib + np.asarray(CFG["assembly"].get("heal_insert_offset_world_m") or [0, 0, 0], float)
    for name, expect in (("pre", nib + a * CFG["assembly"]["standoff_m"]),
                         ("push", nib - a * CFG["assembly"]["cap_push_depth_m"])):
        T = ins[name]
        open_end = T[:3, :3] @ np.asarray(info["open_end_in_ee_m"]) + T[:3, 3]
        assert np.allclose(open_end, expect, atol=1e-9), name
        cap_axis = T[:3, :3] @ np.asarray(info["axis_in_ee"])
        assert np.allclose(cap_axis, -a, atol=1e-9), name                # opening faces the nib
        assert np.allclose(T[:3, 2], [0, 0, 1], atol=1e-9)


def test_calibration_franka_base():
    c = Calibration(CFG)
    Tb = c.franka_base_in_world()
    assert np.linalg.norm(Tb[:2, 3] - [-0.8046, -0.0470]) < 0.005        # 2026-12-23 refitted values
    T = make_T(rz(10), [0.1, 0.2, 0.3])
    assert np.allclose(inv_T(c.T_franka_world) @ c.to_franka(T), T)


def test_reach_check_refuses_far_goal():
    with pytest.raises(ValueError):
        plan.check_reach({"x": make_T(t=[2.0, 0, 0])}, np.eye(4), 0.8, "HEAL")


def test_drop_puts_pen_middle_over_tray():
    xy = [-0.85, 0.45]
    p = part("housing", xy, 20, 0.134, -0.055, 0.00418, table_z=plan.surface_z(CFG, *xy) or 0.0)
    T_now = make_T(np.diag([1.0, -1.0, -1.0]), [-0.4, 0.0, 0.4])
    _, info = plan.franka_pick(p, CFG, VA, T_now, None)
    T = plan.franka_drop(info["nib_in_tcp_m"], info["axis_in_tcp"], 0.134, CFG)
    want = (CFG["assembly"].get("drop") or {}).get("pen_center_world")
    if want is None:
        assert T is None
        return
    pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], CFG)["present"]
    assert np.allclose(T[:3, :3], pres[:3, :3], atol=1e-9)            # same orientation as the hand-over
    nib = T[:3, :3] @ np.asarray(info["nib_in_tcp_m"]) + T[:3, 3]
    axis = T[:3, :3] @ np.asarray(info["axis_in_tcp"])
    assert np.allclose(nib - axis * 0.067, want, atol=1e-9)             # pen middle on the drop point


def test_line_twist_stays_on_line():
    from pen_ds_assemble.plan import line_twist
    start, goal = np.array([0.0, 0.0, 0.0]), np.array([-0.075, 0.0, 0.0])
    p = start.copy()
    worst = 0.0
    for _ in range(4000):                       # 40 s at 100 Hz, with a sideways disturbance every tick
        v, off = line_twist(p, start, goal, 0.005)
        assert np.linalg.norm(v) <= 0.005 + 1e-9
        p = p + 0.01 * v + np.array([0.0, 0.00002, -0.00001])
        worst = max(worst, off)
    assert np.linalg.norm(p - goal) < 0.002
    assert worst < 0.002


def test_push_line_goes_through_where_heal_is():
    from pen_ds_assemble.plan import push_line_through, push_steps_done
    d = np.array([-1.0, 0.0, 0.0])
    pre = np.eye(4)
    now = np.eye(4)
    now[:3, 3] = [-0.021, 0.0003, 0.0008]                  # 21 mm into the push, 0.8 mm high
    T = push_line_through(pre, now, d)
    assert np.allclose(T[:3, 3], [0.0, 0.0003, 0.0008])    # sideways only
    assert push_steps_done(T, now, d, [0.01 * i for i in range(1, 7)]) == 2
    now[2, 3] = 0.02                                       # far beside the line: not used
    assert np.allclose(push_line_through(pre, now, d), pre)


def test_push_ends_exactly_at_its_maximum():
    from pen_ds_assemble.plan import push_distances, push_steps_done
    ds = push_distances(0.01, 0.055)
    assert np.allclose(ds, [0.01, 0.02, 0.03, 0.04, 0.05, 0.055])
    assert np.allclose(push_distances(0.01, 0.06), [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    d, pre, now = np.array([-1.0, 0.0, 0.0]), np.eye(4), np.eye(4)
    for x, n in ((0.0, 0), (0.0505, 5), (0.0542, 6), (0.0592, 6)):
        now[0, 3] = -x
        assert push_steps_done(pre, now, d, ds) == n


def test_creep_moves_a_sticky_arm():
    """Small Franka jogs: the arm ignores commands below its break-away speed and follows the rest with a lag."""
    from pen_ds_assemble.plan import Creep, line_twist
    for jog in (0.0005, 0.001, 0.002, 0.005, 0.02):
        tol = min(0.0005, jog / 4.0)
        for sticky in (0.0015, 0.003, 0.005):
            for creep in (True, False):
                c, goal = Creep(), np.array([0.0, 0.0, jog])
                p, v_arm, t = np.zeros(3), np.zeros(3), 0.0
                while t < 20.0 and np.linalg.norm(goal - p) >= tol:
                    b = c.update(float(np.linalg.norm(goal - p)), t) if creep else 0.0
                    v, _ = line_twist(p, np.zeros(3), goal, 0.008, boost=b)
                    assert np.linalg.norm(v) <= 0.008 + 1e-9
                    v_arm = v_arm + (v - v_arm) * 0.01 / 0.12
                    if np.linalg.norm(v_arm) >= sticky:
                        p = p + 0.01 * v_arm
                    t += 0.01
                if creep:
                    assert t < 10.0, (jog, sticky)
                    for _ in range(30):                    # coasting after the stop command
                        v_arm = v_arm * (1 - 0.01 / 0.12)
                        p = p + 0.01 * v_arm
                    assert np.linalg.norm(goal - p) < 0.0008, (jog, sticky, p)
                elif jog <= 0.001:
                    assert t >= 20.0                       # the old behaviour: never gets there


def test_taught_handover_reproduces_taught_poses():
    from pen_ds_assemble.common import T_from_pos_quat
    cfg = load_config(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config",
                                   "pick_assemble.yaml"))
    tg = cfg["assembly"]["taught"]
    if not tg.get("enabled"):
        pytest.skip("no taught hand-over")
    Th = T_from_pos_quat(tg["heal_pre_world"]["xyz"], tg["heal_pre_world"]["quat_xyzw"])
    Tf = T_from_pos_quat(tg["franka_tcp_world"]["xyz"], tg["franka_tcp_world"]["quat_xyzw"])
    d = np.array(tg["push_dir_world"]) / np.linalg.norm(tg["push_dir_world"])
    # handover_shift_m: both arms' poses start that far toward HEAL (against d); the push end is unchanged by it
    shift = -d * float(tg.get("handover_shift_m", 0.0))
    Th = Th.copy()
    Th[:3, 3] += shift
    g = plan.heal_insert(tg["heal_open_end_in_ee_m"], tg["heal_axis_in_ee"], cfg)
    assert np.allclose(g["pre"], Th, atol=1e-6)
    assert np.allclose(g["push"][:3, :3], Th[:3, :3], atol=1e-9)              # straight: same orientation
    assert np.allclose(g["push"][:3, 3] - Th[:3, 3], d * tg["push_m"], atol=1e-9)
    pres = plan.franka_present(tg["franka_nib_in_tcp_m"], tg["franka_axis_in_tcp"], cfg)["present"]
    Tf = Tf.copy()
    Tf[2, 3] += float(tg.get("franka_present_dz_m", 0.0))
    Tf[:3, 3] += shift
    assert np.allclose(pres, Tf, atol=1e-6)
    # pen held 5 mm further toward the nose: Franka moves so the nib stays where it was taught
    nib2 = (np.array(tg["franka_nib_in_tcp_m"]) - [0.005, 0, 0]).tolist()
    pres2 = plan.franka_present(nib2, tg["franka_axis_in_tcp"], cfg)["present"]
    assert np.allclose(pres2[:3, :3] @ nib2 + pres2[:3, 3], Tf[:3, :3] @ tg["franka_nib_in_tcp_m"] + Tf[:3, 3],
                       atol=1e-9)
    # cap held the other way round in the fingers: HEAL turns 180 deg about z, open end lands on the same point
    o2 = (np.diag([-1.0, -1.0, 1.0]) @ np.array(tg["heal_open_end_in_ee_m"])).tolist()
    u2 = (-np.array(tg["heal_axis_in_ee"][:2])).tolist() + [tg["heal_axis_in_ee"][2]]
    g2 = plan.heal_insert(o2, u2, cfg)
    oe = Th[:3, :3] @ np.array(tg["heal_open_end_in_ee_m"]) + Th[:3, 3]
    assert np.allclose(g2["pre"][:3, :3] @ np.array(o2) + g2["pre"][:3, 3], oe, atol=1e-6)
    assert np.allclose(g2["pre"][:3, :3] @ np.array(u2), Th[:3, :3] @ np.array(tg["heal_axis_in_ee"]), atol=1e-6)


def test_paper_mask_splits_tray_from_touching_robot_link():
    """A white tray touched by a white robot link (one merged, non-rectangular blob) is still found."""
    import cv2
    pytest.importorskip("rclpy")                                       # vision_io needs a sourced ROS 2
    from pen_ds_assemble.vision_io import paper_mask
    img = np.full((480, 640, 3), 60, np.uint8)                       # grey board
    cv2.rectangle(img, (100, 80), (300, 340), (250, 250, 250), -1)   # white tray (200 x 260)
    cv2.ellipse(img, (360, 410), (110, 55), 30, 0, 360, (250, 250, 250), -1)   # white link touching its corner
    cv2.line(img, (150, 150), (220, 260), (20, 20, 20), 6)           # a pen in the tray
    pc = dict(v_min=200, s_max=40, min_area_px=3000, min_rect_fill=0.9, erode_px=0, split_max_px=30)
    m = paper_mask(img, pc)
    assert m[200, 200] == 1 and m[150, 150] == 1                     # tray (and the pen on it) kept
    assert m[430, 400] == 0                                          # robot link not
    pc["split_max_px"] = 0
    assert paper_mask(img, pc)[200, 200] == 0                        # old behaviour: the merged blob was dropped


# ---------------------------------------------------------------- Franka's long fingertip attachment
def att_cfg(touch=0.080, **gripper):
    import copy
    c = copy.deepcopy(CFG)
    c["franka"]["attachment"].update(enabled=True, touch_tcp_above_surface_m=touch)
    c["franka"]["gripper"].update(gripper)
    c["assembly"]["taught"]["enabled"] = True
    return c


def pen_at(xy, yaw):
    return part("housing", xy, yaw, 0.13412, -0.040, 0.00418, table_z=plan.surface_z(CFG, *xy))


T_DOWN = make_T(np.diag([1.0, -1.0, -1.0]), [-0.4, 0.0, 0.4])


def test_attachment_refuses_until_measured():
    c = att_cfg(touch=None)
    with pytest.raises(ValueError, match="touch_franka"):
        plan.require_attachment_measured(c)
    with pytest.raises(ValueError, match="touch_franka"):
        plan.franka_pick(pen_at([-0.9, 0.46], 125), c, VA, T_DOWN, None)
    plan.require_attachment_measured(CFG)                                 # old pads: nothing to measure


@pytest.mark.parametrize("yaw", [0, 37, 125, -150])
def test_attachment_seats_tail_in_pocket(yaw):
    c = att_cfg()
    a = c["franka"]["attachment"]
    p = pen_at([-0.9, 0.46], yaw)
    p["assembly_end_base_m"][2] += 0.006                                  # bad depth must not reach the hand-over
    a1 = np.radians(1.0)                                                  # detected normal 1 deg off
    p["grasp"]["R_base_grasp"] = (np.array([[1, 0, 0], [0, np.cos(a1), -np.sin(a1)], [0, np.sin(a1), np.cos(a1)]])
                                  @ np.asarray(p["grasp"]["R_base_grasp"])).tolist()
    goals, info = plan.franka_pick(p, c, VA, T_DOWN, None)
    G = goals["grasp"]
    assert np.allclose(G[:3, 2], [0, 0, -1], atol=1e-9)                   # the hand stays exactly vertical
    axis = np.asarray(p["R_base_part"])[:, 0]
    tail = np.asarray(p["center_base_m"]) - axis * 0.06706
    tail_x = (G[:3, :3].T @ (tail - G[:3, 3]))[0]
    assert abs(tail_x - (-a["wall_from_tcp_m"] + a["tail_gap_m"])) < 1e-9     # in front of the wall, not in it
    assert G[:3, 0] @ axis > 0.999                                       # nib leaves through the open side (+x)
    up = 0.0 if a.get("far_raise") is None else a["far_raise"][2] * np.interp(G[1, 3], a["far_raise"][:2], [0.0, 1.0])
    assert abs(G[2, 3] - plan.surface_z(c, *G[:2, 3]) - 0.080 - a["tip_clearance_m"] - up) < 1e-9     # touch-off + clearance
    assert np.allclose(info["nib_in_tcp_m"], [0.12712, 0.0, 0.0759], atol=1e-6)
    pres = plan.franka_present(info["nib_in_tcp_m"], info["axis_in_tcp"], c)["present"]
    old = plan.franka_present(c["assembly"]["taught"]["franka_nib_in_tcp_m"], [1, 0, 0], c)["present"]
    nib = pres[:3, :3] @ np.asarray(info["nib_in_tcp_m"]) + pres[:3, 3]
    nib_old = old[:3, :3] @ np.asarray(c["assembly"]["taught"]["franka_nib_in_tcp_m"]) + old[:3, 3]
    assert np.allclose(nib, nib_old, atol=1e-9)                          # same taught nib point


def test_attachment_refuses_pen_with_neighbour_under_jaws():
    p, near, far = pen_at([-0.9, 0.46], 90), pen_at([-0.86, 0.46], 90), pen_at([-0.82, 0.46], 90)
    for i, q in enumerate((p, near, far)):
        q["id"] = i
    c = att_cfg(open_width_m=0.08)
    assert plan.attachment_neighbour(p, [p, near, far], c, VA) is near     # 40 mm apart, jaws reach 51 mm
    assert plan.attachment_neighbour(p, [p, far], c, VA) is None           # 80 mm apart
    assert plan.attachment_neighbour(p, [p, near], att_cfg(open_width_m=0.040), VA) is None   # opened less
    blob = dict(label="unknown", id=9, center_base_m=[-0.875, 0.42, 0.31])          # no size, no axis
    assert plan.attachment_neighbour(p, [p, blob], c, VA) is blob


@pytest.mark.parametrize("yaw", [180, 150, -140])
def test_heal_attachment_holds_dome_and_points_open_end_out(yaw):
    import copy
    c = copy.deepcopy(CFG)
    c["heal"]["attachment"]["enabled"] = True
    a = c["heal"]["attachment"]
    p = part("cap", [-0.25, 0.38], yaw, 0.04151, -0.010, 0.00511, table_z=plan.surface_z(c, -0.25, 0.38))
    goals, info = plan.heal_pick(p, c, VA, make_T(t=[0.0, 0.368, 0.553]), None)
    G = goals["grasp"]
    axis = np.asarray(p["R_base_part"])[:, 0]
    dome = np.asarray(p["center_base_m"]) - axis * 0.020755
    assert abs((dome - G[:3, 3]) @ axis - (-a["wall_from_tcp_m"] + a["tail_gap_m"])) < 1e-9
    assert (G[:3, :3] @ np.asarray(a["open_side_in_ee"])) @ axis > 0.99       # open end out of the open side
    assert np.allclose(G[:3, 2], [0, 0, 1], atol=1e-9)
    assert abs(G[2, 3] - plan.surface_z(c, *G[:2, 3]) - c["heal"]["grasp"]["grasp_ee_above_surface_m"]) < 1e-4
    oe = G[:3, :3] @ np.asarray(info["open_end_in_ee_m"]) + G[:3, 3]
    assert np.allclose(oe[:2], np.asarray(p["assembly_end_base_m"])[:2], atol=1e-6)
    assert info["rotation_deg"] < 90


def test_heal_picks_deeper_only_in_the_far_half_of_the_tray():
    import copy
    flat = copy.deepcopy(CFG)
    flat["heal"]["grasp"]["far_half_deeper_m"] = 0.0
    mid, deeper = CFG["heal"]["grasp"]["far_half_from_y_m"], CFG["heal"]["grasp"]["far_half_deeper_m"]
    for y, dz in ((mid - 0.1, 0.0), (mid - 0.005, 0.0), (mid + 0.005, deeper), (mid + 0.1, deeper)):
        p = part("cap", [-0.22, y], 180, 0.04151, -0.010, 0.00511, table_z=plan.surface_z(CFG, -0.22, y))
        (g, i), (g0, i0) = (plan.heal_pick(p, c, VA, make_T(t=[0.0, 0.368, 0.553]), None) for c in (CFG, flat))
        for k in g:
            assert np.allclose(g0[k][:3, 3] - g[k][:3, 3], [0, 0, dz], atol=1e-9), (y, k)
        assert np.allclose(i["open_end_in_ee_m"], i0["open_end_in_ee_m"])        # the hand-over does not change


def test_push_resumes_where_heal_is():
    d, pre = np.array([-1.0, 0, 0]), np.eye(4)

    def at(mm, side=0.0):
        T = np.eye(4)
        T[:3, 3] = d * mm / 1000 + [0, side, 0]
        return T
    done = lambda T: plan.push_steps_done(pre, T, d, plan.push_distances(0.01, 0.05))
    assert [done(at(x)) for x in (-60, 0, 1, 9, 10, 14, 19.2, 30, 50, 70)] == [0, 0, 0, 1, 1, 1, 2, 3, 5, 5]
    assert done(at(20, side=0.02)) == 0          # not on the push line


def test_prompt_ignores_keys_typed_during_a_move():
    """In a real terminal: a key typed before the prompt is dropped, a stray symbol is asked again, letters abort."""
    import pty
    import sys
    import time
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ("import sys, time; sys.path.insert(0, %r)\n"
            "from pen_ds_assemble.common import ask_operator\n"
            "print('MOVING', flush=True); time.sleep(0.6)\n"
            "for i in range(4): print('GOT', repr(ask_operator('ASK%%d ' %% i)), flush=True)" % root)
    pid, fd = pty.fork()
    if pid == 0:
        os.execv(sys.executable, [sys.executable, "-c", code])
    buf = ""

    def until(t):
        nonlocal buf
        t0 = time.monotonic()
        while t not in buf:
            assert time.monotonic() - t0 < 20, buf
            buf += os.read(fd, 1024).decode()
        buf = buf.split(t, 1)[1]
        time.sleep(0.1)
    until("MOVING")
    os.write(fd, b"\n\\")                      # double Enter + the stray backslash, while the arm moves
    until("ASK0")
    os.write(fd, b"\n")
    until("GOT ''")                             # plain Enter = go, the old keys are gone
    until("ASK1")
    os.write(fd, b"\\\n")
    until("stray key ignored")
    until("ASK1")
    os.write(fd, b"\x1b[A\n")                   # arrow key
    until("stray key ignored")
    until("ASK1")
    os.write(fd, b"\n")
    until("GOT ''")
    until("ASK2")
    os.write(fd, b"s\n")
    until("GOT 's'")
    until("ASK3")
    os.write(fd, b"x\n")
    until("GOT 'x'")
    os.waitpid(pid, 0)


def test_open_heal_jaws_pass_over_a_near_cap_but_closed_ones_need_room():
    import copy
    c = copy.deepcopy(CFG)
    c["heal"]["attachment"]["enabled"] = True
    va = dict(true_dims=dict(cap=dict(length=41.0, outer_diameter=10.0)))

    def cap_at(i, y):
        return dict(label="cap", id=i, center_base_m=[-0.2, y, 0.32], R_base_part=np.eye(3).tolist(), width_mm=10.0,
                    length_mm=41.0)
    p, touching, near, far = cap_at(0, 0.40), cap_at(1, 0.425), cap_at(2, 0.45), cap_at(3, 0.48)
    parts = [p, touching, near, far]
    assert [q["id"] for q in plan.attachment_neighbours(p, parts, c, va)] == [1, 2]
    assert [q["id"] for q in plan.attachment_neighbours(p, parts, c, va, closed=True)] == [1]
