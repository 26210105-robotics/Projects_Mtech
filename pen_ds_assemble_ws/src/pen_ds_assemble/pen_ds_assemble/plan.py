"""Pure geometry (no ROS): from fused Vision_assembly parts (world = HEAL base frame) to robot goals.

Vision_assembly part frame (R_base_part): x along the part toward its ASSEMBLY end (housing: nose = nib end,
cap: open end), z = table normal (up), y = z x x. Grasp frame (grasp['R_base_grasp']): z = approach (down),
y = finger closing direction, x toward the assembly end; position on the part axis.

Franka goals are poses of fr3_hand_tcp (z out of the fingers, fingers close along y).
HEAL goals are poses of `end-effector` (+z up into the wrist, gripper along -z; fingertip ends tcp_offset_m
below its origin; fingers close along finger_axis_in_ee_deg in its x-y plane) - same convention as
heal_eye_in_hand/pen_grasp.py, whose geometry is reused here.
Every function returns goals in the WORLD frame; Calibration.to_franka() converts Franka goals.
"""
from __future__ import annotations

import numpy as np

from .common import T_from_pos_quat, make_T, rot_angle_deg, unit

Z = np.array([0.0, 0.0, 1.0])


def _rot_from_pairs(src_u, src_z, dst_u, dst_z):
    """Rotation R with R@src_u = dst_u and R@src_z = dst_z (u is made orthogonal to z first)."""
    def frame(u, z):
        z = unit(z)
        u = unit(np.asarray(u, float) - (np.asarray(u, float) @ z) * z)
        return np.c_[u, np.cross(z, u), z]
    return frame(dst_u, dst_z) @ frame(src_u, src_z).T


def _closest(cands, R_now):
    best = None
    for R in cands:
        a = rot_angle_deg(R_now.T @ R)
        if best is None or a < best[1]:
            best = (R, a)
    return best


def surface_under(part: dict, cfg_va: dict, table_z: float | None):
    """Height of what the part lies on: the higher of (part axis - true radius) and the fitted table plane."""
    td = cfg_va.get("true_dims", {}).get(part["label"], {})
    r = 0.5 * float(td.get("outer_diameter") or td.get("diameter") or part["width_mm"]) / 1000.0
    p = np.asarray(part["grasp"]["position_base_m"], float)
    s_part = p[2] - r
    if table_z is None:
        return s_part, r
    return max(s_part, float(table_z)), r


def surface_z(cfg: dict, x: float, y: float):
    """World z of the sheet the parts lie on at (x, y), from the measured plane `surface_world`
    (z = z0 + dz_dx*x + dz_dy*y); None if not configured."""
    sw = cfg.get("surface_world")
    if not sw or sw.get("z0") is None:
        return None
    return float(sw["z0"]) + float(sw.get("dz_dx", 0.0)) * x + float(sw.get("dz_dy", 0.0)) * y


# ============================================================================ Franka: long fingertip attachment
PICKS = {"housing": "franka", "cap": "heal"}      # which arm picks which part


def attachment(cfg: dict, arm: str = "franka"):
    """<arm>.attachment if it is mounted (enabled), else None."""
    a = cfg[arm].get("attachment") or {}
    return a if a.get("enabled") else None


def require_attachment_measured(cfg: dict):
    """The tips reach far below the old pads: without the touch-off there is no safe grasp height."""
    a = attachment(cfg)
    if a is not None and a.get("touch_tcp_above_surface_m") is None:
        raise ValueError("franka.attachment.touch_tcp_above_surface_m is not set: the attachment's tip height has "
                         "not been measured, so Franka must not pick. Lower the closed tips onto the empty sheet in "
                         "the pen tray, run 'pick_assemble touch_franka' and put the printed value in the config")


def attachment_grasp_point(part: dict, cfg: dict, cfg_va: dict):
    """(grasp point on the part axis = under the gripper centre, part length) that puts the part's rear end (pen tail /
    cap dome) tail_gap_m in front of the pocket's closed wall; its assembly end leaves through the open side."""
    a = attachment(cfg, PICKS[part["label"]])
    L = float(cfg_va.get("true_dims", {}).get(part["label"], {}).get("length") or part["length_mm"]) / 1000.0
    axis = unit(np.asarray(part["R_base_part"], float)[:, 0])
    tail = np.asarray(part["center_base_m"], float) - axis * 0.5 * L
    return tail + axis * (float(a["wall_from_tcp_m"]) - float(a["tail_gap_m"])), L


def attachment_jaw_span(cfg: dict, arm: str = "franka"):
    """(inner, outer) distance of an OPEN jaw from the part axis (outer: largest over gap_reduction_m)."""
    a = attachment(cfg, arm)
    w = float(cfg[arm]["gripper"]["open_width_m"])
    red = np.atleast_1d(np.asarray(a["gap_reduction_m"], float))
    return 0.5 * (w - red.max()), 0.5 * (w - red.min()) + float(a["jaw_thickness_m"])


def attachment_neighbour(part: dict, parts: list, cfg: dict, cfg_va: dict):
    """The first other part lying where the open jaws come down or sweep while closing, or None."""
    return (attachment_neighbours(part, parts, cfg, cfg_va) or [None])[0]


def attachment_neighbours(part: dict, parts: list, cfg: dict, cfg_va: dict, closed: bool = False):
    """All other parts under the open jaws or in their closing path; closed=True: only those where the jaws stand once
    they hold the part (attachment.open_jaws_pass_over: fingers on an arc, higher up while open)."""
    out = []
    arm = PICKS[part["label"]]
    a = attachment(cfg, arm)
    c, _ = attachment_grasp_point(part, cfg, cfg_va)
    u = unit(np.r_[np.asarray(part["R_base_part"], float)[:2, 0], 0.0])[:2]
    n = np.array([-u[1], u[0]])
    m = float(a["neighbour_margin_m"])
    half_w, half_a = 0.5 * float(a["jaw_width_m"]) + m, attachment_jaw_span(cfg, arm)[1] + m
    if closed:
        td = cfg_va.get("true_dims", {}).get(part["label"], {})
        half_a = (0.5 * float(td.get("outer_diameter") or td.get("diameter") or part["width_mm"]) / 1000.0
                  + float(a["jaw_thickness_m"]) + m)
    for q in parts:
        if q is part:
            continue
        qc = np.asarray(q["center_base_m"], float)[:2]
        if q["label"] == "unknown":         # unidentified blob: no size or axis, a 24 mm disc as in Vision_assembly
            r, pts = 0.012, qc[None, :]
        else:
            td = cfg_va.get("true_dims", {}).get(q["label"], {})
            r = 0.5 * float(td.get("outer_diameter") or td.get("diameter") or q["width_mm"]) / 1000.0
            L = float(td.get("length") or q["length_mm"]) / 1000.0
            qu = unit(np.asarray(q["R_base_part"], float)[:2, 0])
            pts = qc + np.linspace(-0.5 * L, 0.5 * L, max(int(L / 0.001), 2))[:, None] * qu     # its axis, every mm
        d = pts - c[:2]
        if np.any((np.abs(d @ u) <= half_w + r) & (np.abs(d @ n) <= half_a + r)):
            out.append(q)
    return out


# ============================================================================ Franka: pen body
def franka_pick(part: dict, cfg: dict, cfg_va: dict, T_world_tcp_now: np.ndarray, table_z: float | None):
    """Pen-body pick for Franka. Returns (goals{hover,pregrasp,grasp,lift}: world 4x4 of fr3_hand_tcp, info)."""
    fg = cfg["franka"]["grasp"]
    att = attachment(cfg)
    require_attachment_measured(cfg)
    g = part["grasp"]
    p = np.asarray(g["position_base_m"], float)
    if att is not None:         # tail in the pocket, not the detector's grasp point
        p, L = attachment_grasp_point(part, cfg, cfg_va)
    Rg = np.asarray(g["R_base_grasp"], float)
    if np.degrees(np.arccos(np.clip(-unit(Rg[:, 2])[2], -1, 1))) > 15:
        raise ValueError("grasp approach is not close to straight down: check the table plane / calibration")
    if att is not None:         # exactly vertical: 1 deg of noise in the detected normal moves the long tips ~1.5 mm
        x = unit(Rg[:, 0] * [1.0, 1.0, 0.0])
        Rg = np.c_[x, np.cross(-Z, x), -Z]
    flip = np.diag([-1.0, -1.0, 1.0])               # the two finger solutions: 180 deg about the approach
    side = str(cfg["franka"]["grasp"].get("nib_toward_tcp", "+x"))
    if side in ("+x", "-x"):    # fixed: the nib must stick out of this side of the hand (for the hand-over)
        axis_nib = unit(np.asarray(part["R_base_part"], float)[:, 0])
        want = 1.0 if side == "+x" else -1.0
        R = Rg if want * (Rg[:, 0] @ axis_nib) > 0 else Rg @ flip
        rot = rot_angle_deg(T_world_tcp_now[:3, :3].T @ R)
    else:                       # "any": least wrist turn
        R, rot = _closest([Rg, Rg @ flip], T_world_tcp_now[:3, :3])
    if surface_z(cfg, p[0], p[1]) is not None:     # local sheet height (table_z is the plane at the origin)
        table_z = surface_z(cfg, p[0], p[1])
    surface, radius = surface_under(part, cfg_va, table_z)
    if table_z is not None:     # the fitted sheet plane: the measured fingertip length is relative to it
        surface = float(table_z)
    # fingertip pads end fingertip_below_tcp_m under fr3_hand_tcp; keep them fingertip_clearance_m off the board
    z_tcp = surface + float(fg["fingertip_below_tcp_m"]) + float(fg["fingertip_clearance_m"])
    if fg.get("grasp_tcp_z_world_m") is not None:   # fixed grasp height: the camera plane wanders ~5 mm run to run
        z_tcp = float(fg["grasp_tcp_z_world_m"])
    elif fg.get("grasp_tcp_above_surface_m") is not None and surface_z(cfg, p[0], p[1]) is not None:
        # height above the measured sheet plane at this spot (follows the tilt, ignores the per-run plane noise)
        z_tcp = surface + float(fg["grasp_tcp_above_surface_m"])
    if att is not None:         # height measured by touching the sheet with the attachment's tips
        if surface_z(cfg, p[0], p[1]) is None:
            raise ValueError("franka.attachment needs surface_world")
        z_tcp = surface + float(att["touch_tcp_above_surface_m"]) + float(att["tip_clearance_m"])
        if att.get("far_raise") is not None:           # [y0, y1, m]: 0 up to y0, growing to m at y1 and beyond
            y0, y1, up = (float(v) for v in att["far_raise"])
            z_tcp += up * float(np.clip((p[1] - y0) / (y1 - y0), 0.0, 1.0))
    grasp = make_T(R, [p[0], p[1], z_tcp])
    goals = dict(
        hover=make_T(R, grasp[:3, 3] + Z * float(fg["hover_m"])),
        pregrasp=make_T(R, grasp[:3, 3] + Z * float(fg["pregrasp_m"])),
        grasp=grasp,
        lift=make_T(R, grasp[:3, 3] + Z * float(fg["lift_m"])),
    )
    nib = np.asarray(part["assembly_end_base_m"], float)          # housing nose = nib end
    axis = unit(np.asarray(part["R_base_part"], float)[:, 0])    # toward the nib
    info = dict(rotation_deg=rot, surface_z_m=surface, radius_m=radius,
                nib_in_tcp_m=(R.T @ (nib - grasp[:3, 3])).tolist(),   # where the nib tip sits in the hand
                axis_in_tcp=(R.T @ axis).tolist(),                    # pen axis (toward nib) in the hand
                nib_from_fingers_mm=float(np.linalg.norm(nib - grasp[:3, 3]) * 1000))
    if att is not None:
        # The groove centres the pen, so its place in the hand is known from the CAD and the touch-off: the camera's
        # noisy depth is not used. Pen axis = groove axis, groove_above_tip_m above the tips.
        s = 1.0 if (R.T @ axis)[0] > 0 else -1.0
        nib_x = L - (float(att["wall_from_tcp_m"]) - float(att["tail_gap_m"]))
        info.update(nib_in_tcp_m=[s * nib_x, 0.0, float(att["touch_tcp_above_surface_m"]) - float(att["groove_above_tip_m"])],
                    axis_in_tcp=[s, 0.0, 0.0], nib_from_fingers_mm=nib_x * 1000)
    return goals, info


def _taught(cfg):
    tg = (cfg.get("assembly") or {}).get("taught") or {}
    return tg if tg.get("enabled") else None


def _T_taught(d):
    return T_from_pos_quat(np.asarray(d["xyz"], float), np.asarray(d["quat_xyzw"], float))


def _Rz(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def heal_taught_insert(open_end_in_ee, axis_in_ee, cfg: dict):
    """Capping poses from the taught hand-over (assembly.taught): pre = the taught HEAL pose (cap ~5 mm in front
    of the nib), corrected for how this cap sits in the fingers - HEAL turned about its own z so the cap axis
    points as taught, and shifted so the cap's open end lands where it was taught. push = pre + push_m along
    push_dir_world (straight line, same orientation). approach / retreat / retreat_up are backed off along
    -push_dir_world (+ up), as in heal_insert."""
    a_cfg, tg = cfg["assembly"], cfg["assembly"]["taught"]
    Th = _T_taught(tg["heal_pre_world"])
    d = unit(np.asarray(tg["push_dir_world"], float))       # cap -> onto the pen
    o_ref = np.asarray(tg["heal_open_end_in_ee_m"], float)
    if tg.get("compensate_in_hand", True):
        u_ref, u_now = np.asarray(tg["heal_axis_in_ee"], float), np.asarray(axis_in_ee, float)
        ang = np.arctan2(u_ref[1], u_ref[0]) - np.arctan2(u_now[1], u_now[0])
        R = Th[:3, :3] @ _Rz(ang)
        o = np.asarray(open_end_in_ee, float)
    else:
        R, o = Th[:3, :3], o_ref
    # handover_shift_m: the whole hand-over (HEAL's pre and Franka's present) starts this far toward HEAL, against
    # push_dir_world, so HEAL can push that much further and still end where joint 3 allows (2026-12-16, user).
    open_end_world = Th[:3, :3] @ o_ref + Th[:3, 3] - d * float(tg.get("handover_shift_m", 0.0))
    pre = make_T(R, open_end_world - R @ o)
    push = make_T(R, pre[:3, 3] + d * float(tg["push_m"]))
    approach = make_T(R, pre[:3, 3] - d * float(a_cfg.get("approach_back_m", 0.05))
                      + Z * float(a_cfg.get("approach_up_m", 0.06)))
    retreat = make_T(R, push[:3, 3] - d * float(a_cfg["retreat_m"]))
    return dict(approach=approach, pre=pre, push=push, retreat=retreat,
                retreat_up=make_T(R, retreat[:3, 3] - d * float(a_cfg.get("retreat_up_back_m", 0.0))
                                  + Z * float(a_cfg.get("retreat_up_m", 0.08))))


def push_distances(step: float, max_m: float) -> list:
    """Distances from 'pre' of the push steps: every `step`, the last one ends exactly at max_m (55 mm in 10 mm
    steps: 10, 20, 30, 40, 50, 55)."""
    n = int(np.ceil(max_m / step - 1e-6))
    return [min(step * i, max_m) for i in range(1, n + 1)]


def push_steps_done(pre, T_now, d, dists, slack: float = 0.002, off_line: float = 0.005) -> int:
    """How many whole push steps HEAL has already made from 'pre' along d (a step counts from slack before its end).
    0 when HEAL is not on the push line (more than off_line beside it)."""
    v = np.asarray(T_now)[:3, 3] - np.asarray(pre)[:3, 3]
    along = float(v @ d)
    if np.linalg.norm(v - along * d) > off_line:
        return 0
    return sum(along + slack >= x for x in dists)


def push_line_through(pre, T_now, d, off_line: float = 0.005):
    """'pre' shifted sideways (not along d) onto the line HEAL is really on, so the push is parallel to d from where
    the cap was lined up by eye. Unchanged when HEAL is more than off_line beside the planned line."""
    v = np.asarray(T_now)[:3, 3] - np.asarray(pre)[:3, 3]
    side = v - float(v @ d) * d
    T = np.array(pre, float)
    if np.linalg.norm(side) <= off_line:
        T[:3, 3] += side
    return T


def franka_present(nib_in_tcp, axis_in_tcp, cfg: dict):
    """Pose of fr3_hand_tcp that puts the held pen's nib tip at assembly.nib_point_world, pen axis along
    assembly.nib_axis_world, fingers still vertical (tcp z down). Returns {present_high, present} (world)."""
    a_cfg = cfg["assembly"]
    tg = _taught(cfg)
    if tg is not None:                      # standard hand-over taught by hand
        Tt = _T_taught(tg["franka_tcp_world"])
        R = Tt[:3, :3]
        nib_world = Tt[:3, :3] @ np.asarray(tg["franka_nib_in_tcp_m"], float) + Tt[:3, 3]
        nib_now = np.asarray(nib_in_tcp if tg.get("compensate_in_hand", True) else tg["franka_nib_in_tcp_m"], float)
        t = nib_world - R @ nib_now + Z * float(tg.get("franka_present_dz_m", 0.0)) \
            - unit(np.asarray(tg["push_dir_world"], float)) * float(tg.get("handover_shift_m", 0.0))
        # HEAL is already waiting at 'pre' (cap ~5 mm in front of the nib): come in from BEHIND along the pen axis
        # (high, then down 4 cm behind, then a straight slide forward), not straight down beside HEAL's fingers.
        ax = unit(R @ np.asarray(tg["franka_axis_in_tcp"], float))
        back = float(tg.get("franka_slide_m", 0.04))
        high = float(tg.get("franka_present_high_m", 0.08))
        return dict(present_high=make_T(R, t - ax * back + Z * high), present_back=make_T(R, t - ax * back),
                    present=make_T(R, t))
    a = unit(np.asarray(a_cfg["nib_axis_world"], float))
    if abs(a @ Z) > 0.2:
        raise ValueError("assembly.nib_axis_world must be (nearly) horizontal")
    u = np.asarray(axis_in_tcp, float)
    R = _rot_from_pairs(u, [0, 0, 1], a, -Z)            # pen axis -> a, tcp z -> down
    nib_target = np.asarray(a_cfg["nib_point_world"], float)
    t = nib_target - R @ np.asarray(nib_in_tcp, float)
    present = make_T(R, t)
    return dict(present_high=make_T(R, t + Z * 0.08), present=present)


def franka_drop(nib_in_tcp, axis_in_tcp, pen_length_m: float, cfg: dict):
    """Pose of fr3_hand_tcp (world) that holds the capped pen, still in its present orientation, with the pen's
    MIDDLE at assembly.drop.pen_center_world (above the drop tray). None if no drop point is configured."""
    d = (cfg["assembly"].get("drop") or {})
    if d.get("pen_center_world") is None:
        return None
    R = franka_present(nib_in_tcp, axis_in_tcp, cfg)["present"][:3, :3]
    mid_in_tcp = np.asarray(nib_in_tcp, float) - unit(np.asarray(axis_in_tcp, float)) * 0.5 * pen_length_m
    return make_T(R, np.asarray(d["pen_center_world"], float) - R @ mid_in_tcp)


# ============================================================================ HEAL: cap
def heal_ee_rotation(R_grasp, finger_axis_deg, R_now):
    """-z_ee along the grasp approach, fingers across the part; of the two symmetric solutions the one closest
    to R_now (heal_eye_in_hand/pen_grasp.py ee_rotation_for_grasp)."""
    z = -unit(R_grasp[:, 2])
    a = np.radians(finger_axis_deg)
    cands = []
    for s in (1.0, -1.0):
        gy = s * np.asarray(R_grasp[:, 1], float)
        gy = unit(gy - (gy @ z) * z)
        x = np.cos(a) * gy - np.sin(a) * np.cross(z, gy)
        cands.append(np.c_[x, np.cross(z, x), z])
    return _closest(cands, R_now)


def heal_pick(part: dict, cfg: dict, cfg_va: dict, T_world_ee_now: np.ndarray, table_z: float | None):
    """Cap pick for HEAL. Returns (goals{hover,pregrasp,grasp,lift}: world 4x4 of end-effector, info)."""
    h = cfg["heal"]
    hg = h["grasp"]
    g = part["grasp"]
    att = attachment(cfg, "heal")
    p = np.asarray(g["position_base_m"], float)
    if att is not None:         # dome end in the pocket, not the detector's grasp point
        p, L = attachment_grasp_point(part, cfg, cfg_va)
    Rg = np.asarray(g["R_base_grasp"], float)
    tilt = float(np.degrees(np.arccos(np.clip(-unit(Rg[:, 2])[2], -1, 1))))
    if tilt > float(hg["max_tilt_deg"]):
        raise ValueError(f"grasp approach {tilt:.1f} deg from straight down")
    surface, radius = surface_under(part, cfg_va, None)
    dz_part = 0.0               # correction applied to the part's measured height
    if surface_z(cfg, p[0], p[1]) is not None:
        # Vision_assembly's table_height_m is the plane's height at the HEAL base ORIGIN, not under the cap
        # (the sheets read ~3 cm/m higher toward +y): use the measured sheet plane at the cap instead.
        table_z = surface_z(cfg, p[0], p[1])
    if table_z is not None:
        # A small cap is only a few px wide: its own depth is noisy (seen +15 mm). The sheet plane is fitted
        # over thousands of px, so trust it: the cap lies on it with its axis one radius above.
        diff = surface - float(table_z)
        if abs(diff) > float(hg["max_table_mismatch_m"]):
            print(f"   note: cap depth puts its underside {diff*1000:+.0f} mm off the sheet plane - using the plane")
        dz_part = float(table_z) - surface
        surface = float(table_z)
        p = p + Z * dz_part
    if att is not None:         # hand vertical; of the two finger solutions the one whose OPEN side faces the open end
        x = unit(Rg[:, 0] * [1.0, 1.0, 0.0])
        Rg = np.c_[x, np.cross(-Z, x), -Z]
        R, rot = heal_ee_rotation(Rg, h["finger_axis_in_ee_deg"], T_world_ee_now[:3, :3])
        if (R @ np.asarray(att["open_side_in_ee"], float)) @ np.asarray(part["R_base_part"], float)[:, 0] < 0:
            R = R @ np.diag([-1.0, -1.0, 1.0])
            rot = rot_angle_deg(T_world_ee_now[:3, :3].T @ R)
    else:
        R, rot = heal_ee_rotation(Rg, h["finger_axis_in_ee_deg"], T_world_ee_now[:3, :3])
    up = R[:, 2]
    tcp = float(h["tcp_offset_m"])
    c_ee = np.array(list(h.get("tcp_xy_correction_ee_m") or [0, 0])[:2] + [0.0])
    shift = -R @ c_ee

    def ee_at(hgt):
        tip = p + (surface + hgt - p[2]) / up[2] * up
        return make_T(R, tip + tcp * up + shift)

    goals = dict(hover=ee_at(float(hg["hover_m"])), pregrasp=ee_at(float(hg["pregrasp_m"])),
                 grasp=ee_at(float(hg["tip_clearance_m"])))
    goals["lift"] = make_T(R, goals["grasp"][:3, 3] + Z * float(hg["lift_m"]))
    # hover / lift also step this far horizontally toward the HEAL base: the raised trays are near the edge of
    # HEAL's reach and a straight-up 10 cm is not always reachable (2026-12-15). pregrasp->grasp stays vertical.
    to_base = -np.array([p[0], p[1], 0.0])
    to_base = to_base / max(np.linalg.norm(to_base), 1e-9)
    for k, key in (("hover", "hover_toward_base_m"), ("lift", "lift_toward_base_m")):
        goals[k] = goals[k].copy()
        goals[k][:3, 3] += to_base * float(hg.get(key, 0.0))
    z_fixed = None
    if hg.get("grasp_ee_z_world_m") is not None:    # fixed grasp height: shift all four, keeping their spacing
        z_fixed = float(hg["grasp_ee_z_world_m"])
    elif hg.get("grasp_ee_above_surface_m") is not None and surface_z(cfg, p[0], p[1]) is not None:
        z_fixed = surface_z(cfg, p[0], p[1]) + float(hg["grasp_ee_above_surface_m"])
    if z_fixed is not None:
        dz = z_fixed - goals["grasp"][2, 3]
        for k in goals:
            goals[k] = goals[k].copy()
            goals[k][2, 3] += dz
    open_end = np.asarray(part["assembly_end_base_m"], float) + Z * dz_part
    axis = np.asarray(part["R_base_part"], float)[:, 0]
    axis = unit(axis - (axis @ Z) * Z)                            # lying on the sheet: horizontal, toward open end
    Ge = goals["grasp"]
    info = dict(rotation_deg=rot, surface_z_m=surface, radius_m=radius,
                open_end_in_ee_m=(R.T @ (open_end - Ge[:3, 3])).tolist(),
                axis_in_ee=(R.T @ axis).tolist())
    if att is not None:         # the pocket sets how far the open end sticks out: no camera noise in it
        out = L - (float(att["wall_from_tcp_m"]) - float(att["tail_gap_m"]))
        end = p + axis * out
        info["open_end_in_ee_m"] = (R.T @ (np.array([end[0], end[1], surface + radius]) - Ge[:3, 3])).tolist()
    # Far half of the cap tray: the sheet is really a little lower than the fitted plane says, so the whole pick goes
    # down. After `info` on purpose: the cap then sits in the jaws as one from the near half, same hand-over.
    if hg.get("far_half_from_y_m") is not None and p[1] > float(hg["far_half_from_y_m"]):
        deeper = float(hg.get("far_half_deeper_m", 0.0))
        goals = {k: make_T(T[:3, :3], T[:3, 3] - Z * deeper) for k, T in goals.items()}
        info["deeper_m"] = deeper
    return goals, info


def heal_insert(open_end_in_ee, axis_in_ee, cfg: dict):
    """End-effector poses (world) for capping the presented pen:
    approach (above and in front), pre (open end standoff_m in front of the nib, coaxial),
    push (open end cap_push_depth_m past the nib tip), retreat (backed off along the nib axis), retreat_up.
    With assembly.taught enabled: the taught hand-over instead (heal_taught_insert)."""
    if _taught(cfg) is not None:
        return heal_taught_insert(open_end_in_ee, axis_in_ee, cfg)
    a_cfg = cfg["assembly"]
    a = unit(np.asarray(a_cfg["nib_axis_world"], float))
    nib = np.asarray(a_cfg["nib_point_world"], float)
    R = _rot_from_pairs(np.asarray(axis_in_ee, float), [0, 0, 1], -a, Z)   # cap opening faces the nib, z_ee up
    o = np.asarray(open_end_in_ee, float)

    def ee_for_open_end(pt):
        return make_T(R, pt - R @ o)

    sd = float(a_cfg["standoff_m"])
    pre = ee_for_open_end(nib + a * sd)
    approach = make_T(R, pre[:3, 3] + a * float(a_cfg.get("approach_back_m", 0.05))
                      + Z * float(a_cfg.get("approach_up_m", 0.06)))
    push = ee_for_open_end(nib - a * float(a_cfg["cap_push_depth_m"]))
    retreat = make_T(R, push[:3, 3] + a * float(a_cfg["retreat_m"]))
    goals = dict(approach=approach, pre=pre, push=push, retreat=retreat,
                 retreat_up=make_T(R, retreat[:3, 3] + a * float(a_cfg.get("retreat_up_back_m", 0.0))
                                   + Z * float(a_cfg.get("retreat_up_m", 0.08))))
    off = np.asarray(a_cfg.get("heal_insert_offset_world_m") or [0, 0, 0], float)   # measured misalignment fix
    for k in goals:
        goals[k][:3, 3] += off
    return goals


# ============================================================================ transit
def transit(T_from, T_to, z_min):
    """Waypoints that keep a move above z_min (goal-link world z): straight up from T_from (its own orientation),
    across at z_min to above T_to (T_to's orientation), then the caller moves down to T_to. Only the points that
    are needed: none if both ends are already at/above z_min. Returns [(name, T)]."""
    out = []
    if z_min is None:
        return out
    z_min = float(z_min)
    if T_from[2, 3] < z_min - 1e-4:
        up = T_from.copy()
        up[2, 3] = z_min
        out.append(("transit_up", up))
    if T_to[2, 3] < z_min - 1e-4:
        over = T_to.copy()
        over[2, 3] = z_min
        out.append(("transit_over", over))
    return out


def line_twist(p, start, goal, lin, k_perp=4.0, k_along=1.0, boost=0.0):
    """Linear velocity that keeps the tip ON the straight line start -> goal: a pull back onto the line
    (k_perp * sideways error, 1/s) first, the rest of the speed budget along it (slowing over the last
    lin/k_along metres; boost m/s is added along it, see Creep). Returns (v[3], sideways error m)."""
    p, start, goal = (np.asarray(x, float) for x in (p, start, goal))
    d = goal - start
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        v = k_along * (goal - p)
        n = float(np.linalg.norm(v))
        return (v if n <= lin else v * lin / n), float(np.linalg.norm(goal - p))
    u = d / L
    s = float((p - start) @ u)
    e = start + min(max(s, 0.0), L) * u - p
    v_perp = k_perp * e
    n = float(np.linalg.norm(v_perp))
    if n > lin:
        v_perp *= lin / n
        n = lin
    budget = float(np.sqrt(max(lin * lin - n * n, 0.0)))
    v_al = float(np.clip(k_along * (L - s) + boost * np.sign(L - s), -budget, budget))
    return v_perp + v_al * u, float(np.linalg.norm(e))


class Creep:
    """Extra speed for small jogs. line_twist asks for 1 mm/s when 1 mm is left; Franka's joints do not start to
    move that slowly (2026-12-24: 1 mm jogs hung at 0.0013 rad/s). While the tip gets no closer the extra speed
    grows by `rate` (m/s per s) up to v_max; while it does get closer the extra speed is held."""

    def __init__(self, rate=0.002, v_max=0.008, window_s=0.2, progress_m=0.0001):
        self.rate, self.v_max, self.window_s, self.progress_m = rate, v_max, window_s, progress_m
        self.boost, self._t, self._win = 0.0, None, None

    def update(self, dist, t):
        if self._t is None:
            self._t, self._win = t, (t, dist)
        elif t - self._win[0] >= self.window_s:
            if self._win[1] - dist < self.progress_m:
                self.boost = min(self.boost + self.rate * (t - self._win[0]), self.v_max)
            self._win = (t, dist)
        self._t = t
        return self.boost


# ============================================================================ checks
def check_reach(goals: dict, T_world_base: np.ndarray, max_reach_m: float, name: str):
    base = T_world_base[:3, 3]
    for k, T in goals.items():
        d = float(np.linalg.norm(T[:3, 3] - base))
        if d > max_reach_m:
            raise ValueError(f"{name} goal '{k}' is {d:.3f} m from the base (limit {max_reach_m} m)")


def check_above(goals: dict, z_min: float, offset_down: float, name: str):
    """Fingertips (offset_down below the goal origin along world -z for HEAL; 0 for Franka tcp) above z_min."""
    for k, T in goals.items():
        tip_z = T[2, 3] - offset_down * T[2, 2]
        if tip_z < z_min:
            raise ValueError(f"{name} goal '{k}': fingertips at z {tip_z:.4f} m, below the limit {z_min:.4f} m")
