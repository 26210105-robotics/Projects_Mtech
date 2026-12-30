"""Obstacles measured with the depth camera (obstacles.py), with made-up pictures."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("PyKDL")
from pen_ds_assemble import obstacles, watch  # noqa: E402
from pen_ds_assemble.common import Calibration, load_config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "..", "..", "curobo_server", "robots")
K = np.array([[646.9, 0, 643.5], [0, 645.7, 374.9], [0, 0, 1.0]])
T = np.array(json.load(open(os.path.join(HERE, "layout.json")))["T_world_cam"])
CFG = load_config()
CAL = Calibration(CFG)
HOME = {w: CFG[w]["home_joints"] for w in ("franka", "heal")}


def picture(boxes=(), q=HOME, seed=0, dark=()):
    """Depth of a table at 0.30, a tray rim at 0.395, both arms, and boxes (x0, x1, y0, y1, top). dark: box numbers whose side
    faces give no depth."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:360, 0:640] * 2
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ T[:3, :3].T
    o, t, hide = T[:3, 3], (0.30 - T[2, 3]) / r[..., 2], np.zeros(u.shape, bool)
    walls = [(-1.0, -0.99, .28, .66, .395), (-.41, -.40, .33, .72, .395), (-.08, -.07, .33, .72, .395)]
    for n, (x0, x1, y0, y1, z) in enumerate([*boxes, *walls]):
        a, b = (np.array([x0, y0, 0.30]) - o) / r, (np.array([x1, y1, z]) - o) / r
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        near, side = lo.max(-1), lo.argmax(-1) != 2
        hit = (near < hi.min(-1)) & (near < t)
        t = np.where(hit, near, t)
        hide = np.where(hit, side & (n in dark), hide)
    S = np.vstack([watch.Shape(MODELS, "franka", CAL.franka_base_in_world(), 0.05).spheres(q["franka"]),
                   watch.Shape(MODELS, "heal", np.eye(4), 0.05).spheres(q["heal"])])
    for x, y, z, rad in S[:, :4]:
        c = o - [x, y, z]
        A, B, C = (r * r).sum(-1), r @ c, c @ c - rad * rad
        D = B * B - A * C
        s = np.where(D > 0, (-B - np.sqrt(np.maximum(D, 0))) / A, 9.0)
        hit = (s > 0.1) & (s < t)
        t, hide = np.where(hit, s, t), hide & ~hit
    d = np.where(hide, 0.0, t + rng.normal(0, 0.004, t.shape))
    return np.kron(d, np.ones((2, 2))), S


def look(*a, **k):
    d, S = picture(*a, **k)
    return obstacles.find(d, K, T, S, obstacles.params({}))[0]


def corners(b):
    a = np.radians(b["rpy_deg"][2])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    C = np.array([[x, y] for x in (-.5, .5) for y in (-.5, .5)]) * b["size"][:2] @ R.T + b["xyz"][:2]
    return C.min(0), C.max(0), b["xyz"][2] + b["size"][2] / 2


def test_an_empty_table_has_no_obstacles_wherever_the_arms_are():
    rng = np.random.default_rng(1)
    for i in range(12):
        q = {w: np.asarray(HOME[w]) + rng.uniform(-0.5, 0.5, len(HOME[w])) * (i > 0) for w in HOME}
        assert look(q=q, seed=i) == []


@pytest.mark.parametrize("dark", [(), (0,)])
@pytest.mark.parametrize("box", [(-.66, -.56, .47, .55, .66), (-.55, -.47, .47, .55, .50), (-.80, -.70, .40, .52, .72)])
def test_a_box_is_enclosed_and_not_made_much_larger(box, dark):
    seen = look([box], dark=dark)
    assert len(seen) == 1
    lo, hi, top = corners(seen[0])
    x0, x1, y0, y1, z = box
    assert lo[0] <= x0 + .004 and lo[1] <= y0 + .004 and hi[0] >= x1 - .004 and hi[1] >= y1 - .004 and top >= z
    assert lo[0] > x0 - .05 and lo[1] > y0 - .05 and hi[0] < x1 + .05 and hi[1] < y1 + .05 and top < z + .03


def test_two_boxes_and_one_that_leaves_the_picture():
    seen = look([(-.66, -.56, .60, 1.2, .66), (-.25, -.15, .30, .40, .55)])
    assert len(seen) == 2
    far = max(seen, key=lambda b: b["xyz"][1])
    assert corners(far)[1][1] >= 0.89


def test_what_is_as_low_as_a_tray_is_left_out():
    assert look([(-.60, -.50, .50, .60, .39)]) == []
