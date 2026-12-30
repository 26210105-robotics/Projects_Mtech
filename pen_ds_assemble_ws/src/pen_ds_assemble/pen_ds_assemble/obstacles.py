"""Things that stand in the work area, measured with the overhead depth camera before a run ('fast'), as boxes for detour.py.

What sticks out higher than min_z_m, is not an arm (its shape at the measured joint angles) and is large enough becomes an
upright box from the table to its top, margin_m larger all round. Something that reaches over the edge of the picture is
continued to the edge of the area. A side of it that gives no depth (black, or seen at a flat angle) is taken from where it
meets the table.

NOT seen: lower than min_z_m (the arms carry their parts above that; trays are up to 0.40), hidden below or closer than
arm_margin_m to an arm, and black or shiny things of which not even the top gives depth. Without --look nothing is looked for
again during the run: what moves then is the business of 'fast --watch' (watch.py).

TWO CAMERAS ('fast --look'): Scene keeps what was found and looks again before every pick, with both arms standing still.
cam1 (overhead) finds things as above. cam2 (from the side, cam2.py) adds what cam1 cannot see: sides, and what an arm hides
from above. A point of cam2 counts only where cam1 does not look straight through it. What was found before stays known while
an arm hides it, and is forgotten when a camera looks through the place where it was."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .watch import Finder

DEFAULTS = dict(enabled=True, min_z_m=0.43, table_z_m=0.30, margin_m=0.010, arm_margin_m=0.05, min_area_px=60,
                # two cameras: through_m, through2_m: this much further away behind a point = the camera looks through it
                arm_margin2_m=0.07, min_z2_m=0.45, max_z2_m=1.0, far2_m=2.3, min_area2_px=80, join_m=0.04, through_m=0.04,
                through2_m=0.08, area=dict(x=[-1.15, 0.20], y=[0.05, 0.90]), max_boxes=12)


def params(cfg) -> dict:
    return dict(DEFAULTS, **(cfg.get("camera_obstacles") or {}))


def _table_xy(T, K, uv, z):
    """Where the rays of these pixels meet the height z."""
    r = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ T[:3, :3].T
    return (T[:3, 3] + r * ((z - T[2, 3]) / r[:, 2])[:, None])[:, :2]


def _in(X, a):
    return (X[..., 0] > a["x"][0]) & (X[..., 0] < a["x"][1]) & (X[..., 1] > a["y"][0]) & (X[..., 1] < a["y"][1])


def _ignored(X, p):
    """Points over a spot that the operator says is not an obstacle (camera_obstacles.ignore): nothing there is avoided."""
    out = np.zeros(X.shape[:-1], bool)
    for a in p.get("ignore") or []:
        out |= _in(X, a)
    return out


def _things(f, X, d, arm, p):
    """What sticks out: [(measured points (n, 3), other points of its outline (m, 2))] and the mask of all of it."""
    a = p["area"]
    inside = _in(X, a) & ~_ignored(X, p)
    m = ((d > 0) & inside & ~arm & (X[..., 2] > float(p["min_z_m"]))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))                       # single wrong pixels
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((7, 7), np.uint8)), connectivity=8)
    h, w = d.shape
    eye, zt, out = f.T[:3, 3][:2], float(p["table_z_m"]), []
    dark = ((d == 0) & ~arm).astype(np.uint8)
    for i in range(1, n):
        me = (lab == i) & (m > 0)
        if me.sum() < int(p["min_area_px"]):
            continue
        P, F = X[me][:, :2], [np.zeros((0, 2))]
        # sides without depth, on the side of the camera: down to where they meet the table
        near = cv2.dilate(me.astype(np.uint8), np.ones((3, 3), np.uint8))
        grow = near
        for _ in range(40):
            new = cv2.dilate(grow, np.ones((3, 3), np.uint8)) & (dark | near)
            if (new == grow).all():
                break
            grow = new
        v, u = np.nonzero(grow & dark & ~near)
        if len(u):
            B = _table_xy(f.T, f.K, np.c_[u, v].astype(float), zt)
            gap, k = cKDTree(P).query(B)
            keep = (gap < 0.10) & (np.linalg.norm(B - eye, axis=1) < np.linalg.norm(P[k] - eye, axis=1))
            F.append(B[keep])
        v, u = np.nonzero(me)
        for hit, ax, end in ((v.min() < 6, 1, a["y"][1]), (v.max() > h - 7, 1, a["y"][0]),
                             (u.min() < 6, 0, a["x"][0]), (u.max() > w - 7, 0, a["x"][1])):
            if hit:                                                   # goes on outside the picture
                E = np.vstack([P, *F])
                E[:, ax] = end
                F.append(E)
        out.append((X[me].astype(float), np.vstack(F)))
    return out, m


def _box(P, F, p, name):
    """Upright box around the points, and its corners [bottom, top]."""
    top, zt, g = float(np.percentile(P[:, 2], 98)), float(p["table_z_m"]), float(p["margin_m"])
    (cx, cy), (sx, sy), ang = cv2.minAreaRect((np.vstack([P[:, :2], F]) * 1000).astype(np.float32))
    size = [sx / 1000 + 2 * g, sy / 1000 + 2 * g, top + g - zt]
    b = dict(name=name, size=[round(float(s), 3) for s in size],
             xyz=[round(cx / 1000, 3), round(cy / 1000, 3), round(zt + size[2] / 2, 3)], rpy_deg=[0, 0, round(ang, 1)])
    C = np.array(cv2.boxPoints(((cx, cy), (sx + 2000 * g, sy + 2000 * g), ang))) / 1000
    return b, [np.c_[C, np.full(4, z)] for z in (zt, top + g)]


def _picture(f, X, d, arm, m, p):
    pic = np.dstack([np.clip((X[..., 2] - 0.25) / 0.6 * 255, 0, 255).astype(np.uint8) * (d > 0)] * 3)
    pic[arm] = pic[arm] // 2 + np.array([90, 40, 0], np.uint8)
    pic[m > 0] = (0, 140, 255)
    for a in p.get("ignore") or []:                                       # grey frame: left out on purpose
        (x0, x1), (y0, y1) = a["x"], a["y"]
        _draw(f, pic, [np.array([[x0, y0, 0.3], [x1, y0, 0.3], [x1, y1, 0.3], [x0, y1, 0.3]])], ((160, 160, 160),))
    return pic


def _draw(f, pic, rings, colours=((0, 255, 255), (0, 0, 255))):
    for C, colour in zip(rings, colours):
        q = C @ f.Tc[:3, :3].T + f.Tc[:3, 3]
        if (q[:, 2] < 0.05).any():
            continue
        uv = np.c_[f.K[0, 0] * q[:, 0] / q[:, 2] + f.K[0, 2], f.K[1, 1] * q[:, 1] / q[:, 2] + f.K[1, 2]]
        cv2.polylines(pic, [np.round(np.clip(uv, -5000, 5000)).astype(np.int32)], True, colour, 1)


def find(depth, K, T_world_cam, spheres, p):
    """Boxes [dict(name, size, xyz, rpy_deg)] (world) and a picture. depth: m, median of several frames. spheres: both arms
    (watch.Shape, margin included)."""
    f = Finder(p, K, T_world_cam)
    d = f._half(depth)
    X = f._heights(d)
    arm = f.arm_mask(X, spheres) > 0
    things, m = _things(f, X, d, arm, p)
    pic, out = _picture(f, X, d, arm, m, p), []
    for P, F in things:
        b, rings = _box(P, F, p, f"seen {len(out) + 1}")
        out.append(b)
        _draw(f, pic, rings)
    if len(out) > int(p["max_boxes"]):
        raise RuntimeError(f"{len(out)} obstacles seen: the depth picture is not usable (look at obstacles.png)")
    return out, pic


class View:
    """One depth picture of one camera with the arms marked."""

    def __init__(self, p, depth, K, T, spheres):
        self.f = Finder(p, K, T)
        self.d = self.f._half(depth)
        self.X = self.f._heights(self.d)
        self.arm = self.f.arm_mask(self.X, spheres) > 0

    def through(self, P, by):
        """True where this camera looks through the point: it measured something clearly further away in that direction."""
        q = P @ self.f.Tc[:3, :3].T + self.f.Tc[:3, 3]
        z, K, (h, w) = np.maximum(q[:, 2], 1e-3), self.f.K, self.d.shape
        u, v = np.round(K[0, 0] * q[:, 0] / z + K[0, 2]).astype(int), np.round(K[1, 1] * q[:, 1] / z + K[1, 2]).astype(int)
        ok = (q[:, 2] > 0.1) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        out = np.zeros(len(P), bool)
        d = self.d[v[ok], u[ok]]
        out[ok] = (d > 0) & (d > z[ok] + by) & ~self.arm[v[ok], u[ok]]
        return out


class Scene:
    """What stands there, over several looks. See the top of this file."""

    def __init__(self, p):
        self.p, self.things = p, []                                       # [[points, outline points]]

    def look(self, one, two=None):
        """one, two: View of cam1 / cam2 (None: not used). Returns (boxes, picture 1, picture 2 or None)."""
        p = self.p
        found, m1 = _things(one.f, one.X, one.d, one.arm, p)
        new, m2 = [list(x) for x in found], None
        if two is not None:
            C, m2 = self._second(one, two)
            for P in self._groups(C):
                self._add(new, P, np.zeros((0, 2)), float(p["join_m"]))
        for P, F in self.things:                                          # known from before
            gone = one.through(P, float(p["through_m"]))
            if two is not None:
                gone |= two.through(P, float(p["through2_m"]))
            if (~gone).sum() < max(0.4 * len(P), 10):
                continue
            P = P[~gone]
            if len(P) > 1500:
                P = P[np.random.default_rng(0).choice(len(P), 1500, replace=False)]
            self._add(new, P, F, float(p["join_m"]))
        self.things = new
        pics, boxes = [_picture(v.f, v.X, v.d, v.arm, m, p) for v, m in ((one, m1), (two, m2)) if v is not None], []
        for P, F in new:
            b, rings = _box(P, F, p, f"seen {len(boxes) + 1}")
            boxes.append(b)
            for v, pic in zip((one, two), pics):
                _draw(v.f, pic, rings)
        if len(boxes) > int(p["max_boxes"]):
            raise RuntimeError(f"{len(boxes)} obstacles seen: the depth pictures are not usable (look at the obstacles pictures)")
        return boxes, pics[0], pics[1] if two is not None else None

    def _second(self, one, two):
        """Points of cam2 that stick out and that cam1 does not contradict."""
        p, X, d, a = self.p, two.X, two.d, self.p["area"]
        inside = _in(X, a) & ~_ignored(X, p)
        m = (d > 0) & (d < float(p["far2_m"])) & inside & ~two.arm & (X[..., 2] > float(p["min_z2_m"]))
        m &= X[..., 2] < float(p["max_z2_m"])
        step = cv2.morphologyEx(d, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0.03 * np.maximum(d, 1.0)
        m = cv2.morphologyEx((m & ~step).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        v, u = np.nonzero(m)
        C = X[v, u].astype(float)
        bad = one.through(C, float(p["through_m"])) if len(C) else np.zeros(0, bool)
        m[v[bad], u[bad]] = False
        return C[~bad], m.astype(np.uint8)

    def _groups(self, C):
        """Points -> groups that hang together seen from above, small ones left out."""
        if len(C) < int(self.p["min_area2_px"]):
            return []
        lo = C[:, :2].min(0)
        ij = np.floor((C[:, :2] - lo) / 0.01).astype(int) + 4
        g = np.zeros(ij.max(0) + 5, np.uint8)
        g[ij[:, 0], ij[:, 1]] = 1
        n, lab = cv2.connectedComponents(cv2.dilate(g, np.ones((5, 5), np.uint8)), connectivity=8)
        of = lab[ij[:, 0], ij[:, 1]]
        return [C[of == k] for k in range(1, n) if (of == k).sum() >= int(self.p["min_area2_px"])]

    @staticmethod
    def _add(things, P, F, join):
        """Puts points to the thing they belong to (or that they connect), or makes a new one of them."""
        t = cKDTree(P[:, :2])
        mine = [k for k, (Q, G) in enumerate(things) if t.query(Q[:, :2])[0].min() < join]
        A, B = [P], [F]
        for k in mine:
            A.append(things[k][0])
            B.append(things[k][1])
        for k in reversed(mine):
            things.pop(k)
        things.append([np.vstack(A), np.vstack(B)])


def covered(boxes, things, by=0.004, part=0.97) -> bool:
    """Does what is measured now still lie in these boxes (by: this much outside is noise)? Paths planned around the boxes then
    still keep their distance to it."""
    for P, _ in things:
        ok = np.zeros(len(P), bool)
        for o in boxes:
            t = np.radians(o["rpy_deg"][2])
            d = (P[:, :2] - o["xyz"][:2]) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            ok |= (np.abs(d) <= np.array(o["size"][:2]) / 2 + by).all(1) & (P[:, 2] <= o["xyz"][2] + o["size"][2] / 2 + by)
        if ok.mean() < part:
            return False
    return True


def middles(things):
    return np.array([P[:, :2].mean(0) for P, _ in things]).reshape(-1, 2)


def moved(a, b, by=0.007) -> bool:
    """Has the middle of a thing moved? a, b: middles() of two looks. The middle of many points hardly feels the noise, so
    this notices a much smaller push than the outline does."""
    if len(a) != len(b):
        return True
    return len(a) > 0 and max(np.linalg.norm(b - m, axis=1).min() for m in a) > by


def same(a, b, by=0.05) -> bool:
    """Do two looks show the same boxes, roughly? by (m): how far their sides may differ (a round pile gets a box that is turned
    this way or that). Together with covered()."""
    def sides(o):
        t, (sx, sy, sz) = np.radians(o["rpy_deg"][2]), o["size"]
        hx, hy = (abs(sx * np.cos(t)) + abs(sy * np.sin(t))) / 2, (abs(sx * np.sin(t)) + abs(sy * np.cos(t))) / 2
        x, y, z = o["xyz"]
        return np.array([x - hx, x + hx, y - hy, y + hy, z + sz / 2])
    if len(a) != len(b):
        return False
    left = [sides(o) for o in b]
    for o in a:
        d = [np.abs(sides(o) - s).max() for s in left]
        if min(d) > by:
            return False
        left.pop(int(np.argmin(d)))
    return True


def arms(cfg, calib, joints, margin):
    from .watch import Shape, params as wparams
    folder = wparams(cfg)["models"]
    return np.vstack([Shape(folder, "franka", calib.franka_base_in_world(), margin).spheres(joints["franka"]),
                      Shape(folder, "heal", np.eye(4), margin).spheres(joints["heal"])])


def look(cfg, calib, depth, K, T_lo, joints):
    """find() for a run. joints: dict(franka=, heal=) measured now. Returns (boxes, picture)."""
    p = params(cfg)
    S = arms(cfg, calib, joints, float(p["arm_margin_m"]))
    return find(depth, K, calib.T_heal_camlink @ T_lo, S, p)
