"""The second camera (cam2, looks at the table from the side): its pose in the world, and the fit that finds it.

The pose is kept in camera2.pose_file (written by tools/tune_cam2.py). It starts from camera2.T_world_cam, which is
cam2_to_franka.yml on the Franka base that this program uses; the fit then moves it until what cam2 sees lies on what is
known: the robot models of both arms at their measured joint angles, and what the overhead camera sees. Everything is
therefore measured in the frame the arms are driven in, whatever the two calibrations say about each other."""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

VOLUME = ((-1.45, 0.35), (-0.45, 1.05), (0.20, 1.30))                    # what is used for the fit (world, m)


def config(cfg) -> dict:
    """cfg as vision_io.CameraListener wants it, for cam2."""
    c = cfg.get("camera2") or {}
    if not c.get("depth_topic"):
        raise RuntimeError("no second camera in the config (camera2)")
    return dict(cfg, camera=dict(cfg["camera"], **{k: c[k] for k in ("color_topic", "depth_topic", "info_topic")}))


def pose(cfg) -> np.ndarray:
    """T_world_cam (colour optical frame) of cam2 as fitted. No guess is used in its place."""
    f = os.path.expanduser(cfg["camera2"]["pose_file"])
    if not os.path.isfile(f):
        raise RuntimeError(f"cam2 is not fitted yet ({f} is missing): run  python3 tools/tune_cam2.py  first")
    T = np.array(json.load(open(f))["T_world_cam"], float)
    if T.shape != (4, 4) or abs(np.linalg.det(T[:3, :3]) - 1) > 1e-3 or not np.isfinite(T).all():
        raise RuntimeError(f"{f} is damaged: run  python3 tools/tune_cam2.py  again")
    return T


# ------------------------------------------------------------------------------------------ clouds
def cloud(depth, K, T, step=None, edge_m=0.03):
    """(points, normals) in the world of a depth picture (m). Points on the edges of things are left out: a depth camera
    puts some of them in the air."""
    step = step or max(1, round(np.shape(depth)[1] / 640))             # as many points whatever the picture's size
    d = np.asarray(depth, np.float32)[::step, ::step]
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w) * step, np.arange(h) * step)
    P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1).astype(float)
    ok = np.zeros((h, w), bool)
    k = 2                                                               # normals over +-2 points: less noise
    a, b = P[k:-k, 2 * k:] - P[k:-k, :-2 * k], P[2 * k:, k:-k] - P[:-2 * k, k:-k]
    n = np.cross(a, b)
    ln = np.linalg.norm(n, axis=-1)
    N = np.zeros_like(P)
    N[k:-k, k:-k] = n / np.maximum(ln, 1e-12)[..., None]
    c = d[k:-k, k:-k]
    good = (c > 0.15) & (c < 3.0) & (ln > 0)
    for s in (d[k:-k, 2 * k:], d[k:-k, :-2 * k], d[2 * k:, k:-k], d[:-2 * k, k:-k]):
        good &= (s > 0) & (np.abs(s - c) < edge_m * np.maximum(c, 1.0))
    ok[k:-k, k:-k] = good
    P, N = P[ok], N[ok]
    N[(N * P).sum(1) > 0] *= -1                                         # towards the camera
    return P @ T[:3, :3].T + T[:3, 3], N @ T[:3, :3].T


def inside(P, V=VOLUME):
    return np.all([(P[:, k] > a) & (P[:, k] < b) for k, (a, b) in enumerate(V)], axis=0)


def thin(P, N, cell=0.012, most=25000, seed=0):
    """At most one point per cell."""
    _, i = np.unique(np.floor(P / cell).astype(np.int64), axis=0, return_index=True)
    if len(i) > most:
        i = np.random.default_rng(seed).choice(i, most, replace=False)
    return P[i], N[i]


def arm_surface(cfg, kin, urdf, base, q, per_m2=60000, seed=0):
    """(points, normals) on the outside of one arm's meshes at joints q (world)."""
    import PyKDL as kdl
    import trimesh
    from .common import franka_description
    from .scene import PKG

    def mesh(link):
        for kind in ("visual", "collision"):                            # visual: the real shape. It may need a reader for .dae
            for m in link.findall(f"{kind}/geometry/mesh"):
                f = m.get("filename")
                for a, b in PKG.items():
                    f = f.replace(a, os.path.expanduser(b))
                if "package://franka_description" in f:
                    f = f.replace("package://franka_description", franka_description())
                try:
                    out = trimesh.load(f, force="mesh")
                    if len(out.faces):
                        o, A = link.find(f"{kind}/origin"), np.eye(4)
                        if o is not None:
                            A[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
                            A[:3, :3] = Rot.from_euler("xyz", [float(v) for v in (o.get("rpy") or "0 0 0").split()]).as_matrix()
                        return out, A
                except Exception:  # noqa: BLE001
                    pass
        return None
    links = {l.get("name"): l for l in ET.fromstring(urdf).findall("link")}
    c, qa, F, Ps, Ns = kin.chain, kin._arr(q), kdl.Frame(), [], []
    todo = [(cfg["base_link"], 0)] + [(c.getSegment(k).getName(), k + 1) for k in range(c.getNrOfSegments())]
    rng = np.random.default_rng(seed)
    for name, seg in todo:
        got = mesh(links[name]) if name in links else None
        if got is None:
            continue
        m, A = got
        T = np.eye(4)
        if seg:
            kin._f.JntToCart(qa, F, seg)
            T[:3, :3] = [[F.M[i, j] for j in range(3)] for i in range(3)]
            T[:3, 3] = [F.p[0], F.p[1], F.p[2]]
        T = base @ T @ A
        tri = np.asarray(m.triangles, float)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        if area.sum() <= 0:
            continue
        i = rng.choice(len(tri), int(np.clip(area.sum() * per_m2, 300, 20000)), p=area / area.sum())
        r = rng.random((len(i), 2))
        r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
        P = tri[i, 0] + r[:, :1] * (tri[i, 1] - tri[i, 0]) + r[:, 1:] * (tri[i, 2] - tri[i, 0])
        Ps.append(P @ T[:3, :3].T + T[:3, 3])
        Ns.append(n[i] / (2 * area[i])[:, None] @ T[:3, :3].T)
    return np.vstack(Ps), np.vstack(Ns)


# ------------------------------------------------------------------------------------------ the fit
class Target:
    """What is known: surfaces with a name each."""

    def __init__(self, parts):
        """parts: {name: (points, normals)}"""
        self.names = list(parts)
        self.P = np.vstack([parts[n][0] for n in self.names])
        self.N = np.vstack([parts[n][1] for n in self.names])
        self.of = np.concatenate([np.full(len(parts[n][0]), k) for k, n in enumerate(self.names)])
        self.tree = cKDTree(self.P)

    def match(self, P, N, r):
        """(used, nearest target, distance along its normal). Only surfaces that face the same way are matched."""
        d, i = self.tree.query(P, k=6, distance_upper_bound=r)
        i = np.where(np.isfinite(d), i, 0)
        same = np.isfinite(d) & (np.einsum("ijk,ik->ij", self.N[i], N) > 0.7)
        k = np.argmax(same, axis=1)
        row = np.arange(len(P))
        return same[row, k], i[row, k], None


def _step(P, tg, T, used, i, scale):
    """One weighted least-squares step of the pose (world side)."""
    X, n = P[used] @ T[:3, :3].T + T[:3, 3], tg.N[i[used]]
    r = ((X - tg.P[i[used]]) * n).sum(1)
    w = 1.0 / np.maximum(1.0, np.abs(r) / scale) * (np.abs(r) < 6 * scale)
    # every part counts for its size only up to a point: a big flat table must not drown the arms
    k = tg.of[i[used]]
    for j in range(len(tg.names)):
        m = k == j
        if m.any():
            w[m] /= np.sqrt(m.sum())
    c = X.mean(0)
    J = np.hstack([np.cross(X - c, n), n])
    H = (J * w[:, None]).T @ J
    x = -np.linalg.solve(H + 1e-9 * np.trace(H) * np.eye(6), (J * w[:, None]).T @ r)
    D = np.eye(4)
    D[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
    D[:3, 3] = c + x[3:] - D[:3, :3] @ c
    return D @ T, x, H


def quality(clouds, targets, T, r=0.05):
    """How well cam2 at pose T agrees: {name: dict(n, median_mm, below_1cm)} and 'all'."""
    res, of = [], []
    for (P, N), tg in zip(clouds, targets):
        X = P @ T[:3, :3].T + T[:3, 3]
        used, i, _ = tg.match(X, N @ T[:3, :3].T, r)
        res.append(np.abs(((X - tg.P[i]) * tg.N[i]).sum(1))[used])
        of += [tg.names[k] for k in tg.of[i[used]]]
    res, of = np.concatenate(res), np.array(of)
    out = {}
    for n in ["all", *sorted(set(of))]:
        v = res if n == "all" else res[of == n]
        out[n] = dict(n=int(len(v)), median_mm=round(1000 * float(np.median(v)), 1) if len(v) else None,
                      below_1cm=round(float((v < 0.01).mean()), 2) if len(v) else None)
    return out


def fit(clouds, targets, T0, log=lambda s: None):
    """The pose of cam2. clouds: per grab (points, normals) in the CAMERA frame; targets: per grab what is known."""
    T = np.array(T0, float)
    for r, scale, n in ((0.10, 0.02, 25), (0.05, 0.010, 25), (0.025, 0.005, 40)):
        for _ in range(n):
            Ps, Ns, tP, tN, of = [], [], [], [], []
            for (P, N), tg in zip(clouds, targets):
                X = P @ T[:3, :3].T + T[:3, 3]
                used, i, _ = tg.match(X, N @ T[:3, :3].T, r)
                Ps.append(P[used])
                tP.append(tg.P[i[used]])
                tN.append(tg.N[i[used]])
                of.append(tg.of[i[used]])
            P = np.vstack(Ps)
            if len(P) < 500:
                raise RuntimeError(f"cam2 sees too little that is known ({len(P)} points): is something in front of it, or "
                                   "was it moved?")
            both = Target.__new__(Target)
            both.P, both.N, both.of, both.names = np.vstack(tP), np.vstack(tN), np.concatenate(of), targets[0].names
            T, x, H = _step(P, both, T, np.ones(len(P), bool), np.arange(len(P)), scale)
            if np.abs(x).max() < 2e-6:
                break
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


SPOTS = np.array([[-.63, .60, .45], [-.40, .36, .60], [-.85, .45, .35], [-.20, .45, .35]])     # where obstacles and arms are


def apart(A, B) -> float:
    """Largest distance (m) between what two poses make of the same points of the work area."""
    D = A @ np.linalg.inv(B)
    return float(np.linalg.norm(SPOTS @ D[:3, :3].T + D[:3, 3] - SPOTS, axis=1).max())


def tune(cfg, grabs, starts, kin, urdf, T_franka_base, log=print):
    """grabs: dicts with depth1, K1, T1, depth2, K2, q_franka, q_heal. Returns dict(T_world_cam, before, after, ...);
    'ok' says whether it may be used."""
    clouds, targets = [], []
    base = dict(franka=T_franka_base, heal=np.eye(4))
    for g in grabs:
        parts = {w: arm_surface(cfg[w], kin[w], urdf[w], base[w], g["q_" + w]) for w in ("franka", "heal")}
        P, N = cloud(g["depth1"], g["K1"], g["T1"])
        m = inside(P)
        P, N = thin(P[m], N[m], 0.006, 60000)
        far = np.min([cKDTree(parts[w][0]).query(P)[0] for w in parts], axis=0) > 0.04
        parts["table and trays (cam1)"] = P[far], N[far]
        targets.append(Target(parts))
        P, N = cloud(g["depth2"], g["K2"], np.eye(4))
        X = P @ starts[0][:3, :3].T + starts[0][:3, 3]
        m = inside(X)
        clouds.append(thin(P[m], N[m]))
    log(f"   {len(grabs)} picture(s), {sum(len(c[0]) for c in clouds)} points of cam2 used")
    runs = [fit(clouds, targets, T0) for T0 in starts]
    score = [quality(clouds, targets, T)["all"] for T in runs]
    k = int(np.argmax([s["below_1cm"] * s["n"] for s in score]))
    T = runs[k]
    # the same from each half of the points: how sure is it
    half = [fit([(P[j::2], N[j::2]) for P, N in clouds], targets, T) for j in (0, 1)]
    out = dict(T_world_cam=T.round(6).tolist(), before=quality(clouds, targets, starts[0]), after=quality(clouds, targets, T),
               moved_mm=round(1000 * apart(T, starts[0]), 1), halves_mm=round(1000 * apart(*half), 1),
               starts_mm=round(1000 * max(apart(T, x) for x in runs), 1), grabs=len(grabs),
               when=time.strftime("%Y-%m-%d %H:%M:%S"))
    a, why = out["after"], []
    for n in ("franka", "heal"):
        if n not in a or a[n]["n"] < 300:
            why.append(f"cam2 sees too little of {n}")
        elif a[n]["median_mm"] > 10:
            why.append(f"{n} is still {a[n]['median_mm']} mm off")
    if a["all"]["median_mm"] > 7 or a["all"]["below_1cm"] < 0.6:
        why.append(f"the whole is still {a['all']['median_mm']} mm off ({100 * a['all']['below_1cm']:.0f} % below 1 cm)")
    if out["halves_mm"] > 5:
        why.append(f"two halves of the points disagree by {out['halves_mm']} mm")
    if out["starts_mm"] > 8:
        why.append(f"different starts end {out['starts_mm']} mm apart")
    if out["moved_mm"] > 80:
        why.append(f"it moved {out['moved_mm']} mm from the given calibration: was the camera moved?")
    out["ok"], out["why"] = not why, why
    return out
