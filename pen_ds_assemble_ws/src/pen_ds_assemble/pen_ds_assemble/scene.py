"""Shapes of both arms and distances between them. Links: convex hulls of the robots' collision meshes (a little larger
than the links). Franka's hand: its mesh. NOT from drawings: HEAL's gripper (no model exists; boxes sized from the config
the housing is heal.gripper.housing_m) and both jaw attachments (boxes from the CAD numbers in the config)."""
import os
import xml.etree.ElementTree as ET

import hppfcl
import numpy as np
import PyKDL as kdl
import trimesh

from .common import franka_description

PKG = {"package://addverb_cobot_description": "~/Debojit_WS/addverb_ws/src/cobot_ros2/addverb_cobot_description"}


def box(size, xyz):
    T = np.eye(4)
    T[:3, 3] = xyz
    return hppfcl.Box(*map(float, size)), T


def hull(path):
    for k, v in PKG.items():
        path = path.replace(k, os.path.expanduser(v))
    if "package://franka_description" in path:
        path = path.replace("package://franka_description", franka_description())
    h = trimesh.load(path, force="mesh").convex_hull
    pts, tri = hppfcl.StdVec_Vec3f(), hppfcl.StdVec_Triangle()
    for p in h.vertices:
        pts.append(np.asarray(p, float))
    for f in h.faces:
        tri.append(hppfcl.Triangle(*map(int, f)))
    return hppfcl.Convex(pts, tri)


def along(axis, length, r, start):
    """Capsule of this radius from start along axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    b = np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0, 0])
    b /= np.linalg.norm(b)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([b, np.cross(a, b), a]), np.asarray(start, float) + a * length / 2
    return hppfcl.Capsule(r, length - 2 * r), T


class Arms:
    def __init__(self, cfg, kin, urdf, T_franka_base):
        self.cfg, self.kin = cfg, kin
        self.base = dict(heal=np.eye(4), franka=T_franka_base)
        self.links = {}
        for w in kin:
            geo = {l.get("name"): l.find("collision/geometry/mesh") for l in ET.fromstring(urdf[w]).findall("link")}
            c, L = kin[w].chain, []
            root = cfg[w]["base_link"]
            if geo.get(root) is not None:
                L.append((root, 0, hull(geo[root].get("filename"))))
            for k in range(c.getNrOfSegments()):
                n = c.getSegment(k).getName()
                if geo.get(n) is not None:
                    L.append((n, k + 1, hull(geo[n].get("filename"))))
            self.links[w] = L
        att = cfg["franka"]["attachment"]
        self.fj = float(att["jaw_width_m"]), float(att["jaw_thickness_m"]), float(att["touch_tcp_above_surface_m"])
        a = cfg["heal"]["attachment"]
        self.hg = tuple(float(v) for v in cfg["heal"]["gripper"].get("housing_m") or (0.09, 0.14, 0.13))
        self.hj = float(a["jaw_width_m"]), float(a["jaw_thickness_m"]), float(cfg["heal"].get("tcp_offset_m", 0.2232))
        ax = np.append(np.asarray(a["open_side_in_ee"], float)[:2], 0.0)
        self.Rh = np.eye(4)
        self.Rh[:3, :3] = np.column_stack([ax / np.linalg.norm(ax), np.cross([0, 0, 1.0], ax / np.linalg.norm(ax)), [0, 0, 1.0]])

    def poses(self, w, q):
        k, out = self.kin[w], []
        qa = k._arr(q)
        for name, seg, g in self.links[w]:
            T = np.eye(4)
            if seg:
                F = kdl.Frame()
                k._f.JntToCart(qa, F, seg)
                T[:3, :3] = [[F.M[i, j] for j in range(3)] for i in range(3)]
                T[:3, 3] = [F.p[0], F.p[1], F.p[2]]
            out.append((name, g, self.base[w] @ T))
        return out, self.base[w] @ k.fk(q)

    def bodies(self, w, q, is_open, part):
        """part: (nib or open end in the hand, axis toward it, length) of what is held, or None."""
        out, T = self.poses(w, q)
        if w == "franka":
            wd, th, tip = self.fj
            gap = 0.012 if is_open else 0.0042
            tool = [("jaw", *box((wd, th, tip + 0.045), (0, s * (gap + th / 2), (tip - 0.045) / 2))) for s in (-1, 1)]
        else:
            wd, th, tip = self.hj
            gap = 0.045 if is_open else 0.005
            tool = [("gripper", *box(self.hg, (0, 0, -self.hg[2] / 2)))]
            tool += [("jaw", *box((wd, th, tip - 0.13), (0, s * (gap + th / 2), -(tip + 0.13) / 2))) for s in (-1, 1)]
            tool = [(n, g, self.Rh @ X) for n, g, X in tool]
        out += [(n, g, T @ X) for n, g, X in tool]
        if part is not None:
            end, ax, L, *r = part
            g, X = along(-np.asarray(ax, float), L, r[0] if r else 0.0042 if w == "franka" else 0.0051, end)
            out.append(("pen" if w == "franka" else "cap", g, T @ X))
        return out


def _tf(T):
    return hppfcl.Transform3f(T[:3, :3], T[:3, 3])


def nearest(A, B, skip=()):
    """(distance, 'franka part - heal part') of the closest pair; negative = overlap."""
    req, best = hppfcl.DistanceRequest(), (9.0, "")
    BB = [(n, g, _tf(T), T[:3, :3] @ g.aabb_center + T[:3, 3], g.aabb_radius) for n, g, T in B]
    for n, g, T in A:
        c, tf = T[:3, :3] @ g.aabb_center + T[:3, 3], _tf(T)
        for m, h, tg, c2, r2 in BB:
            if (n, m) in skip or np.linalg.norm(c - c2) - g.aabb_radius - r2 > best[0]:
                continue
            d = hppfcl.distance(g, tf, h, tg, req, hppfcl.DistanceResult())
            if d < best[0]:
                best = (d, f"{n} - {m}")
    return best


def prepare(A):
    for _, g, _ in A:
        g.computeLocalAABB()
    return A
