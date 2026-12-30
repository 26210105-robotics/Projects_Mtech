"""Robot models for the cuRobo server: python3 curobo_server/make_robots.py  (ROS Python; run again after a change of the grippers,
attachments or the taught hand-over in config/pick_assemble.yaml). Writes curobo_server/robots/{franka,heal}.{urdf,json}.

URDF: the same arm as the robot's own one, base to goal link, but every joint turns about its own z axis (cuRobo only knows
x, y and z axes; HEAL's joint 5 is slanted). Joint limits are the arm's, less 0.03 rad.
Spheres: they enclose the links' convex hulls and the tool. The pen / cap is always held: a little too careful for the pick."""
import json
import os
import sys

import numpy as np
import PyKDL as kdl
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "pen_ds_assemble"))
from scipy.cluster.vq import kmeans2  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

from pen_ds_assemble import simdrive  # noqa: E402
from pen_ds_assemble.common import load_config  # noqa: E402
from pen_ds_assemble.scene import Arms  # noqa: E402

MARGIN = 0.03


def mat(F):
    T = np.eye(4)
    T[:3, :3] = [[F.M[i, j] for j in range(3)] for i in range(3)]
    T[:3, 3] = [F.p[0], F.p[1], F.p[2]]
    return T


def cover(P, tri, n):
    """n spheres that enclose the convex body with these corners and triangles."""
    m = trimesh.Trimesh(P, tri, process=False)
    S, _ = trimesh.sample.sample_surface(m, 4000, seed=1)
    S = np.vstack([S, P])
    C, lab = kmeans2(S, n, minit="++", seed=1)
    out = []
    for k in range(n):
        X = S[lab == k]
        if len(X):
            c = (X.min(0) + X.max(0)) / 2
            out.append([*c, float(np.linalg.norm(X - c, axis=1).max())])
    c = m.center_mass                                               # the middle, which no surface sphere may reach
    r = np.abs((m.triangles_center - c) * m.face_normals).sum(1).min()
    return out + [[*c, float(r)]]


def line(a, b, r, step):
    n = max(int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)), 1)
    return [[*(np.asarray(a) + (np.asarray(b) - a) * u), r] for u in np.linspace(0, 1, n + 1)]


def tool_spheres(w, cfg):
    """In the goal link (Franka: fr3_hand_tcp, HEAL: end-effector)."""
    t = cfg["assembly"]["taught"]
    if w == "franka":
        tip = float(cfg["franka"]["attachment"]["touch_tcp_above_surface_m"])
        nib, ax = np.array(t["franka_nib_in_tcp_m"], float), np.array(t["franka_axis_in_tcp"], float)
        return line([0, 0, -0.03], [0, 0, tip - 0.018], 0.024, 0.02) + line(nib - 0.134 * ax, nib, 0.009, 0.012)
    from pen_ds_assemble.scene import box  # noqa: F401
    L = float(cfg["heal"]["tcp_offset_m"])
    a = np.array(cfg["heal"]["attachment"]["open_side_in_ee"], float) * [1, 1, 0]
    a /= np.linalg.norm(a)
    b = np.cross([0, 0, 1.0], a)
    half = float((cfg["heal"]["gripper"].get("housing_m") or (0.09, 0.14, 0.13))[1]) / 2 - 0.023
    S = [[*(a * x + b * y + [0, 0, z]), 0.040] for x in (-0.023, 0.023) for y in (-half, 0, half) for z in (-0.022, -0.065, -0.108)]
    for s in (-1, 1):                                               # jaws, from closed (5 mm) to open (45 mm)
        S += [[*(b * s * y + [0, 0, z]), 0.020] for y in (0.017, 0.037, 0.057) for z in np.linspace(-0.14, -L + 0.018, 4)]
    end, ax = np.array(t["heal_open_end_in_ee_m"], float), np.array(t["heal_axis_in_ee"], float)
    return S + line(end - 0.0415 * ax, end, 0.009, 0.012)


def make(w, cfg, kin, arms):
    ch, tip = kin.chain, []
    A, joints, geo = np.eye(4), [], {}                              # A: last new joint frame -> frame of the current segment
    links = {k: (n, g) for n, k, g in arms.links[w]}
    count = {"franka": 8, "heal": 10}[w]

    def add(link, X, seg):
        if seg in links:
            n, g = links[seg]
            P = np.array([np.array(g.points(i)).ravel() for i in range(g.num_points)])
            tri = np.array([[g.polygons(i)[j] for j in range(3)] for i in range(g.num_polygons)])
            for c in cover(P, tri, count):
                geo.setdefault(link, []).append([*(X[:3, :3] @ c[:3] + X[:3, 3]), c[3]])
    names, cur = list(cfg[w]["joint_names"]), "base"
    if 0 in links:
        add("base", A, 0)
    for k in range(ch.getNrOfSegments()):
        s = ch.getSegment(k)
        j = s.getJoint()
        if j.getType() == getattr(kdl.Joint, "None", getattr(kdl.Joint, "Fixed", 8)):
            A = A @ mat(s.pose(0.0))
        else:
            z = np.array([*j.JointAxis()], float)
            z /= np.linalg.norm(z)
            x = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0, 0], z)
            x /= np.linalg.norm(x)
            Z = np.eye(4)
            Z[:3, :3], Z[:3, 3] = np.column_stack([x, np.cross(z, x), z]), [*j.JointOrigin()]
            lo, hi = kin.limits[len(joints)]
            link = f"{w}_l{len(joints) + 1}"
            joints.append((names[len(joints)], cur, link, A @ Z, lo + MARGIN, hi - MARGIN))
            A, cur = np.linalg.inv(Z) @ mat(s.pose(0.0)), link
        add(cur, A, k + 1)
    for c in tool_spheres(w, cfg):
        tip.append([*(A[:3, :3] @ np.array(c[:3]) + A[:3, 3]), c[3]])

    def org(T):
        return (f'<origin xyz="{" ".join(repr(float(v)) for v in T[:3, 3])}" '
                f'rpy="{" ".join(repr(float(v)) for v in Rot.from_matrix(T[:3, :3]).as_euler("xyz"))}"/>')
    iner = ('<inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>')
    x = [f'<?xml version="1.0"?>\n<robot name="{w}">', f'<link name="base">{iner}</link>']
    for n, p, l, T, lo, hi in joints:
        x += [f'<link name="{l}">{iner}</link>',
              f'<joint name="{n}" type="revolute"><parent link="{p}"/><child link="{l}"/>{org(T)}<axis xyz="0 0 1"/>'
              f'<limit lower="{lo:.6f}" upper="{hi:.6f}" velocity="{float(cfg["fast"][w]["joint_vel"])}" effort="100"/></joint>']
    x += [f'<link name="tool">{iner}</link>',
          f'<joint name="tool_joint" type="fixed"><parent link="{cur}"/><child link="tool"/>{org(A)}</joint>', "</robot>\n"]
    geo.setdefault(cur, [])
    geo["tool"] = [[*(np.linalg.inv(A) @ [*c[:3], 1])[:3], c[3]] for c in tip]
    order = ["base"] + [l for _, _, l, *_ in joints] + ["tool"]
    geo = {n: [[round(float(v), 5) for v in c] for c in geo.get(n, [])] for n in order}
    # link pairs whose spheres touch at home or in nearly every pose cannot be told from a collision: neighbours (and next
    # but one). The exact shapes are checked again by detour.py.
    ign = {n: order[i + 1:i + 3] for i, n in enumerate(order[:-1])}
    d = dict(robot=w, base="base", tool="tool", joints=names, home=list(map(float, cfg[w]["home_joints"])), links=order,
             spheres=geo, ignore=ign,
             # the spheres are thicker than the links: at HEAL's hand-over link 4 and the gripper overlap by 1 mm as spheres
             # and are 36 mm apart in truth. Added to the radii for the arm against itself only.
             self_buffer={"heal_l4": -0.005, "tool": -0.012} if w == "heal" else {}, joint_vel=float(cfg["fast"][w]["joint_vel"]), joint_acc=float(cfg["fast"][w]["joint_acc"]))
    os.makedirs(os.path.join(HERE, "robots"), exist_ok=True)
    open(os.path.join(HERE, "robots", w + ".urdf"), "w").write("\n".join(x))
    json.dump(d, open(os.path.join(HERE, "robots", w + ".json"), "w"), indent=1)
    print(w, {n: len(v) for n, v in geo.items()}, "spheres", sum(map(len, geo.values())),
          "largest", max(c[3] for v in geo.values() for c in v))


if __name__ == "__main__":
    cfg = load_config(os.path.join(HERE, "..", "src", "pen_ds_assemble", "config", "pick_assemble.yaml"))
    u = simdrive.urdfs()
    k = simdrive.kins(cfg, u)
    arms = Arms(cfg, k, u, np.eye(4))
    for w in k:
        make(w, cfg, k[w], arms)
