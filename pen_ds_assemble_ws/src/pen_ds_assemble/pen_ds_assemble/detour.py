"""Obstacles: every planned path is checked against them, and where one is in the way cuRobo plans around it.

  what is checked  both arms' whole paths, with the held pen / cap, against the obstacles of the config (curobo.obstacles)
  what cuRobo may change  only the free stretch of a path: fingertips above curobo.free_tip_z_m, and before the hand-over
                   (Franka: until 'stage', HEAL: until 'approach'). Grasps, the way out of a tray, the slide in and the push
                   stay the straight lines they were; a path blocked there is refused.
  who decides      the answer of cuRobo is only a proposal. It is used when the exact shapes (scene.py) keep their
                   distance along all of it: obstacles, table, trays, the other arm, the arm itself, joint limits.
  timing           cuRobo gives the way; speed, marks and the DS coupling come from trajectory.py and ds_sync.py as for any path

With no obstacles configured and use: blocked nothing here runs and every path is what it was. cuRobo needs a CUDA GPU and
its own Python, so it runs as a server (curobo_server/server.py), on this computer or another one; see the README."""
from __future__ import annotations

import json
import socket

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .common import inv_T
from .trajectory import _seg_len, retime

STEP = 0.015             # rad: checked this often along a path (about 1 cm at the end of a stretched arm)
ROUND = 6                # samples on each side of a joint between an old path and cuRobo's, used to round the corner
CAP_M, CAP_R = 0.0415, 0.0051
CAP_OUT_M = 0.020        # a capped pen is this much longer than the bare one (17.6 mm at the end of the push), and thicker
END = dict(franka="stage", heal="approach")


class Blocked(RuntimeError):
    """An obstacle is in the way and there is no checked way around it."""


class Client:
    """One question per connection, one JSON line each way (server.py)."""

    def __init__(self, c):
        self.at, self.timeout = (str(c.get("host", "127.0.0.1")), int(c.get("port", 5599))), float(c.get("timeout_s", 2.0))
        self.known = {}

    def ask(self, **msg):
        """The same question gets the same answer: a cycle that is planned twice keeps the path the other arm was checked
        against."""
        key = json.dumps(msg, sort_keys=True)
        if key not in self.known:
            r = self._ask(msg)
            if not r.get("ok"):
                return r
            self.known[key] = r
            if len(self.known) > 60:
                self.known.pop(next(iter(self.known)))
        return self.known[key]

    def _ask(self, msg):
        try:
            with socket.create_connection(self.at, timeout=min(self.timeout, 1.0)) as s:
                s.settimeout(self.timeout)
                with s.makefile("rw") as f:
                    f.write(json.dumps(msg) + "\n")
                    f.flush()
                    line = f.readline()
            if not line:
                raise OSError("connection closed")
            return json.loads(line)
        except (OSError, ValueError) as e:
            raise Blocked(f"cuRobo server at {self.at[0]}:{self.at[1]} did not answer ({e})") from None


def box_T(b):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", b.get("rpy_deg") or [0, 0, 0], degrees=True).as_matrix()
    T[:3, 3] = b["xyz"]
    return T


def read_boxes(items, what):
    """[(name, size, T world)]; a wrong entry must not pass silently."""
    out = []
    for b in items or []:
        size, xyz = np.asarray(b.get("size"), float), np.asarray(b.get("xyz"), float)
        rpy = np.asarray(b.get("rpy_deg") or [0, 0, 0], float)
        if set(b) - {"name", "size", "xyz", "rpy_deg"} or any(v.shape != (3,) or not np.isfinite(v).all()
                                                               for v in (size, xyz, rpy)) or (size <= 0).any():
            raise ValueError(f"curobo.{what}: each needs name, size [x, y, z] > 0, xyz (centre) and maybe rpy_deg, got {b}")
        out.append((str(b.get("name", "obstacle")), size, box_T(b)))
    return out


def resample(Q, step):
    """Joint path with even steps (largest joint), ends kept."""
    d = np.r_[0.0, np.cumsum(np.abs(np.diff(Q, axis=0)).max(1))]
    keep = np.r_[True, np.diff(d) > 1e-9]
    Q, d = Q[keep], d[keep]
    if len(d) < 2:
        return np.vstack([Q[:1], Q[:1]])
    g = np.linspace(0, d[-1], max(int(np.ceil(d[-1] / step)), 4) + 1)
    return np.column_stack([np.interp(g, d, Q[:, j]) for j in range(Q.shape[1])])


def round_corner(Q, k, r):
    """The corner at sample k replaced by a curve from r samples before to r after it."""
    r = min(r, k, len(Q) - 1 - k)
    if r < 1:
        return Q
    A, B, C = Q[k - r].copy(), Q[k].copy(), Q[k + r].copy()
    u = np.linspace(0, 1, 2 * r + 1)[:, None]
    Q = Q.copy()
    Q[k - r:k + r + 1] = (1 - u) ** 2 * A + 2 * u * (1 - u) * B + u ** 2 * C
    return Q


class Guard:
    """Checks and mends the paths of a Cycle. Can be sent to another process."""

    def __init__(self, cfg, urdf, T_franka_base, kin=None, client=None):
        self.cfg, self.c, self.urdf, self.Tb = cfg, cfg["curobo"], urdf, np.asarray(T_franka_base, float)
        self.base = dict(heal=np.eye(4), franka=self.Tb)
        self.obstacles = read_boxes(self.c.get("obstacles"), "obstacles")
        self.fixed = read_boxes(self.c.get("fixed"), "fixed")
        self.use = str(self.c.get("use", "blocked"))
        if self.use not in ("blocked", "faster"):
            raise ValueError(f"curobo.use must be 'blocked' or 'faster', not '{self.use}'")
        self.client = client or Client(self.c)
        self._kin, self._arms, self._self, self.drops, self.log = kin, None, {}, {}, []

    def __getstate__(self):
        return {**self.__dict__, "_kin": None, "_arms": None, "_self": {}, "log": []}

    @staticmethod
    def make(cfg, urdf, T_franka_base, kin=None, client=None, always=False):
        """None when there is nothing to do: the planner is then exactly what it is without this file. always: obstacles may
        still come (fast --look)."""
        c = cfg.get("curobo") or {}
        if not c.get("enabled", False) or not (always or c.get("obstacles") or c.get("use") == "faster"):
            return None
        return Guard(cfg, urdf() if callable(urdf) else urdf, T_franka_base, kin, client)

    def idle(self):
        """Nothing in the way of anything: every path stays what it is."""
        return not self.obstacles and self.use == "blocked"

    def now(self, items):
        """fast --look: these are the obstacles from here on. Both arms stand still, so no earlier way counts any more."""
        self.obstacles = read_boxes(items, "obstacles")
        self.drops.clear()

    # ------------------------------------------------------------------ shapes
    @property
    def arms(self):
        if self._arms is None:
            from .scene import Arms
            if self._kin is None:
                from .simdrive import kins
                self._kin = kins(self.cfg, self.urdf)
            self._arms = Arms(self.cfg, self._kin, self.urdf, self.Tb)
        return self._arms

    def bodies(self, w, q, part, base=False):
        from .scene import prepare
        B = prepare(self.arms.bodies(w, q, part is None, part))          # empty hand = jaws open, the wider shape
        n = self.cfg[w]["base_link"]
        return B if base else [b for b in B if b[0] != n]

    def boxes(self, items):
        import hppfcl
        from .scene import prepare
        return prepare([(n, hppfcl.Box(*map(float, s)), T) for n, s, T in items])

    def part(self, c, w, name):
        """What the hand holds along path 'name'."""
        if name in ("pick", "home", "park"):
            return None
        if w == "heal":
            return c.heal_info["open_end_in_ee_m"], c.heal_info["axis_in_ee"], CAP_M
        nib, ax = (np.asarray(c.franka_info[k], float) for k in ("nib_in_tcp_m", "axis_in_tcp"))
        L = float(c.pen.get("length_mm") or 134.0) / 1000
        if name == "drop":                                              # with the cap on
            return nib + ax / np.linalg.norm(ax) * CAP_OUT_M, ax, L + CAP_OUT_M, CAP_R
        return nib, ax, L

    def tip_z(self, w, q):
        T = self.base[w] @ self.arms.kin[w].fk(q)
        if w == "heal":
            return T[2, 3] - float(self.cfg["heal"]["tcp_offset_m"]) * T[2, 2]
        return T[2, 3] + float(self.cfg["franka"]["attachment"]["touch_tcp_above_surface_m"]) * T[2, 2]

    @staticmethod
    def every(tr, a, b, step=STEP):
        """Joints about step apart along tr as it will be driven (timed and smoothed), from sample a to b of its raw path."""
        n = len(tr.raw["Q"]) - 1
        ka = 0 if a <= 0 else int(tr.raw["t"][a] / 0.01)
        kb = len(tr.q) - 1 if b >= n else min(int(np.ceil(tr.raw["t"][b] / 0.01)), len(tr.q) - 1)
        out = [tr.q[ka]]
        for k in range(ka + 1, kb):
            if np.abs(tr.q[k + 1] - out[-1]).max() > step:
                out.append(tr.q[k])
        return out + ([tr.q[kb]] if kb > ka else [])

    def distance(self, w, tr, part, items, a=0, b=None):
        """(smallest distance, what) of the arm along samples a..b of tr to items (prepared shapes)."""
        from .scene import nearest
        best, b = (9.0, ""), len(tr.raw["Q"]) - 1 if b is None else b
        for q in self.every(tr, a, b):
            best = min(best, nearest(self.bodies(w, q, part), items))
        return best

    def swept(self, w, paths, chunk_m=0.08, chunk_deg=25.0):
        """Boxes [(name, size, T)] that enclose arm w along paths = [(Traj, part, first sample, last sample)]."""
        out = [(f"{w} {n}", g, T) for n, g, T in self.bodies(w, paths[0][0].raw["Q"][0], None, True)[:1]]
        out = [(n, *self._enclose([(g, T)])) for n, g, T in out]
        for tr, part, a, b in paths:
            open_ = {}
            for q in self.every(tr, a, b, 0.03):
                for j, (n, g, T) in enumerate(self.bodies(w, q, part)):
                    run = open_.setdefault(j, [])
                    if run:
                        T0 = run[0][1]
                        ang = np.degrees(np.arccos(np.clip((np.trace(T0[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
                        if np.linalg.norm(T[:3, 3] - T0[:3, 3]) > chunk_m or ang > chunk_deg:
                            run.append((g, T))                              # shared pose: no gap to the next box
                            out.append((f"{w} {n}", *self._enclose(run)))
                            run.clear()
                    run.append((g, T))
            for j, (n, _, _) in enumerate(self.bodies(w, tr.raw["Q"][a], part)):
                if open_.get(j):
                    out.append((f"{w} {n}", *self._enclose(open_[j])))
        return out

    @staticmethod
    def _enclose(run):
        """Box in the frame of the middle pose around the bodies of run = [(shape, T)]."""
        T0, P = run[len(run) // 2][1], []
        for g, T in run:
            lo, hi = np.array(g.aabb_local.min_).ravel(), np.array(g.aabb_local.max_).ravel()
            C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            P.append((C @ T[:3, :3].T + T[:3, 3] - T0[:3, 3]) @ T0[:3, :3])
        P = np.vstack(P)
        lo, hi = P.min(0), P.max(0)
        X = T0.copy()
        X[:3, 3] = T0[:3, :3] @ ((lo + hi) / 2) + T0[:3, 3]
        return hi - lo, X

    def own(self, w, tr, a, b, held=None):
        """Smallest distance between parts of the arm that are apart at home and not neighbours."""
        import hppfcl

        def pairs(q):
            return self.bodies(w, q, held, True)

        def dist(A, B):
            t = [hppfcl.Transform3f(T[:3, :3], T[:3, 3]) for T in (A[2], B[2])]
            return hppfcl.distance(A[1], t[0], B[1], t[1], hppfcl.DistanceRequest(), hppfcl.DistanceResult())
        key = (w, held is None)
        if key not in self._self:
            H = pairs(self.cfg[w]["home_joints"])
            self._self[key] = [(i, j) for i in range(len(H)) for j in range(i + 2, len(H)) if dist(H[i], H[j]) > 0.02]
        best = (9.0, "")
        for q in self.every(tr, a, b, 0.045):
            B = pairs(q)
            for i, j in self._self[key]:
                d = dist(B[i], B[j])
                if d < best[0]:
                    best = (d, f"{B[i][0]} - {B[j][0]}")
        return best

    # ------------------------------------------------------------------ mending
    def window(self, w, tr):
        """(first, last) sample cuRobo may change, or None: the longest stretch with the fingertips in free space."""
        Q, idx = tr.raw["Q"], tr.raw["idx"]
        last = min(idx[END[w]], len(Q) - 1) if END[w] in idx else len(Q) - 1
        first = idx.get("apart", 0)                                     # first straight back from the hand-over
        z = np.array([self.tip_z(w, q) for q in Q[:last + 1]]) >= float(self.c.get("free_tip_z_m", 0.40))
        best, a = None, None
        for k in range(first, last + 2):
            if k <= last and z[k]:
                a = k if a is None else a
            elif a is not None:
                if best is None or k - 1 - a > best[1] - best[0]:
                    best = (a, k - 1)
                a = None
        if best is None:
            return None
        a, b = best                                                     # the rounded corners stay in free space too
        a, b = a + (ROUND if a > 0 else 0), b - (ROUND if b < len(Q) - 1 else 0)
        return (a, b) if b - a >= 5 else None

    def splice(self, w, tr, a, b, P, slow=1.0):
        """tr with samples a..b replaced by the joint path P, driven at slow x the speed. Returns (Traj, new a, new b)."""
        raw, kin = tr.raw, self.arms.kin[w]
        P = resample(np.vstack([raw["Q"][a], P, raw["Q"][b]]), 0.01)
        Q = np.vstack([raw["Q"][:a], P, raw["Q"][b + 1:]])
        e, r = a + len(P) - 1, ROUND
        if a > 0:
            Q = round_corner(Q, a, r)
        if e < len(Q) - 1:
            Q = round_corner(Q, e, r)
        T = [kin.fk(q) for q in Q]
        ds = [max(_seg_len(T[i], T[i + 1]), 0.15 * float(np.abs(Q[i + 1] - Q[i]).max()), 1e-6) for i in range(len(Q) - 1)]
        caps = np.r_[raw["caps"][:a], np.full(len(P), slow * float(raw["caps"][a:b + 1].max())), raw["caps"][b + 1:]]
        idx = {}
        for n, k in raw["idx"].items():
            if k <= a:
                idx[n] = k
            elif k >= b:
                idx[n] = k - b + e
            # a waypoint inside the free stretch no longer exists
        new = retime(dict(raw, Q=Q, s=np.r_[0.0, np.cumsum(ds)], caps=caps, idx=idx), tr.T_end, tr.name + " (detour)")
        return new, max(a - r, 0), min(e + r, len(Q) - 1)

    def problem(self, w, tr, part, a, b, other):
        """Why tr must not be used between samples a and b; None when all is well."""
        raw, k = tr.raw, self.arms.kin[w]
        lo, hi = k.limits[:, 0] + raw["margin"], k.limits[:, 1] - raw["margin"]
        ends = np.vstack([raw["Q"][a], raw["Q"][b]])
        if (raw["Q"][a:b + 1] < np.minimum(lo, ends.min(0)) - 1e-3).any() or \
                (raw["Q"][a:b + 1] > np.maximum(hi, ends.max(0)) + 1e-3).any():
            return "too close to a joint limit"
        if np.abs(np.diff(raw["Q"], axis=0)).max() > 0.25:
            return "the joints jump"
        for items, gap, what in ((self.obstacles, float(self.c["clearance_m"]), "obstacle"),
                                 (self.fixed, float(self.c["fixed_clearance_m"]), "table or tray"),
                                 (other, float(self.c["arm_clearance_m"]), "the other arm")):
            if items:
                d, pair = self.distance(w, tr, part, self.boxes(items), a, b)
                if d < gap:
                    return f"{what} too close ({pair}: {1000 * d:.0f} mm, wanted {1000 * gap:.0f})"
        d, pair = self.own(w, tr, a, b, part)
        return f"the arm too close to itself ({pair}: {1000 * d:.0f} mm)" if d < 0.005 else None

    def fit(self, w, tr, a, b, P, part, other):
        """(checked Traj through P or None, why not). The timing cuts corners a little, less so when it goes slower."""
        why = ""
        for slow in (1.0, 0.6, 0.35):
            new, a2, b2 = self.splice(w, tr, a, b, P, slow)
            bad = self.problem(w, new, part, a2, b2, other)
            if bad is None:
                return new, ""
            why = why or bad
        return None, why

    def around(self, w, tr, part, other):
        """tr with its free stretch planned by cuRobo. other: boxes of the other arm. Raises Blocked."""
        win = self.window(w, tr)
        if win is None:
            raise Blocked(f"{tr.name}: no free stretch that could be changed")
        a, b = win
        ends = []
        for k in (a, b):
            d, what = self.distance(w, tr, part, self.boxes(self.obstacles), k, k) if self.obstacles else (9.0, "")
            ends.append((d, what))
        if min(ends)[0] < float(self.c["clearance_m"]):
            raise Blocked(f"{tr.name}: {min(ends)[1]} too close where cuRobo would have to start or end")
        why, B = "", inv_T(self.base[w])
        for grow in self.c.get("grow_m", [0.0, 0.01, 0.02]):
            boxes = []
            for (n, s, T), g in [(x, float(self.c["clearance_m"]) + grow) for x in self.obstacles] + \
                    [(x, float(self.c["fixed_clearance_m"])) for x in self.fixed] + \
                    [(x, float(self.c["arm_clearance_m"])) for x in other]:
                X = B @ T
                boxes.append(dict(name=n, dims=(np.asarray(s) + 2 * g).tolist(), xyz=X[:3, 3].tolist(),
                                  xyzw=Rot.from_matrix(X[:3, :3]).as_quat().tolist()))
            r = self.client.ask(op="plan", robot=w, start=tr.raw["Q"][a].tolist(), goal=tr.raw["Q"][b].tolist(), boxes=boxes)
            if not r.get("ok"):
                why = f"cuRobo: {r.get('why', 'no path')}"
                continue
            P = np.asarray(r["path"], float)
            if P.ndim != 2 or P.shape[1] != tr.raw["Q"].shape[1] or len(P) < 2 or not np.isfinite(P).all():
                raise Blocked(f"{tr.name}: cuRobo answered with something that is not a path")
            off = max(np.abs(P[0] - tr.raw["Q"][a]).max(), np.abs(P[-1] - tr.raw["Q"][b]).max())
            if off > 0.02:
                why = f"cuRobo's path misses its start or end by {off:.3f} rad"
                continue
            new, why = self.fit(w, tr, a, b, P, part, other)
            if new is not None:
                self.log.append(f"{tr.name}: around the obstacle with {r.get('engine', 'cuRobo')} ({r.get('ms', 0):.0f} ms), "
                                f"{tr.T:.1f} -> {new.T:.1f} s")
                return new
        raise Blocked(f"{tr.name}: {why}")

    def blocked(self, w, tr, part, extra=()):
        """(distance, what) if an obstacle, or a changed path of the other arm (extra), is too close."""
        d = self.distance(w, tr, part, self.boxes(self.obstacles)) if self.obstacles else (9.0, "")
        if d[0] < float(self.c["clearance_m"]):
            return d
        if extra:
            win = self.window(w, tr)
            if win:
                d = self.distance(w, tr, part, self.boxes(extra), *win)
                if d[0] < float(self.c["arm_clearance_m"]):
                    return d
        return None

    def mend(self, w, tr, part, other, extra=()):
        """tr, or a checked way around what is in its way. Raises Blocked."""
        hit = self.blocked(w, tr, part, extra)
        if hit is None and self.use != "faster":
            return tr
        if hit is not None:
            win = self.window(w, tr)
            for a, b in ([(0, win[0]), (win[1], len(tr.raw["Q"]) - 1)] if win else [(0, len(tr.raw["Q"]) - 1)]):
                d = self.distance(w, tr, part, self.boxes(self.obstacles), a, b) if self.obstacles else (9.0, "")
                if d[0] < float(self.c["clearance_m"]):
                    raise Blocked(f"{tr.name}: {d[1]} {1000 * d[0]:.0f} mm apart on a stretch that has to stay straight")
            return self.around(w, tr, part, other)
        try:
            new = self.around(w, tr, part, other)
            return new if new.T < tr.T - 0.05 else tr
        except Blocked:
            return tr

    def straight(self, w, tr, part):
        """The slide in and the push: checked, never changed."""
        hit = self.blocked(w, tr, part)
        if hit is not None:
            raise Blocked(f"{tr.name}: {hit[1]} {1000 * hit[0]:.0f} mm apart on a stretch that has to stay straight")

    def _until(self, w, c, name, mark=None):
        D = c.franka if w == "franka" else c.heal
        tr = D[name]
        return tr, self.part(c, w, name), 0, tr.raw["idx"][mark] if mark else len(tr.raw["Q"]) - 1

    def _carry(self, w, c):
        """Arm w's paths up to the hand-over, as far as the other arm can be anywhere on its own meanwhile."""
        D = c.franka if w == "franka" else c.heal
        if w == "franka":
            return [self._until(w, c, "pick"), self._until(w, c, "meet", "stage") if "meet" in D else self._until(w, c, "stage")]
        return [self._until(w, c, "pick"), self._until(w, c, "roll", "near") if "roll" in D else self._until(w, c, "lift")]

    def cycle(self, c, i, only=None, old=None):
        """Mends the paths of Cycle c (assembly i) in place. only: just this arm's; old: the Cycle that is replaced while
        the run goes on. c.before: (boxes of Franka's drop i-1, was that way changed)."""
        if self.idle():
            return
        F, H = c.franka, c.heal
        turns = bool(self.cfg["fast"].get("turns")) and "stage" in F
        if only in (None, "franka"):
            if turns:                                               # HEAL stands where it is until Franka is at 'stage'
                self._franka(c, self.swept("heal", [(H["pick"], None, 0, 0)]), old)
            elif c.hold:
                self._franka(c, self._waiting(c), old)
            else:
                try:
                    self._franka(c, self.swept("heal", self._carry("heal", c)), old)
                except Blocked:
                    if old is not None or "roll" not in H:          # in a run nobody can tell HEAL to wait any more
                        raise
                    c.hold = True
                    self._franka(c, self._waiting(c), old)
        if only in (None, "heal"):
            before, changed = c.before or ([], False)
            if turns:
                other, new = self._at_stage(c), ()                  # that pose is the same with and without a detour
                self._heal(c, other, new, [k for k in ("pick", "lift", "push") if k in H])
                return
            other = self.swept("franka", self._carry("franka", c)) + before
            new = other if any("(detour)" in t.name for t in F.values()) or changed else ()
            names = [k for k in ("pick", "lift", "push", "roll") if k in H]
            if not c.hold:
                was = dict(H)
                try:
                    self._heal(c, other, new, names)
                    return
                except Blocked:
                    if only is not None and c.seen is not None or "roll" not in H or not new:
                        raise
                    H.update(was)
                    c.hold = True
            # the pick at the same time as Franka's; the way to the hand-over only when Franka stands at 'stage'
            self._heal(c, other, new, ["pick"])
            self._heal(c, self._at_stage(c), (), ["roll"])

    def _waiting(self, c):
        """HEAL with Cycle.hold while Franka goes to 'stage': its pick, and standing at the cap."""
        return self.swept("heal", [self._until("heal", c, "pick")])

    def _at_stage(self, c):
        name = "stage" if "stage" in c.franka else "meet"
        tr = c.franka[name]
        k = tr.raw["idx"].get("stage", len(tr.raw["Q"]) - 1)
        return self.swept("franka", [(tr, self.part(c, "franka", name), k, k)])

    def _franka(self, c, other, old):
        F, H, new = c.franka, c.heal, dict(c.franka)
        if "slide" in F:
            self.straight("franka", F["slide"], self.part(c, "franka", "slide"))
        for n in [k for k in ("pick", "stage", "meet") if k in F]:
            new[n] = self.mend("franka", F[n], self.part(c, "franka", n), other)
        last = H["roll" if "roll" in H else "push"]
        n = len(last.raw["Q"]) - 1
        part, stand = self.part(c, "franka", "drop"), self.swept("heal", [(last, None, n, n)])         # HEAL has let go
        was = old.franka["drop"] if old else None
        if was is None:
            new["drop"] = self.mend("franka", F["drop"], part, stand)
        else:                           # nobody can tell HEAL's next path about another way to the drop: the same or none
            new["drop"] = self.again(F["drop"], part, stand, was)
        if "park" in F:
            self.straight("franka", F["park"], None)
        F.update(new)

    def _heal(self, c, other, new, names):
        for n in names:
            if n == "push":
                self.straight("heal", c.heal[n], self.part(c, "heal", n))
            else:
                c.heal[n] = self.mend("heal", c.heal[n], self.part(c, "heal", n), other, new)

    def again(self, tr, part, other, was):
        """Franka's drop after its pick was planned again: along the way it had before."""
        if "(detour)" not in was.name:
            self.straight("franka", tr, part)
            return tr
        a, b = self.window("franka", tr) or (0, 0)
        la, lb = self.window("franka", was) or (0, 0)
        new = self.fit("franka", tr, a, b, was.raw["Q"][la:lb + 1], part, other)[0] if b > a and lb > la else None
        if new is None:
            raise Blocked(f"{tr.name}: the way to the drop would have to change during the run")
        return new

    def note(self, c, i):
        """(boxes of Franka's way to the drop, was it changed). A changed path of HEAL has to keep clear of it in any case,
        an unchanged one is looked at again only when the drop was changed."""
        if self.idle():
            self.drops[i] = [], False
            return
        self.drops[i] = self.swept("franka", [self._until("franka", c, "drop")]), "(detour)" in c.franka["drop"].name

    def home(self, paths, last=None):
        """Mends the two ways home (dict). last: number of the assembly they follow."""
        if self.idle():
            return paths
        z = lambda t: (t, None, 0, len(t.raw["Q"]) - 1)  # noqa: E731
        f0, h0 = paths["franka"], paths["heal"]
        f = self.mend("franka", f0, None, self.swept("heal", [z(h0)]))
        before, changed = self.drops.get(last) or ([], False)
        fs = self.swept("franka", [z(f)]) + before
        return dict(franka=f, heal=self.mend("heal", h0, None, fs, fs if f is not f0 or changed else ()))

    def say(self, log):
        for s in self.log:
            log("   " + s)
        self.log.clear()
