"""Fast joint-space trajectories through Cartesian waypoints (no ROS in here).

  path      straight lines between the waypoints, corners rounded (no stop at a waypoint)
  IK        solved along the whole path before anything moves, so limits are checked first
  timing    as fast as the joint velocity / acceleration limits and the per-segment tip speed allow
  Tracker   velocity command = planned velocity + correction of the (lag-compensated) joint error
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ANG_M = 0.15            # 1 rad of rotation counts as this many metres of path


@dataclass
class Way:
    """r: corner radius (m) at this waypoint; v: tip speed limit (m/s) on the way to it."""
    name: str
    T: np.ndarray
    r: float = 0.0
    v: float | None = None


def _seg_len(A, B):
    ang = np.linalg.norm(Rot.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec())
    return max(float(np.linalg.norm(B[:3, 3] - A[:3, 3])), ANG_M * float(ang))


def _mix(A, B, u):
    T = np.eye(4)
    T[:3, 3] = (1 - u) * A[:3, 3] + u * B[:3, 3]
    w = Rot.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    T[:3, :3] = A[:3, :3] @ Rot.from_rotvec(u * w).as_matrix()
    return T


def sample_path(T0, ways, v_max, ds=0.004):
    """Poses along the rounded path. Returns (poses, speed cap at each, {waypoint name: sample index})."""
    P = [np.asarray(T0, float)]
    W = []
    for w in ways:                                  # a waypoint we are already at adds nothing
        if _seg_len(P[-1], w.T) > 1e-5:
            P.append(np.asarray(w.T, float))
            W.append(w)
    if not W:
        return [P[0], P[0]], np.array([v_max, v_max]), {w.name: 0 for w in ways}
    L = [_seg_len(P[i], P[i + 1]) for i in range(len(W))]
    cap = [min(v_max, w.v) if w.v else v_max for w in W]
    rad = [0.0] + [min(W[i].r, 0.45 * L[i], 0.45 * L[i + 1]) for i in range(len(W) - 1)] + [0.0]
    out, caps, idx = [P[0]], [cap[0]], {}
    for i in range(len(W)):
        a, b = rad[i] / L[i], 1.0 - rad[i + 1] / L[i]
        n = max(int(np.ceil((b - a) * L[i] / ds)), 1)
        for u in np.linspace(a, b, n + 1)[1:]:
            out.append(_mix(P[i], P[i + 1], u))
            caps.append(cap[i])
        idx[W[i].name] = len(out) - 1
        if i + 1 < len(W) and rad[i + 1] > 0:        # rounded corner: quadratic Bezier, position and rotation
            A, B, C = out[-1], P[i + 1], _mix(P[i + 1], P[i + 2], rad[i + 1] / L[i + 1])
            n = max(int(np.ceil(2 * rad[i + 1] / ds)), 4)
            for u in np.linspace(0, 1, n + 1)[1:]:
                out.append(_mix(_mix(A, B, u), _mix(B, C, u), u))
                caps.append(min(cap[i], cap[i + 1]))
            idx[W[i].name] = len(out) - 1 - n // 2
    return out, np.array(caps), idx


class Kin:
    """FK / Jacobian / IK of one KDL chain."""

    def __init__(self, chain, limits):
        import PyKDL as kdl
        self.kdl, self.chain, self.limits = kdl, chain, np.asarray(limits, float)
        self.n = chain.getNrOfJoints()
        self._f = kdl.ChainFkSolverPos_recursive(chain)
        self._j = kdl.ChainJntToJacSolver(chain)

    def _arr(self, q):
        a = self.kdl.JntArray(self.n)
        for i, v in enumerate(q):
            a[i] = float(v)
        return a

    def fk(self, q):
        F = self.kdl.Frame()
        self._f.JntToCart(self._arr(q), F)
        T = np.eye(4)
        T[:3, :3] = [[F.M[i, j] for j in range(3)] for i in range(3)]
        T[:3, 3] = [F.p[0], F.p[1], F.p[2]]
        return T

    def jac(self, q):
        J = self.kdl.Jacobian(self.n)
        self._j.JntToJac(self._arr(q), J)
        return np.array([[J[i, k] for k in range(self.n)] for i in range(6)])

    def err(self, q, T):
        F = self.fk(q)
        return np.r_[T[:3, 3] - F[:3, 3], F[:3, :3] @ Rot.from_matrix(F[:3, :3].T @ T[:3, :3]).as_rotvec()]

    def ik_step(self, q, T, posture=None):
        """IK near q. posture: for a 7-joint arm, drift slowly toward these joints without moving the tip."""
        q = np.array(q, float)
        for k in range(40):
            e = self.err(q, T)
            if np.linalg.norm(e[:3]) < 2e-6 and np.linalg.norm(e[3:]) < 2e-5 and k > 0:
                return q
            J = self.jac(q)
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
            dq = Ji @ e
            if posture is not None and self.n > 6 and k == 0:
                dq += (np.eye(self.n) - Ji @ J) @ (0.02 * (posture - q))
            m = np.abs(dq).max()
            q += dq * min(1.0, 0.2 / max(m, 1e-9))
        return None


@dataclass
class Traj:
    t: np.ndarray                # 100 Hz
    q: np.ndarray
    qd: np.ndarray
    marks: dict                  # waypoint name -> time
    T_end: np.ndarray            # tip pose at the end, in the robot base
    name: str = ""
    raw: dict | None = None      # the path before timing (retime), for detours

    @property
    def T(self):
        return float(self.t[-1])

    def at(self, t):
        t = min(max(t, 0.0), self.T)
        k = min(int(t / 0.01), len(self.t) - 2)
        u = (t - self.t[k]) / 0.01
        u = min(max(u, 0.0), 1.0)
        return (1 - u) * self.q[k] + u * self.q[k + 1], (1 - u) * self.qd[k] + u * self.qd[k + 1]


def _time(q, s, caps, vmax, amax):
    """Fastest speed profile along q(s) under joint velocity / acceleration limits. Returns the time of each sample."""
    q1 = np.gradient(q, s, axis=0)
    q2 = np.gradient(q1, s, axis=0)
    a1, a2 = np.abs(q1) + 1e-9, np.abs(q2)
    x = np.minimum((vmax / a1).min(1), caps) ** 2                       # x = (ds/dt)^2
    x = np.minimum(x, (0.6 * amax / (a2 + 1e-9)).min(1))
    x[0] = x[-1] = 0.0
    ds = np.diff(s)

    def acc(i, xi):
        return max(float(((amax - a2[i] * xi) / a1[i]).min()), 0.0)
    for i in range(1, len(x)):
        x[i] = min(x[i], x[i - 1] + 2 * ds[i - 1] * acc(i - 1, x[i - 1]))
    for i in range(len(x) - 2, -1, -1):
        x[i] = min(x[i], x[i + 1] + 2 * ds[i] * acc(i + 1, x[i + 1]))
    v = np.sqrt(x)
    return np.r_[0.0, np.cumsum(2 * ds / np.maximum(v[1:] + v[:-1], 1e-4))]


def build(kin: Kin, q0, ways, *, v_max, vmax, amax, margin=0.1, posture=None, smooth_s=0.12, name=""):
    """Trajectory from joints q0 through ways (poses in the robot base). ValueError when a pose is out of reach or
    within margin of a joint limit."""
    q0 = np.asarray(q0, float)
    Ts, caps, idx = sample_path(kin.fk(q0), ways, v_max)
    Q = [q0]
    lo, hi = kin.limits[:, 0] + margin, kin.limits[:, 1] - margin
    by_idx = sorted((i, n) for n, i in idx.items())
    for k, T in enumerate(Ts[1:], 1):
        q = kin.ik_step(Q[-1], T, posture)
        near = next((n for i, n in by_idx if i >= k), "end")
        if q is None:
            raise ValueError(f"{name}: no IK solution on the way to '{near}'")
        bad = [j + 1 for j in range(kin.n) if (q[j] < lo[j] and q[j] < q0[j] - 1e-3) or
               (q[j] > hi[j] and q[j] > q0[j] + 1e-3)]
        if bad:
            raise ValueError(f"{name}: joint(s) {bad} at/near the limit on the way to '{near}' "
                             f"(q = {np.round(q, 2).tolist()})")
        if np.abs(q - Q[-1]).max() > 0.25:
            raise ValueError(f"{name}: joints jump on the way to '{near}' (too close to a singular pose)")
        Q.append(q)
    Q = np.array(Q)
    s = np.r_[0.0, np.cumsum([max(_seg_len(Ts[i], Ts[i + 1]), 1e-6) for i in range(len(Ts) - 1)])]
    return retime(dict(Q=Q, s=s, caps=caps, idx=idx, vmax=np.asarray(vmax, float), amax=np.asarray(amax, float),
                       margin=margin, smooth_s=smooth_s), ways[-1].T, name)


def retime(raw, T_end, name=""):
    """Traj along the joint path raw['Q'] (s: its length, caps: tip speed limits, idx: waypoint name -> sample)."""
    Q, s, caps, idx, smooth_s = (raw[k] for k in ("Q", "s", "caps", "idx", "smooth_s"))
    # leave room for the feedback correction and the smoothing below
    t = _time(Q, s, caps, raw["vmax"], raw["amax"])
    n = max(int(np.ceil(t[-1] / 0.01)), 1)
    g = np.arange(n + 1) * 0.01
    R = np.column_stack([np.interp(g, t, Q[:, j]) for j in range(Q.shape[1])])
    w = max(int(smooth_s / 0.01) | 1, 1)                                 # moving average: no jump in acceleration
    ker = np.convolve(np.ones(w) / w, np.ones(max(w // 2, 1)) / max(w // 2, 1))
    m = max(len(ker) - 1, 1)
    pad = np.vstack([np.repeat(R[:1], m, 0), R, np.repeat(R[-1:], m, 0)])
    S = np.column_stack([np.convolve(pad[:, j], ker, "valid") for j in range(Q.shape[1])])
    shift = m * 0.005
    S = np.vstack([Q[:1], S, Q[-1:]])
    qd = np.gradient(S, 0.01, axis=0)
    qd[0] = qd[-1] = 0.0
    marks = {k: float(t[i] + shift + 0.01) for k, i in idx.items()}
    raw = dict(raw, t=t + shift + 0.01)                                  # when the arm is at each sample of Q
    return Traj(np.arange(len(S)) * 0.01, S, qd, marks, np.asarray(T_end, float), name, raw)


class Tracker:
    """Joint velocity commands that follow a Traj, then settle on its end.
    lag: the arm follows a velocity command this much later; the error is taken against the reference of then."""

    pace = 1.0                   # 0 .. 1 of the planned speed (fast.Drive.run: pause); t is then the time in the plan

    def __init__(self, traj: Traj, v_lim, a_lim, lag, kp=3.0, ki=6.0, dt=0.01):
        self.tr, self.lag, self.kp, self.ki, self.dt = traj, lag, kp, ki, dt
        self.v_lim, self.a_lim = np.asarray(v_lim, float), np.asarray(a_lim, float)
        self.last = np.zeros(traj.q.shape[1])
        self.I = np.zeros_like(self.last)
        self.e = np.zeros_like(self.last)

    def where(self, t):
        """How far along the plan (s of planned time)."""
        return t

    def over(self, t):
        """Seconds since the plan ended (negative: still running)."""
        return t - self.tr.T

    def step(self, t, q):
        _, qd = self.tr.at(t)
        if t > self.tr.T:
            qd = np.zeros_like(qd)
        q_ref, _ = self.tr.at(t - self.lag * self.pace)
        self.e = q_ref - np.asarray(q, float)
        if t > self.tr.T + self.lag:             # settling: the joints stick below a few mrad/s, so push harder
            self.I = np.clip(self.I + self.ki * self.e * self.dt, -0.02, 0.02)
        return self._out(self.pace * qd + self.kp * self.e + self.I)

    def next_pace(self, t, held, dt):
        """One step of the pace toward standstill (held) or full speed, as quick as the joints allow."""
        v = float(np.abs(self.tr.at(t)[1]).max())
        k = float(np.clip((1.2 if held else 0.4) * self.a_lim.min() / max(v, 1e-6), 1.0, 8.0))
        return max(self.pace - k * dt, 0.0) if held else min(self.pace + k * dt, 1.0)

    def _out(self, cmd):
        cmd = cmd / max(1.0, float((np.abs(cmd) / self.v_lim).max()))
        d = 1.6 * self.a_lim * self.dt
        self.last = self.last + np.clip(cmd - self.last, -d, d)
        return self.last.copy()

    def brake(self):
        """One step toward standstill."""
        return self._out(np.zeros_like(self.last))
