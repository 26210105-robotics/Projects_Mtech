"""DS coupling of the two arms for the fast cycle (sequence B, "rolling meet"). No ROS in here.

The DS math of ~/iitgn_assm (copied to ds_toolbox/) sets the PACE along paths that were planned and checked before
anything moved. It never changes the path itself, except for a correction of at most follow_max_m across the push.

  phase      each arm runs its path at s' = rate, 0 <= rate <= 1 (s in seconds of the planned timing). Never above 1, so
             joint speeds never exceed the checked plan and the slower arm is never held up by the coupling.
  temporal   progress of an arm = time left to the meeting. The arm that is ahead is slowed by the toolbox's clock law
             z' = -beta1 tanh(beta2 (z - z_c)), z_c = the slower arm (async_sync.update_z, "fast arm waits").
  gate       gamma = logistic_gate(rho) (spatio_temporal_helpers) of the measured nib / cap misalignment: HEAL goes past
             'near' only when Franka stands still and both parts are in line, and slows or stops when they leave it.
  spatial    relative pose nib -> cap against the planned one (spatial_coordination, T_AB0), which here slides along the
             push. HEAL follows the nib's measured sideways offset.

HEAL's own lag ALONG the push is left out of the gate on purpose: slowing down for it would hide the only sign of contact
there is (contact_stop_m)."""
from __future__ import annotations

from collections import deque

import numpy as np

from .ds_toolbox.spatial_coordination import _clip_vec, inv_T, se3_log
from .ds_toolbox.spatio_temporal_helpers import logistic_gate
from .trajectory import Tracker

DEFAULTS = dict(beta1=1.0, beta2=0.6, lead_margin_s=0.15, settle_s=0.35, lat_tol_m=0.0015, ang_tol_deg=1.0, gate_k=10.0,
                gate_open=0.9, gate_timeout_s=5.0, partner_timeout_s=0.3, follow_max_m=0.002, follow_tau_s=0.2,
                ramp_per_s=6.0)


def params(cfg) -> dict:
    return dict(DEFAULTS, **(cfg["fast"].get("ds") or {}))


def lead_rate(lead_s: float, beta1=1.0, beta2=0.6) -> float:
    """Pace of an arm that would reach the meeting lead_s earlier than the other one. Behind or level: 1."""
    return float(np.clip(1.0 - beta1 * np.tanh(beta2 * max(lead_s, 0.0)), 0.0, 1.0))


def alignment_gate(lat_m, ang_rad, p) -> float:
    rho = max(lat_m / p["lat_tol_m"], np.degrees(ang_rad) / p["ang_tol_deg"])
    return logistic_gate(rho, k=p["gate_k"], rho0=1.0)


def deviation(T, T_plan, point):
    """How far a held part's end (point, in the hand) is from its plan: (translation, rotation vector), world axes."""
    T, T0 = np.array(T, float), np.array(T_plan, float)
    point = np.asarray(point, float)
    A, A0 = T.copy(), T0.copy()
    A[:3, 3], A0[:3, 3] = T[:3, :3] @ point + T[:3, 3], T0[:3, :3] @ point + T0[:3, 3]
    e = se3_log(inv_T(A0) @ A, use_full=False)
    return A0[:3, :3] @ e[:3], A0[:3, :3] @ e[3:]


def across(v, d):
    """The part of v perpendicular to the push direction d."""
    return np.asarray(v, float) - (np.asarray(v, float) @ d) * d


class Board:
    """What the two arm processes tell each other 100 times a second: assembly, expected time of the meeting, how far the
    held part is from its planned hand-over pose, and when the joints were last read."""
    N = 9
    ROW = dict(franka=0, heal=1)

    def __init__(self, array):
        self.a = array
        with array.get_lock():
            array[:] = [-1.0] * (2 * self.N)

    @staticmethod
    def size():
        return 2 * Board.N

    def put(self, who, cycle, eta, stamp, dp=(np.nan,) * 3, rot=(np.nan,) * 3):
        k = self.ROW[who] * self.N
        with self.a.get_lock():
            self.a[k:k + self.N] = [float(cycle), float(eta), float(stamp), *map(float, dp), *map(float, rot)]

    def get(self, who):
        k = self.ROW[who] * self.N
        with self.a.get_lock():
            v = np.array(self.a[k:k + self.N])
        return dict(cycle=int(v[0]), eta=v[1], stamp=v[2], dp=v[3:6], rot=v[6:9])


class PhaseTracker(Tracker):
    """Tracker whose time runs at the pace the coupling asks for. sync(t, s, q) -> (rate, hold, sideways shift): hold is
    the phase that must not be passed yet (or None)."""

    def __init__(self, traj, v_lim, a_lim, lag, sync, jac, kp=3.0, ki=6.0, ki_end=6.0, ramp=6.0):
        super().__init__(traj, v_lim, a_lim, lag, kp=kp, ki=ki)
        self.sync, self.jac, self.ki_end, self.ramp = sync, jac, ki_end, ramp
        self.s, self.rate, self.t, self.t_end = 0.0, 1.0, None, None
        self.past_s = deque([(-1.0, 0.0)], maxlen=200)
        self.speed = np.abs(traj.qd).max(1)

    def _k(self, hold):
        """How fast the pace may change (1/s) without asking too much acceleration of the joints."""
        a, b = int(self.s / 0.01), int(min(self.s + 0.5, self.tr.T if hold is None else hold) / 0.01) + 2
        m = float(self.speed[min(a, len(self.speed) - 1):max(b, a + 1)].max(initial=0.0))
        return float(np.clip(0.6 * self.a_lim.min() / max(m, 1e-6), 1.0, self.ramp))

    def where(self, t):
        return self.s

    def over(self, t):
        return -1.0 if self.t_end is None else t - self.t_end

    def step(self, t, q):
        dt = 0.01 if self.t is None else float(np.clip(t - self.t, 0.0, 0.03))
        self.t = t
        want, hold, shift = self.sync(t, self.s, q)
        want = min(want, self.pace)                              # 0 while something is in the work area
        k = self._k(hold)
        if hold is not None:
            want = min(want, np.sqrt(2.0 * k * max(hold - self.s - self.rate * dt, 0.0)))
        self.rate = float(np.clip(want, self.rate - k * dt, self.rate + k * dt))
        self.s = min(self.s + self.rate * dt, self.tr.T)
        if hold is not None and self.s >= hold:
            self.s, self.rate = max(hold, self.past_s[-1][1]), 0.0
        if self.s >= self.tr.T and self.t_end is None:
            self.t_end = t
        self.past_s.append((t, self.s))
        ts, ss = zip(*self.past_s)
        q_ref, _ = self.tr.at(float(np.interp(t - self.lag, ts, ss)))
        _, qd = self.tr.at(self.s)
        if shift is not None and np.any(shift):
            J = self.jac(q)
            q_ref = q_ref + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.r_[shift, 0.0, 0.0, 0.0])
        self.e = q_ref - np.asarray(q, float)
        ended = self.over(t) > self.lag
        ki = self.ki_end if ended else self.ki if self.rate < 0.02 else 0.0
        # the push must not start with, or build up, a rest of extra push
        self.I = np.clip(self.I + ki * self.e * self.dt, -0.02, 0.02) if ki else self.I * 0.93
        return self._out((0.0 if self.t_end is not None else self.rate) * qd + self.kp * self.e + self.I)


class FrankaMeet:
    """Franka's pace from the lift to the hand-over: not past 'stage' before HEAL's hand is out of the tray."""

    def __init__(self, a, i, tr, clear, T_present, nib):
        self.a, self.i, self.tr, self.clear, self.p = a, i, tr, clear, params(a.cfg)
        self.T0, self.nib = T_present, nib
        self.first = None                                       # Event: set at 'stage', HEAL lifts its cap only then (Cycle.hold)
        a.after = lambda: deviation(a.world(a.q), T_present, nib)

    def __call__(self, t, s, q):
        a, p = self.a, self.p
        a.eta = a.now() + (self.tr.T - s) + p["settle_s"]
        o = a.board.get("heal")
        rate = 1.0
        if self.first is not None and s >= self.tr.marks["stage"] - 0.02:
            self.first.set()
        if self.first is not None and not self.first.is_set():
            return 1.0, self.tr.marks["stage"], None            # HEAL waits for this arm, so this one does not wait for HEAL
        if o["cycle"] == self.i:
            rate = lead_rate(o["eta"] - a.eta - p["lead_margin_s"], p["beta1"], p["beta2"])
        return rate, (None if self.clear.is_set() else self.tr.marks["stage"]), None


class HealRoll:
    """HEAL's pace from the lift to the end of the push: level with Franka up to 'near', past it only through the gate."""

    def __init__(self, a, i, tr, present, go, open_end, d, on_open):
        self.a, self.i, self.tr, self.present, self.go = a, i, tr, present, go
        self.pt, self.d, self.on_open, self.p = open_end, d, on_open, params(a.cfg)
        self.is_open, self.shut_since, self.shift, self.asked = False, None, np.zeros(3), False
        self.lat = self.ang = np.nan
        self.log = []
        self.first = None                                       # Event: no step before Franka stands at 'stage' (Cycle.hold)

    def __call__(self, t, s, q):
        a, p, m = self.a, self.p, self.tr.marks
        now = a.now()
        a.eta = now + max(m["near"] - s, 0.0)
        if self.first is not None and not self.first.is_set():
            return 0.0, 0.0, None
        o = a.board.get("franka")
        there = self.present.is_set() and o["cycle"] == self.i
        fresh = now - o["stamp"] < p["partner_timeout_s"]
        if there and fresh and np.all(np.isfinite(o["dp"])):
            want = _clip_vec(across(o["dp"], self.d), p["follow_max_m"])
            self.shift = self.shift + min(0.01 / p["follow_tau_s"], 1.0) * (want - self.shift)
            T0 = a.kin.fk(self.tr.at(a.tk_lagged(t))[0])
            dp, rot = deviation(a.world(q), T0, self.pt)
            self.lat = float(np.linalg.norm(across(dp - o["dp"], self.d)))
            self.ang = float(np.linalg.norm(rot - o["rot"]))
            g = alignment_gate(self.lat, self.ang, p)
        else:
            g = 0.0
        if not self.is_open:
            if s >= m["pre"] and there:
                if not self.asked:
                    self.asked = True
                    a.say(("ready", self.i))
                if self.go.is_set() and g > p["gate_open"]:
                    self.is_open, self.shut_since = True, None
                    self.on_open()
                    return g, None, self.shift
                if self.go.is_set():
                    self._shut(now, g)
            rate = 1.0
            if o["cycle"] == self.i and s >= m["approach"]:          # before that HEAL is leaving the tray: no waiting there
                rate = lead_rate(o["eta"] - a.eta - p["lead_margin_s"], p["beta1"], p["beta2"])
            return rate, m["near"], self.shift
        self.log.append((t, s, self.lat, self.ang, g))
        if g < 0.1:
            self._shut(now, g)
        else:
            self.shut_since = None
        return (0.0 if g < 0.1 else g), None, self.shift

    def _shut(self, now, g):
        self.shut_since = now if self.shut_since is None else self.shut_since
        if now - self.shut_since > self.p["gate_timeout_s"]:
            raise RuntimeError(f"push {self.i + 1}: pen and cap not in line ({self.lat * 1000:.1f} mm, "
                               f"{np.degrees(self.ang):.1f} deg) or no news from Franka. Nothing released")
