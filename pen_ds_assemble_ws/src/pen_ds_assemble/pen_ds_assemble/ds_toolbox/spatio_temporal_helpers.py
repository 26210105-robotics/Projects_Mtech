# spatio_temporal_helpers.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple


# -----------------------------
# Minimal PoseGoal protocol
# -----------------------------
class PoseGoalLike(Protocol):
    pos: Sequence[float]
    quat: Sequence[float]


# -----------------------------
# Small math helpers
# -----------------------------
def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def logistic_gate(rho: float, *, k: float = 10.0, rho0: float = 1.0) -> float:
    """
    γ(ρ) = 1 / (1 + exp(k(ρ - rho0)))

    Notes:
      - rho0: switch point in normalized units
      - k: sharpness
      - includes overflow protection for exp()
    """
    a = float(k) * (float(rho) - float(rho0))

    # exp(a) overflows for large +a; underflows for large -a.
    # These bounds are conservative and keep behavior identical in practice.
    if a > 60.0:
        return 0.0
    if a < -60.0:
        return 1.0

    return 1.0 / (1.0 + math.exp(a))


def smoothstep(x: float) -> float:
    """Smooth 0->1 with zero slope at ends. x is clamped to [0,1]."""
    x = _clamp01(float(x))
    return x * x * (3.0 - 2.0 * x)


def pos_error_norm(cur_pos: Sequence[float], goal_pos: Sequence[float]) -> float:
    """Euclidean position error norm."""
    dx = float(cur_pos[0]) - float(goal_pos[0])
    dy = float(cur_pos[1]) - float(goal_pos[1])
    dz = float(cur_pos[2]) - float(goal_pos[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


# -----------------------------
# Quaternion helpers
# -----------------------------
def quat_normalize(q: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, z, w = map(float, q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (x * inv, y * inv, z * inv, w * inv)


def quat_dot(q1: Sequence[float], q2: Sequence[float]) -> float:
    return (
        float(q1[0]) * float(q2[0])
        + float(q1[1]) * float(q2[1])
        + float(q1[2]) * float(q2[2])
        + float(q1[3]) * float(q2[3])
    )


def quat_angle_error_rad(cur_q: Sequence[float], goal_q: Sequence[float]) -> float:
    """
    Shortest-arc quaternion angular distance.
    Returns angle in [0, pi].
    """
    q1 = quat_normalize(cur_q)
    q2 = quat_normalize(goal_q)

    # shortest arc via abs(dot)
    d = abs(quat_dot(q1, q2))
    d = max(-1.0, min(1.0, d))
    return 2.0 * math.acos(d)


# -----------------------------
# Gate configs
# -----------------------------
@dataclass(frozen=True)
class DistanceGateConfig:
    R: float = 0.028       # 5 cm characteristic size
    eps: float = 1e-6
    k: float = 10.0
    rho0: float = 1.0     # switch at ~R*rho0


@dataclass(frozen=True)
class AngleGateConfig:
    theta0: float = math.radians(15.0)  # switch at 15 deg
    k: float = 10.0                      # sharpness
    eps: float = 1e-6


# -----------------------------
# Gates you will actually use
# -----------------------------
def gamma_pos_then_ori(
    *,
    curA: PoseGoalLike,
    goalA: PoseGoalLike,
    curB: PoseGoalLike,
    goalB: PoseGoalLike,
    cfg: DistanceGateConfig | None = None,
) -> float:
    """
    γ increases as position error becomes small.
    Use for: "converge position first, then orientation".

    Behavior:
      far from goal  => rho large => gamma ~ 0
      near goal      => rho small => gamma ~ 1
    """
    cfg = cfg or DistanceGateConfig()

    eA = pos_error_norm(curA.pos, goalA.pos)
    eB = pos_error_norm(curB.pos, goalB.pos)
    e = max(eA, eB)  # conservative for dual-arm

    rho = float(e) / float(cfg.R + cfg.eps)
    return _clamp01(logistic_gate(rho, k=cfg.k, rho0=cfg.rho0))


def gamma_ori_then_pos(
    *,
    curA: PoseGoalLike,
    goalA: PoseGoalLike,
    curB: PoseGoalLike,
    goalB: PoseGoalLike,
    cfg: AngleGateConfig | None = None,
) -> float:
    """
    γ increases as orientation error becomes small.
    Use for: "converge orientation first, then position".
    """
    cfg = cfg or AngleGateConfig()

    thA = quat_angle_error_rad(curA.quat, goalA.quat)
    thB = quat_angle_error_rad(curB.quat, goalB.quat)
    th = max(thA, thB)  # conservative

    rho = float(th) / float(cfg.theta0 + cfg.eps)
    return _clamp01(logistic_gate(rho, k=cfg.k, rho0=1.0))


def gamma_blend(*, g_pos: float, g_ori: float, w: float = 0.5) -> float:
    """
    Combine two gates (optional convenience).

    w=0 -> use g_pos only
    w=1 -> use g_ori only
    """
    w = _clamp01(float(w))
    return _clamp01((1.0 - w) * float(g_pos) + w * float(g_ori))
