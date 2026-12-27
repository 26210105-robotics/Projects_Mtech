#!/usr/bin/env python3
"""
spatiotemporal_rigid_bimanual.py

Spatial + Temporal Coupling for Rigid Bimanual Grasp (Cartesian-only)

This module implements the framework we derived in the slides:

(1) Spatial coupling (rigid grasp geometry):
    - At grasp time t0, store constant attachments:
        ^V T_A0 = T_V(t0)^{-1} T_A(t0),   ^V T_B0 = T_V(t0)^{-1} T_B(t0)
      => desired hand poses always remain rigidly attached to the Virtual Object (VO):
        T_A*(t) = T_V(t) ^V T_A0,   T_B*(t) = T_V(t) ^V T_B0
      => desired relative pose is constant.

(2) Temporal coupling ("fast arm waits"):
    - Define tracking errors e_A, e_B to the rigid references.
    - Compute a team progress scalar alpha_c = min(alpha_A, alpha_B).
    - Gate the VO twist u_V = s(alpha_c) u_V_nom, so if one arm is stuck, VO motion slows/stops.

(3) Spatial hardening ("hard coordination"):
    - Maintain measured relative transform T_AB(t) = T_A^{-1} T_B close to stored T_AB0
    - Compute e_AB = Log( T_AB0^{-1} T_AB )
    - Apply equal-and-opposite correction u_c = -K_rel e_AB symmetrically:
        u_A <- u_A + 0.5 u_c
        u_B <- u_B - 0.5 u_c
      (optionally frame-consistent via adjoint mapping)

Design constraints:
  - Purely Cartesian coordination. No assumption about DLS/QP/IK details.
  - Outputs are WORLD-frame twists u_A, u_B.
  - Each robot maps u_i -> joint commands using any IK/controller.

Notes:
  - SE(3) Log map uses SO(3) log + J^{-1} p (full) by default.
    You can set use_full_se3_log=False to use a practical decoupled [p_err; so3_err].
  - Safety: twist saturation on VO and on relative correction.
  - Policy: optional translation/rotation blending (position-only / orientation-only / blended).

Author: (generated for Debojit Das)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Union

import numpy as np


# =============================================================================
# Small numeric utilities
# =============================================================================

_EPS = 1e-12


def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def smoothstep(p: float) -> float:
    """C^1 smooth ramp from 0->1 on [0,1]."""
    p = clamp(p, 0.0, 1.0)
    return (3.0 * p * p) - (2.0 * p * p * p)


def _clip_vec(v: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip a vector by its norm."""
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if max_norm <= 0.0 or n <= max_norm:
        return v
    return (max_norm / max(n, 1e-12)) * v


def clip_twist(u: np.ndarray, v_max: float, w_max: float) -> np.ndarray:
    """Clip a 6D twist [v; w] by separate norms for linear/angular parts."""
    u = np.asarray(u, dtype=float).reshape(6)
    v = _clip_vec(u[:3], v_max)
    w = _clip_vec(u[3:], w_max)
    return np.hstack([v, w]).astype(float)


# =============================================================================
# Quaternion helpers (xyzw)
# =============================================================================

def q_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < _EPS:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return q / n


def q_conj(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float).reshape(4)
    return np.array([-x, -y, -z, w], dtype=float)


def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Quaternion product (xyzw). Returns q = q1 ⊗ q2."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=float).reshape(4)
    x2, y2, z2, w2 = np.asarray(q2, dtype=float).reshape(4)
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=float)


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """Rotation matrix from quaternion (xyzw)."""
    q = q_normalize(q)
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz),     2 * (xy - wz),     2 * (xz + wy)],
        [    2 * (xy + wz), 1 - 2 * (xx + zz),     2 * (yz - wx)],
        [    2 * (xz - wy),     2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=float)


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """Quaternion (xyzw) from rotation matrix."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    return q_normalize(np.array([x, y, z, w], dtype=float))


# =============================================================================
# Lie algebra helpers: so(3), se(3)
# =============================================================================

def skew(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = np.asarray(w, dtype=float).reshape(3)
    return np.array([
        [0.0, -wz,  wy],
        [wz,  0.0, -wx],
        [-wy, wx,  0.0],
    ], dtype=float)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Log map of SO(3): returns axis-angle phi (3,), ||phi|| = angle."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    cos_th = clamp((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(cos_th))
    if th < 1e-9:
        return np.zeros(3, dtype=float)
    w_hat = (R - R.T) / (2.0 * np.sin(th))
    return th * np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]], dtype=float)


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exp map of SO(3): axis-angle phi -> rotation matrix."""
    phi = np.asarray(phi, dtype=float).reshape(3)
    th = float(np.linalg.norm(phi))
    if th < 1e-9:
        return np.eye(3, dtype=float)
    a = phi / th
    A = skew(a)
    return np.eye(3, dtype=float) + np.sin(th) * A + (1.0 - np.cos(th)) * (A @ A)


def left_jacobian_SO3_inv(phi: np.ndarray) -> np.ndarray:
    """Inverse of the SO(3) left Jacobian."""
    phi = np.asarray(phi, dtype=float).reshape(3)
    th = float(np.linalg.norm(phi))
    if th < 1e-9:
        return np.eye(3, dtype=float)
    A = skew(phi)
    th2 = th * th
    half = 0.5 * th
    cot_half = np.cos(half) / max(np.sin(half), 1e-12)
    return (
        np.eye(3, dtype=float)
        - 0.5 * A
        + (1.0 / th2) * (1.0 - half * cot_half) * (A @ A)
    )


def se3_log(T: np.ndarray, use_full: bool = True) -> np.ndarray:
    """
    Log map of SE(3): returns 6D vector [rho; phi].
    If use_full=False: returns practical decoupled [p; so3_log(R)].
    """
    T = np.asarray(T, dtype=float).reshape(4, 4)
    R = T[:3, :3]
    p = T[:3, 3]
    phi = so3_log(R)
    if not use_full:
        return np.hstack([p, phi]).astype(float)
    rho = left_jacobian_SO3_inv(phi) @ p
    return np.hstack([rho, phi]).astype(float)


def inv_T(T: np.ndarray) -> np.ndarray:
    """Inverse of an SE(3) matrix."""
    T = np.asarray(T, dtype=float).reshape(4, 4)
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4, dtype=float)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build SE(3) matrix from R (3x3) and p (3,)."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def adjoint(T: np.ndarray) -> np.ndarray:
    """Adjoint matrix Ad_T ∈ R^{6x6} for SE(3) transform T."""
    T = np.asarray(T, dtype=float).reshape(4, 4)
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=float)
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[:3, 3:] = skew(p) @ R
    return Ad


# =============================================================================
# Parameter dataclasses
# =============================================================================

@dataclass
class Gains:
    # Nominal VO DS gains
    Kp_pos: float = 2.0
    Kp_ori: float = 2.0

    # Local tracking gains (per-arm)
    K_track_A: float = 4.0
    K_track_B: float = 4.0

    # Relative constraint correction gain
    K_rel: float = 2.0


@dataclass
class GateConfig:
    # Team gate s(alpha_c): choose smoothstep(alpha_c) or alpha_c directly
    use_smoothstep: bool = True
    # "wait for slowest": alpha_c = min(alpha_A, alpha_B) else average
    use_min: bool = True
    # Lower bound to avoid full freeze (set 0.0 if you want full stop allowed)
    s_min: float = 0.0
    # Tracking tolerance for gating (6D error norm units).
    # If ||e|| >= eps_tol => alpha = 0 (VO stops). If ||e|| = 0 => alpha = 1.
    eps_tol: float = 0.01  # tune: e.g., 0.05–0.20 depending on your log scaling



@dataclass
class Limits:
    """Twist saturation limits (WORLD frame)."""
    v_max: float = 2.25
    w_max: float = 2.75
    # Bound relative correction separately
    v_rel_max: float = 2.15
    w_rel_max: float = 2.50


@dataclass
class Mode:
    """Runtime channel enables."""
    move_pos: bool = True
    move_ori: bool = True
    # If True: freeze VO motion (u_V=0) but keep constraint correction active
    constraint_only: bool = False


@dataclass
class Policy:
    """
    VO channel-gating policy.

      - "no_gating":
          VO translation and VO rotation are both active from the start.

      - "pos_converge_then_ori":
          VO translation is active from the start, while VO rotation is unlocked
          only after the VO position error becomes small.

      - "ori_converge_then_pos":
          VO rotation is active from the start, while VO translation is unlocked
          only after the VO orientation error becomes small.
    """
    name: str = "no_gating"

    # Position gate tolerance [m]
    pos_tol: float = 0.02

    # Orientation gate tolerance [rad], default 5 degrees
    ori_tol: float = 5.0 * np.pi / 180.0

    # Logistic gate parameters
    k: float = 10.0
    rho0: float = 1.0

# =============================================================================
# Main controller class
# =============================================================================

Telemetry = Dict[str, Union[np.ndarray, float]]


class SpatialTemporalRigidBimanual:
    """
    Cartesian-only coordination layer for spatial + temporal coupling.

    Outputs:
      - u_A, u_B : WORLD-frame twists (6,) each.

    Key state:
      - VO pose: (xi_V, q_V) in world
      - Locked attachments: ^V T_A0, ^V T_B0
      - Desired constant relative transform: T_AB0
    """

    def __init__(
        self,
        gains: Gains = Gains(),
        gate: GateConfig = GateConfig(),
        limits: Limits = Limits(),
        mode: Mode = Mode(),
        policy: Policy = Policy(),
        use_full_se3_log: bool = True,
        use_adjoint_distribution: bool = False,
    ):
        self.g = gains
        self.gate = gate
        self.lim = limits
        self.mode = mode
        self.policy = policy

        self.use_full_log = bool(use_full_se3_log)
        self.use_adjoint_distribution = bool(use_adjoint_distribution)

        # ---- VO state (world) ----
        self.xi_V = np.zeros(3, dtype=float)
        self.q_V = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

        # ---- VO goal (world) ----
        self.goal_xi: Optional[np.ndarray] = None
        self.goal_q: Optional[np.ndarray] = None

        # ---- Grasp lock ----
        self._locked: bool = False
        self.T_VA0: Optional[np.ndarray] = None    # ^V T_A0
        self.T_VB0: Optional[np.ndarray] = None    # ^V T_B0
        self.T_AB0: Optional[np.ndarray] = None    # desired inter-hand transform

        # ---- Progress baselines ----
        self._epsA0: Optional[float] = None
        self._epsB0: Optional[float] = None
        self._d_goal0: Optional[float] = None

        # ---- Telemetry ----
        self.last: Telemetry = {}

    # -------------------------------------------------------------------------
    # Public configuration
    # -------------------------------------------------------------------------

    def set_virtual_object_pose(self, xi: np.ndarray, q: np.ndarray) -> None:
        self.xi_V = np.asarray(xi, dtype=float).reshape(3).copy()
        self.q_V = q_normalize(np.asarray(q, dtype=float).reshape(4))

    def set_goal(self, xi_goal: np.ndarray, q_goal: np.ndarray) -> None:
        self.goal_xi = np.asarray(xi_goal, dtype=float).reshape(3).copy()
        self.goal_q = q_normalize(np.asarray(q_goal, dtype=float).reshape(4))
        self._d_goal0 = None  # reset goal-progress baseline

    def set_mode(self, move_pos: bool = True, move_ori: bool = True, constraint_only: bool = False) -> None:
        self.mode.move_pos = bool(move_pos)
        self.mode.move_ori = bool(move_ori)
        self.mode.constraint_only = bool(constraint_only)
        
    def set_policy(
        self,
        name: str,
        blended_start: float = 0.0,   # kept only for backward-compatible calls; unused now
        *,
        pos_tol: Optional[float] = None,
        ori_tol_deg: Optional[float] = None,
        k: Optional[float] = None,
        rho0: Optional[float] = None,
    ) -> None:
        assert name in {"no_gating", "pos_converge_then_ori", "ori_converge_then_pos"}

        self.policy.name = name

        if pos_tol is not None:
            self.policy.pos_tol = float(pos_tol)

        if ori_tol_deg is not None:
            self.policy.ori_tol = float(ori_tol_deg) * np.pi / 180.0

        if k is not None:
            self.policy.k = float(k)

        if rho0 is not None:
            self.policy.rho0 = float(rho0)

    def lock_grasp(self, T_A: np.ndarray, T_B: np.ndarray, T_V: Optional[np.ndarray] = None) -> None:
        """
        Lock grasp geometry at time t0.

        - stores ^V T_A0, ^V T_B0 relative to current VO pose
        - stores T_AB0 = T_A^{-1} T_B for relative hardening
        """
        T_A = np.asarray(T_A, dtype=float).reshape(4, 4)
        T_B = np.asarray(T_B, dtype=float).reshape(4, 4)

        if T_V is None:
            T_V = make_T(quat_to_R(self.q_V), self.xi_V)
        else:
            T_V = np.asarray(T_V, dtype=float).reshape(4, 4)

        self.T_VA0 = inv_T(T_V) @ T_A
        self.T_VB0 = inv_T(T_V) @ T_B
        self.T_AB0 = inv_T(T_A) @ T_B


        self._locked = True
        self._epsA0 = None
        self._epsB0 = None
        self.last.clear()

    # -------------------------------------------------------------------------
    # Core building blocks (match slides)
    # -------------------------------------------------------------------------

    def _rigid_references(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute T_V, T_A*(t), T_B*(t)."""
        if not self._locked or self.T_VA0 is None or self.T_VB0 is None:
            raise RuntimeError("Grasp not locked. Call lock_grasp(...) first.")
        T_V = make_T(quat_to_R(self.q_V), self.xi_V)
        T_A_star = T_V @ self.T_VA0
        T_B_star = T_V @ self.T_VB0
        return T_V, T_A_star, T_B_star

    def _tracking_errors(self, T_A: np.ndarray, T_B: np.ndarray, T_A_star: np.ndarray, T_B_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """e_A = Log(T_A^{-1} T_A*), e_B = Log(T_B^{-1} T_B*)."""
        e_A = se3_log(inv_T(T_A) @ T_A_star, use_full=self.use_full_log)
        e_B = se3_log(inv_T(T_B) @ T_B_star, use_full=self.use_full_log)
        self.last["e_A_norm"] = float(np.linalg.norm(e_A))
        self.last["e_B_norm"] = float(np.linalg.norm(e_B))
        return e_A, e_B

    def _team_gate_from_errors(self, e_A: np.ndarray, e_B: np.ndarray) -> float:
        """
        Implements Slide-5 gate:
          alpha_i = clip(1 - ||e_i||/||e_i(t0)||, 0,1)
          alpha_c = min(alpha_A, alpha_B)
          s = smoothstep(alpha_c)
        """
        epsA = float(np.linalg.norm(e_A))
        epsB = float(np.linalg.norm(e_B))

        eps_tol = float(max(self.gate.eps_tol, 1e-6))

        alpha_A = clamp(1.0 - (epsA / eps_tol), 0.0, 1.0)
        alpha_B = clamp(1.0 - (epsB / eps_tol), 0.0, 1.0)



        alpha_c = min(alpha_A, alpha_B) if self.gate.use_min else 0.5 * (alpha_A + alpha_B)

        s = smoothstep(alpha_c) if self.gate.use_smoothstep else alpha_c
        s = max(self.gate.s_min, s)

        # telemetry
        self.last["epsA"] = epsA
        self.last["epsB"] = epsB
        self.last["alpha_A"] = alpha_A
        self.last["alpha_B"] = alpha_B
        self.last["alpha_c"] = alpha_c
        self.last["s_team"] = s

        return float(s)


    def _goal_progress(self) -> float:
        """
        VO->goal progress p(t) in [0,1], used only for policy blending:
          p = 1 - ||goal_xi - xi_V|| / ||goal_xi - xi_V(t0)||
        """
        if self.goal_xi is None:
            return 0.0
        d = float(np.linalg.norm(self.goal_xi - self.xi_V))
        if self._d_goal0 is None:
            self._d_goal0 = max(d, 1e-6)
        p = 1.0 - (d / self._d_goal0)
        p = float(clamp(p, 0.0, 1.0))
        self.last["p_goal"] = p
        return p
    
    def _logistic_gate(self, rho: float) -> float:
        """
        Smooth gate:
            gamma = 1 / (1 + exp(k (rho - rho0)))

        If rho is large, gamma is near 0.
        If rho is small, gamma is near 1.
        """
        a = self.policy.k * (float(rho) - self.policy.rho0)
        a = float(np.clip(a, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(a)))

    def _policy_intensities(self, p_goal: float) -> Tuple[float, float]:
        """
        Returns (s_p, s_q) in [0,1] controlling VO translation and VO rotation.

        no_gating:
            s_p = 1, s_q = 1

        pos_converge_then_ori:
            s_p = 1, s_q = gamma(position error)

        ori_converge_then_pos:
            s_p = gamma(orientation error), s_q = 1
        """

        if self.policy.name == "no_gating":
            s_p, s_q = 1.0, 1.0

        elif self.policy.name == "pos_converge_then_ori":
            if self.goal_xi is None:
                gamma_q = 1.0
                rho_p = 0.0
                e_p = 0.0
            else:
                e_p = float(np.linalg.norm(self.goal_xi - self.xi_V))
                rho_p = e_p / max(float(self.policy.pos_tol), 1e-9)
                gamma_q = self._logistic_gate(rho_p)

            s_p, s_q = 1.0, gamma_q

            self.last["spatial_gate_error_pos"] = float(e_p)
            self.last["spatial_gate_rho_pos"] = float(rho_p)
            self.last["gamma_pos_converge_then_ori"] = float(gamma_q)

        elif self.policy.name == "ori_converge_then_pos":
            if self.goal_q is None:
                gamma_p = 1.0
                rho_q = 0.0
                e_q = 0.0
            else:
                R_cur = quat_to_R(self.q_V)
                R_des = quat_to_R(self.goal_q)
                phi = so3_log(R_des @ R_cur.T)
                e_q = float(np.linalg.norm(phi))
                rho_q = e_q / max(float(self.policy.ori_tol), 1e-9)
                gamma_p = self._logistic_gate(rho_q)

            s_p, s_q = gamma_p, 1.0

            self.last["spatial_gate_error_ori"] = float(e_q)
            self.last["spatial_gate_rho_ori"] = float(rho_q)
            self.last["gamma_ori_converge_then_pos"] = float(gamma_p)

        else:
            raise ValueError(f"Unknown VO policy: {self.policy.name}")

        # Apply mode toggles
        if not self.mode.move_pos:
            s_p = 0.0
        if not self.mode.move_ori:
            s_q = 0.0

        self.last["s_p"] = float(s_p)
        self.last["s_q"] = float(s_q)
        self.last["vo_policy"] = self.policy.name

        return float(s_p), float(s_q)

    def _nominal_vo_twist_split(self) -> Tuple[np.ndarray, np.ndarray]:
        """Nominal DS for the VO toward the goal: v_nom, w_nom in WORLD."""
        if self.goal_xi is None or self.goal_q is None:
            return np.zeros(3, dtype=float), np.zeros(3, dtype=float)

        v_nom = self.g.Kp_pos * (self.goal_xi - self.xi_V)

        R_cur = quat_to_R(self.q_V)
        R_des = quat_to_R(self.goal_q)
        phi = so3_log(R_des @ R_cur.T)          # axis-angle in WORLD (left multiply convention)
        w_nom = self.g.Kp_ori * phi

        return v_nom.astype(float), w_nom.astype(float)

    def _compute_vo_twist(self, e_A: np.ndarray, e_B: np.ndarray) -> np.ndarray:
        """
        VO twist u_V = s_team * [s_p v_nom; s_q w_nom], with saturation.
        If constraint_only: u_V := 0 (but u_c still active).
        """
        s_team = self._team_gate_from_errors(e_A, e_B)
        p_goal = self._goal_progress()
        s_p, s_q = self._policy_intensities(p_goal)
        v_nom, w_nom = self._nominal_vo_twist_split()

        v = (s_team * s_p) * v_nom
        w = (s_team * s_q) * w_nom
        u_V = np.hstack([v, w]).astype(float)

        if self.mode.constraint_only:
            u_V[:] = 0.0

        u_V = clip_twist(u_V, self.lim.v_max, self.lim.w_max)

        self.last["u_V_v_norm"] = float(np.linalg.norm(u_V[:3]))
        self.last["u_V_w_norm"] = float(np.linalg.norm(u_V[3:]))
        self.last["u_V_norm"] = float(np.linalg.norm(u_V))
        return u_V

    def _vo_to_hand_feedforward(self, u_V: np.ndarray, T_A_star: np.ndarray, T_B_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Slide-4 rigid-body mapping (WORLD):
          u_i* = [ v_V + w_V × r_i ; w_V ], r_i = p_i* - xi_V
        """
        u_V = np.asarray(u_V, dtype=float).reshape(6)
        v_V, w_V = u_V[:3], u_V[3:]
        pA_star = T_A_star[:3, 3]
        pB_star = T_B_star[:3, 3]

        rA = pA_star - self.xi_V
        rB = pB_star - self.xi_V

        uA_star = np.hstack([v_V + np.cross(w_V, rA), w_V]).astype(float)
        uB_star = np.hstack([v_V + np.cross(w_V, rB), w_V]).astype(float)
        return uA_star, uB_star

    def _relative_correction(self, T_A: np.ndarray, T_B: np.ndarray) -> np.ndarray:
        """
        Spatial hardening:
          e_AB = Log( T_AB0^{-1} (T_A^{-1} T_B) )
          u_c  = -K_rel e_AB
        Returns WORLD twist (practical), then saturates with (v_rel_max, w_rel_max).
        """
        if self.T_AB0 is None:
            return np.zeros(6, dtype=float)

        T_AB = inv_T(T_A) @ T_B
        T_err = inv_T(self.T_AB0) @ T_AB
        e_AB = se3_log(T_err, use_full=self.use_full_log)
        e_AB_w = adjoint(T_A) @ e_AB
        u_c = -self.g.K_rel * e_AB_w
        u_c = clip_twist(u_c, self.lim.v_rel_max, self.lim.w_rel_max)

        self.last["e_AB_norm"] = float(np.linalg.norm(e_AB))
        self.last["u_c_norm"] = float(np.linalg.norm(u_c))
        return u_c.astype(float)

    def _integrate_vo(self, u_V: np.ndarray, dt: float) -> None:
        """
        Integrate VO pose (WORLD twist):
          xi <- xi + v dt
          q  <- Exp(w dt) ⊗ q
        """
        u_V = np.asarray(u_V, dtype=float).reshape(6)
        v, w = u_V[:3], u_V[3:]
        dt = float(dt)

        self.xi_V = self.xi_V + v * dt

        phi = w * dt
        th = float(np.linalg.norm(phi))
        if th < 1e-10:
            dq = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        else:
            axis = phi / th
            dq = np.hstack([np.sin(0.5 * th) * axis, np.cos(0.5 * th)]).astype(float)

        self.q_V = q_normalize(q_mul(dq, self.q_V))

    # -------------------------------------------------------------------------
    # Main step()
    # -------------------------------------------------------------------------

    def step(self, T_A: np.ndarray, T_B: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        One control cycle. Returns WORLD twists (u_A, u_B).
        """
        if not self._locked:
            raise RuntimeError("Grasp not locked. Call lock_grasp(...) first.")

        T_A = np.asarray(T_A, dtype=float).reshape(4, 4)
        T_B = np.asarray(T_B, dtype=float).reshape(4, 4)

        # --- Slide-3: Rigid references from VO ---
        _, T_A_star, T_B_star = self._rigid_references()

        # --- Slide-5: Errors to the rigid references ---
        e_A, e_B = self._tracking_errors(T_A, T_B, T_A_star, T_B_star)

        # --- Slide-5: Temporal coupling -> gated VO twist ---
        u_V = self._compute_vo_twist(e_A, e_B)

        # --- Slide-4: Feedforward rigid-body map ---
        uA_star, uB_star = self._vo_to_hand_feedforward(u_V, T_A_star, T_B_star)
        
        # after computing e_A, e_B:
        e_A_w = adjoint(T_A) @ e_A
        e_B_w = adjoint(T_B) @ e_B

        # --- Slide-7: Local tracking feedback ---
        u_A = uA_star + self.g.K_track_A * e_A_w
        u_B = uB_star + self.g.K_track_B * e_B_w

        # --- Slide-8/9: Spatial hardening correction u_c ---

        # Simple symmetric split in WORLD (recommended first; consistent with how u_c is computed)
        # --- Slide-8/9: Spatial hardening correction u_c ---
        u_c = self._relative_correction(T_A, T_B)

        # CORRECT symmetric split so that (u_B - u_A) gets +u_c
        u_A = u_A - 0.5 * u_c
        u_B = u_B + 0.5 * u_c



        # --- Safety: clip final arm twists ---
        u_A = clip_twist(u_A, self.lim.v_max, self.lim.w_max)
        u_B = clip_twist(u_B, self.lim.v_max, self.lim.w_max)

        self.last["u_A_norm"] = float(np.linalg.norm(u_A))
        self.last["u_B_norm"] = float(np.linalg.norm(u_B))

        # --- Integrate VO using gated twist (keeps references consistent) ---
        self._integrate_vo(u_V, dt)

        return u_A.astype(float), u_B.astype(float)








