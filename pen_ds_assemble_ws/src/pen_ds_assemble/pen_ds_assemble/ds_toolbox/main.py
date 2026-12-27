#!/usr/bin/env python3
from __future__ import annotations

"""
dynamical_system_toolbox/main.py

Mathematical unifier for the full bimanual DS equation:

  (term-1 + term-2) are produced by async_sync.py synchronizers
  (term-3)          is produced by coordination.py CoordinationDS

This file:
- imports async_sync.py + coordination.py
- computes a shared consensus clock
- updates internal z (pos + ori)
- returns final twists for both arms:
    v_i, w_i = (async+temporal) + tau_vo * (spatial/virtual-object)

No ROS dependencies.

GAMMA SUPPORT (aligned with your bridge fix):
- taus may contain the token "gamma"
- gamma(t) is computed each step using gamma_pos_then_ori(curA,goalA,curB,goalB)
- any "gamma" tau is resolved to numeric gamma(t) each step and pushed into BOTH DS blocks
- the shared clock masking m_rot uses gamma ONLY when (tau_sq AND tau_cq) are both "gamma" for that arm
  (same rule as your bridge)

UPDATED (Quality-of-life / "just call main.py"):
- If coordination_ds is provided and has a Virtual Object DS enabled,
  UnifiedBimanualDS.step() can:
    * update the VO state internally each step (optional)
    * fetch (xi_V_star, q_V_star) internally (unless caller overrides)
  so the caller no longer needs to call coordination_ds manually.
"""

from dataclasses import dataclass

from typing import List, Optional, Tuple, Sequence, Union
import numpy as np

from .async_sync import (
    CoupledDSSynchronizer,
    CoupledDSOrientationSynchronizer,
    build_consensus_clock,
)

from .spatial_coordination import SpatialTemporalRigidBimanual
from .spatio_temporal_helpers import gamma_pos_then_ori, gamma_ori_then_pos



# ---------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------

GateScalar = Union[float, int, str]  # numeric or "gamma"


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

def _as3(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.shape[0] != 3:
        raise ValueError(f"Expected 3-vector, got {a.shape}")
    return a


def _as4(q) -> np.ndarray:
    a = np.asarray(q, dtype=float).reshape(-1)
    if a.shape[0] != 4:
        raise ValueError(f"Expected quaternion xyzw (4,), got {a.shape}")
    return a


def _R_from_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float).reshape(4, 4)
    return T[:3, :3]

def _p_from_T(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float).reshape(4, 4)
    return T[:3, 3].copy()

def _T_from_pR(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = _as3(p)
    return T


def _zeros3() -> np.ndarray:
    return np.zeros(3, dtype=float)


def _is_gamma_token(x) -> bool:
    return isinstance(x, str) and x.strip().lower() == "gamma"


def _tau_to_float(x) -> float:
    """Convert numeric/string tau to float. Raises if x is 'gamma'."""
    if _is_gamma_token(x):
        raise ValueError("tau is 'gamma' token, cannot convert to float directly")
    if isinstance(x, str):
        return float(x.strip())
    return float(x)


def _resolve_tau(x: GateScalar, *, gamma: float) -> float:
    """Resolve tau which can be numeric OR token 'gamma'."""
    if _is_gamma_token(x):
        return float(gamma)
    return _tau_to_float(x)


def _broadcast_2_gate(x, name: str) -> List[GateScalar]:
    """
    Convert scalar/token or len-2 sequence into len-2 list (DS order [B, A]).
    Unlike a plain float broadcast, this preserves tokens like "gamma".
    """
    if x is None:
        return [0.0, 0.0]
    if isinstance(x, (list, tuple, np.ndarray)):
        if len(x) != 2:
            raise ValueError(f"{name} must be length 2 ([B,A]); got {len(x)}")
        return [x[0], x[1]]
    return [x, x]


def _enabled_any(a: GateScalar, b: GateScalar, *, eps: float = 1e-12) -> bool:
    """Channel enabled if any tau is nonzero OR token."""
    if _is_gamma_token(a) or _is_gamma_token(b):
        return True
    try:
        return (abs(_tau_to_float(a)) > eps) or (abs(_tau_to_float(b)) > eps)
    except Exception:
        # safest: treat unknown formats as enabled
        return True


def _enabled_pair(a: GateScalar, b: GateScalar) -> bool:
    """Gamma-pair rule: ONLY if both are 'gamma' tokens."""
    return _is_gamma_token(a) and _is_gamma_token(b)

def _gamma_tokens_present(vals) -> bool:
    return any(_is_gamma_token(v) for v in vals)

def _infer_gamma_source(taus: "Taus") -> str:
    """
    Decide which error channel drives gamma(t), based on where the
    'gamma' token appears in the temporal taus (mirrors VO policy
    inference in the bridge: the tagged channel is GATED, the other
    channel DRIVES the gate).
    """
    pos_has_gamma = _gamma_tokens_present(taus.tau_sp) or _gamma_tokens_present(taus.tau_cp)
    ori_has_gamma = _gamma_tokens_present(taus.tau_sq) or _gamma_tokens_present(taus.tau_cq)

    if pos_has_gamma and not ori_has_gamma:
        return "ori_then_pos"
    if ori_has_gamma and not pos_has_gamma:
        return "pos_then_ori"
    if pos_has_gamma and ori_has_gamma:
        print(
            "[Gamma] WARNING: 'gamma' token found in BOTH position and orientation "
            "temporal taus. Ambiguous; falling back to gamma_pos_then_ori."
        )
        return "pos_then_ori"
    return "pos_then_ori"  # no gamma anywhere; direction irrelevant

# ---------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------

@dataclass
class Taus:
    # per-arm taus (DS order [B, A]) - these can include "gamma" tokens
    tau_sp: List[GateScalar]    # position async/uncoordinated gate
    tau_cp: List[GateScalar]    # position coupled/temporal gate
    tau_sq: List[GateScalar]    # orientation async/uncoordinated gate
    tau_cq: List[GateScalar]    # orientation coupled/temporal gate
    tau_vo_p: List[GateScalar]  # position spatial/VO gate
    tau_vo_q: List[GateScalar]  # orientation spatial/VO gate


class UnifiedBimanualDS:
    """
    Unifies:
      - async_sync.CoupledDSSynchronizer             -> (term-1 + term-2) position
      - async_sync.CoupledDSOrientationSynchronizer  -> (term-1 + term-2) orientation
      - coordination.CoordinationDS                  -> (term-3) spatial/virtual-object

    DS ordering: index 0 = B, index 1 = A  (matches your bridge)
    """

    def __init__(
        self,
        *,
        # --- initial start/goal for position (len-2 lists in DS order [B,A]) ---
        x_start_list: List[np.ndarray],
        x_goal_list: List[np.ndarray],
        q_start_list: List[np.ndarray],
        q_goal_list: List[np.ndarray],

        # --- synchronizer gains ---
        pos_beta1: float = 4.0,
        pos_beta2: float = 0.1,
        pos_A_gain: float = 5.0,
        ori_beta1: float = 0.2,
        ori_beta2: float = 0.5,
        ori_A_gain: float = 3.0,

        # --- taus (can be numeric OR "gamma") ---
        tau_sp: Sequence[GateScalar] | GateScalar = (1.0, 1.0),
        tau_cp: Sequence[GateScalar] | GateScalar = (0.0, 0.0),
        tau_sq: Sequence[GateScalar] | GateScalar = (1.0, 1.0),
        tau_cq: Sequence[GateScalar] | GateScalar = (0.0, 0.0),
        tau_vo_p: Sequence[GateScalar] | GateScalar = (0.0, 0.0),
        tau_vo_q: Sequence[GateScalar] | GateScalar = (0.0, 0.0),

        # --- coordination DS (can be None; then VO term is disabled) ---
        coordination_ds: Optional[SpatialTemporalRigidBimanual] = None,

        # --- clock options ---
        clock_norm: str = "mass",
        w_p: float = 1.0,
        w_q: float = 1.0,
    ):
        if len(x_start_list) != 2 or len(x_goal_list) != 2:
            raise ValueError("x_start_list and x_goal_list must be length 2 ([B,A])")
        if len(q_start_list) != 2 or len(q_goal_list) != 2:
            raise ValueError("q_start_list and q_goal_list must be length 2 ([B,A])")

        # Store raw taus (may include tokens)
        self.taus = Taus(
            tau_sp=_broadcast_2_gate(tau_sp, "tau_sp"),
            tau_cp=_broadcast_2_gate(tau_cp, "tau_cp"),
            tau_sq=_broadcast_2_gate(tau_sq, "tau_sq"),
            tau_cq=_broadcast_2_gate(tau_cq, "tau_cq"),
            tau_vo_p=_broadcast_2_gate(tau_vo_p, "tau_vo_p"),
            tau_vo_q=_broadcast_2_gate(tau_vo_q, "tau_vo_q"),
        )

        # Initialize DS blocks with numeric taus (resolve gamma using gamma0)
        xB0, xA0 = _as3(x_start_list[0]), _as3(x_start_list[1])
        qB0, qA0 = _as4(q_start_list[0]), _as4(q_start_list[1])
        xBg, xAg = _as3(x_goal_list[0]), _as3(x_goal_list[1])
        qBg, qAg = _as4(q_goal_list[0]), _as4(q_goal_list[1])

        class _P:
            def __init__(self, pos, quat):
                self.pos = pos
                self.quat = quat

        gamma_fn0 = gamma_ori_then_pos if _infer_gamma_source(self.taus) == "ori_then_pos" else gamma_pos_then_ori
        gamma0 = float(gamma_fn0(
            curA=_P(xA0.tolist(), qA0.tolist()),
            goalA=_P(xAg.tolist(), qAg.tolist()),
            curB=_P(xB0.tolist(), qB0.tolist()),
            goalB=_P(xBg.tolist(), qBg.tolist()),
        ))

        tau_sp0 = [float(_resolve_tau(self.taus.tau_sp[0], gamma=gamma0)),
                   float(_resolve_tau(self.taus.tau_sp[1], gamma=gamma0))]
        tau_cp0 = [float(_resolve_tau(self.taus.tau_cp[0], gamma=gamma0)),
                   float(_resolve_tau(self.taus.tau_cp[1], gamma=gamma0))]
        tau_sq0 = [float(_resolve_tau(self.taus.tau_sq[0], gamma=gamma0)),
                   float(_resolve_tau(self.taus.tau_sq[1], gamma=gamma0))]
        tau_cq0 = [float(_resolve_tau(self.taus.tau_cq[0], gamma=gamma0)),
                   float(_resolve_tau(self.taus.tau_cq[1], gamma=gamma0))]

        self.pos_ds = CoupledDSSynchronizer(
            x1_list=[xB0, xA0],
            x2_list=[xBg, xAg],
            beta1=pos_beta1,
            beta2=pos_beta2,
            A_gain=pos_A_gain,
            tau_sp_list=tau_sp0,
            tau_cp_list=tau_cp0,
        )

        self.ori_ds = CoupledDSOrientationSynchronizer(
            q1_list=[qB0, qA0],
            q2_list=[qBg, qAg],
            beta1=ori_beta1,
            beta2=ori_beta2,
            A_gain=ori_A_gain,
            tau_sq_list=tau_sq0,
            tau_cq_list=tau_cq0,
        )

        self.coord_ds = coordination_ds
        self.clock_norm = str(clock_norm)
        
        # -----------------------------
        # VO request + init state (NEW)
        # -----------------------------
        self._vo_enabled: bool = False
        self._vo_goal_type: str = "offset"   # "offset" or "absolute"
        self._vo_offset_xyz: np.ndarray = np.zeros(3, dtype=float)
        self._vo_xi_goal: Optional[np.ndarray] = None
        self._vo_q_goal: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

        # your convention
        self._vo_q_init_mode: str = "identity"   # "identity" (for now)
        self._vo_initialized: bool = False

        # cached init poses for debugging / reinit
        self._T_A0: Optional[np.ndarray] = None
        self._T_B0: Optional[np.ndarray] = None
        self._T_V0: Optional[np.ndarray] = None

        # default coordination settings
        self._vo_policy_name: str = "no_gating"
        self._vo_policy_blended_start: float = 0.0   # kept for backward-compatible tuple API
        self._vo_constraint_only: bool = False
        self._vo_move_pos: bool = True
        self._vo_move_ori: bool = True
        
        # --- VO state cache for external monitoring (bridge) ---
        self._vo_xi: Optional[np.ndarray] = None
        self._vo_q: Optional[np.ndarray] = None
        self._vo_xi_goal_cache: Optional[np.ndarray] = None
        self._vo_q_goal_cache: Optional[np.ndarray] = None
        
        self.w_p = float(w_p)
        self.w_q = float(w_q)
        
        # --- NEW: progress-variable cache (populated in step()) ---
        self.alpha_x_list: Optional[List[float]] = None
        self.alpha_q_list: Optional[List[float]] = None
        self.z_c_cached: Optional[float] = None
        self.gamma_cached: Optional[float] = None

    @classmethod
    def make_with_coordination(
        cls,
        *,
        x_start_list,
        x_goal_list,
        q_start_list,
        q_goal_list,
        coord_kwargs: Optional[dict] = None,
        **kwargs
    ) -> "UnifiedBimanualDS":
        """
        Convenience factory: build SpatialTemporalRigidBimanual and return UnifiedBimanualDS.

        coord_kwargs are passed directly to SpatialTemporalRigidBimanual(...).
        """
        coord_kwargs = dict(coord_kwargs or {})
        coord = SpatialTemporalRigidBimanual(**coord_kwargs)

        return cls(
            x_start_list=x_start_list,
            x_goal_list=x_goal_list,
            q_start_list=q_start_list,
            q_goal_list=q_goal_list,
            coordination_ds=coord,
            **kwargs,
        )

    
    def set_vo_request(
        self,
        *,
        enabled: bool,
        goal_type: str = "offset",             # "offset" | "absolute"
        offset_xyz: Optional[np.ndarray] = None,
        xi_goal: Optional[np.ndarray] = None,
        q_goal: Optional[np.ndarray] = None,   # xyzw
        q_init_mode: str = "identity",         # your convention
        policy: Tuple[str, float] = ("no_gating", 0.0),
        constraint_only: bool = False,
        move_pos: bool = True,
        move_ori: bool = True,
        reinit: bool = True,
        coord_kwargs: Optional[dict] = None,
    ) -> None:
        """
        Configure virtual-object coordination behavior. No ROS. No TF.
        If enabled and taus tau_vo_* become active, step() will auto-initialize VO
        using the first provided (T_A, T_B).
        """
        self._vo_enabled = bool(enabled)
        self._vo_goal_type = str(goal_type).strip().lower()
        if self._vo_goal_type not in ("offset", "absolute"):
            raise ValueError(f"goal_type must be 'offset' or 'absolute', got {goal_type}")

        if offset_xyz is not None:
            self._vo_offset_xyz = _as3(offset_xyz)
        if xi_goal is not None:
            self._vo_xi_goal = _as3(xi_goal)
        if q_goal is not None:
            self._vo_q_goal = _as4(q_goal)
            self._vo_q_goal = self._vo_q_goal / (np.linalg.norm(self._vo_q_goal) + 1e-12)

        self._vo_q_init_mode = str(q_init_mode).strip().lower()

        self._vo_policy_name = str(policy[0])
        self._vo_policy_blended_start = float(policy[1])
        self._vo_constraint_only = bool(constraint_only)
        self._vo_move_pos = bool(move_pos)
        self._vo_move_ori = bool(move_ori)

        # Create coord_ds lazily OR now (recommended: now)
        if self._vo_enabled and (self.coord_ds is None):
            ck = dict(coord_kwargs or {})
            self.coord_ds = SpatialTemporalRigidBimanual(**ck)

        if reinit:
            self._vo_initialized = False
            self._T_A0 = None
            self._T_B0 = None
            self._T_V0 = None
        
        if not self._vo_enabled:
            self._vo_initialized = False

    # -----------------------------
    # Configuration / resets
    # -----------------------------

    def reset(
        self,
        *,
        x_start_list: Optional[List[np.ndarray]] = None,
        x_goal_list: Optional[List[np.ndarray]] = None,
        q_start_list: Optional[List[np.ndarray]] = None,
        q_goal_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        """
        Reset start/goal anchors for both DS blocks.
        Leaves gains unchanged, resets internal z.
        """
        if x_start_list is not None:
            self.pos_ds.x1_list = [_as3(x_start_list[0]), _as3(x_start_list[1])]
        if x_goal_list is not None:
            self.pos_ds.x2_list = [_as3(x_goal_list[0]), _as3(x_goal_list[1])]
        self.pos_ds.z_list = [1.0, 1.0]
        self.pos_ds.z_c = 1.0

        if q_start_list is not None:
            self.ori_ds.q1_list = [_as4(q_start_list[0]), _as4(q_start_list[1])]
        if q_goal_list is not None:
            self.ori_ds.q2_list = [_as4(q_goal_list[0]), _as4(q_goal_list[1])]
        self.ori_ds.z_rot_list = [1.0, 1.0]
        self.ori_ds.z_c_rot = 1.0

    def set_taus(
        self,
        *,
        tau_sp: Optional[Sequence[GateScalar] | GateScalar] = None,
        tau_cp: Optional[Sequence[GateScalar] | GateScalar] = None,
        tau_sq: Optional[Sequence[GateScalar] | GateScalar] = None,
        tau_cq: Optional[Sequence[GateScalar] | GateScalar] = None,
        tau_vo_p: Optional[Sequence[GateScalar] | GateScalar] = None,
        tau_vo_q: Optional[Sequence[GateScalar] | GateScalar] = None,
    ) -> None:
        """
        Update raw taus.
        NOTE: DS blocks get numeric taus pushed during step() after resolving gamma(t).
        """
        if tau_sp is not None:
            self.taus.tau_sp = _broadcast_2_gate(tau_sp, "tau_sp")
        if tau_cp is not None:
            self.taus.tau_cp = _broadcast_2_gate(tau_cp, "tau_cp")
        if tau_sq is not None:
            self.taus.tau_sq = _broadcast_2_gate(tau_sq, "tau_sq")
        if tau_cq is not None:
            self.taus.tau_cq = _broadcast_2_gate(tau_cq, "tau_cq")
        if tau_vo_p is not None:
            self.taus.tau_vo_p = _broadcast_2_gate(tau_vo_p, "tau_vo_p")
        if tau_vo_q is not None:
            self.taus.tau_vo_q = _broadcast_2_gate(tau_vo_q, "tau_vo_q")

    # -----------------------------
    # Coordination / VO convenience
    # -----------------------------

    def has_coordination(self) -> bool:
        """True if a CoordinationDS was provided."""
        return self.coord_ds is not None
    
    # -----------------------------
    # VO state/goal getters (for bridge convergence)
    # -----------------------------
    def get_virtual_object_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if self._vo_xi is None or self._vo_q is None:
            raise RuntimeError("VO pose not initialized yet")
        return self._vo_xi.copy(), self._vo_q.copy()

    def get_virtual_object_goal(self) -> tuple[np.ndarray, np.ndarray]:
        if self._vo_xi_goal_cache is None or self._vo_q_goal_cache is None:
            raise RuntimeError("VO goal not set yet")
        return self._vo_xi_goal_cache.copy(), self._vo_q_goal_cache.copy()
    
    # -----------------------------
    # Regime detection
    # -----------------------------
    
    def _is_temporal_active(self) -> bool:
        return any(
            abs(_resolve_tau(t, gamma=1.0)) > 1e-12
            for t in (
                self.taus.tau_sp
                + self.taus.tau_cp
                + self.taus.tau_sq
                + self.taus.tau_cq
            )
        )
        
    def _is_spatial_active(self) -> bool:
        return any(
            abs(_resolve_tau(t, gamma=1.0)) > 1e-12
            for t in (self.taus.tau_vo_p + self.taus.tau_vo_q)
        )
        

    # -----------------------------
    # SpatialTemporalRigidBimanual convenience wrappers
    # -----------------------------

    def lock_grasp(self, *, T_A: np.ndarray, T_B: np.ndarray, T_V: Optional[np.ndarray] = None) -> None:
        if self.coord_ds is None:
            raise ValueError("lock_grasp() called but coord_ds is None")
        self.coord_ds.lock_grasp(T_A=T_A, T_B=T_B, T_V=T_V)

    def set_virtual_object_pose(self, *, xi: np.ndarray, q: np.ndarray) -> None:
        if self.coord_ds is None:
            raise ValueError("set_virtual_object_pose() called but coord_ds is None")

        xi = _as3(xi)
        q = _as4(q)
        q = q / (np.linalg.norm(q) + 1e-12)

        self.coord_ds.set_virtual_object_pose(xi=xi, q=q)

        # cache for bridge convergence check
        self._vo_xi = xi.copy()
        self._vo_q = q.copy()

    def set_virtual_object_goal(self, *, xi_goal: np.ndarray, q_goal: np.ndarray) -> None:
        if self.coord_ds is None:
            raise ValueError("set_virtual_object_goal() called but coord_ds is None")

        xi_goal = _as3(xi_goal)
        q_goal = _as4(q_goal)
        q_goal = q_goal / (np.linalg.norm(q_goal) + 1e-12)

        self.coord_ds.set_goal(xi_goal=xi_goal, q_goal=q_goal)

        # cache for bridge convergence check
        self._vo_xi_goal_cache = xi_goal.copy()
        self._vo_q_goal_cache = q_goal.copy()

    def set_coord_mode(self, *, move_pos: bool = True, move_ori: bool = True, constraint_only: bool = False) -> None:
        if self.coord_ds is None:
            raise ValueError("set_coord_mode() called but coord_ds is None")
        self.coord_ds.set_mode(move_pos=move_pos, move_ori=move_ori, constraint_only=constraint_only)

    def set_coord_policy(self, *, name: str, blended_start: float = 0.0) -> None:
        if self.coord_ds is None:
            raise ValueError("set_coord_policy() called but coord_ds is None")
        self.coord_ds.set_policy(name=name, blended_start=blended_start)
        
        
    def _ensure_vo_initialized(self, *, T_A: np.ndarray, T_B: np.ndarray) -> None:
        """
        One-time VO initialization:
          - Compute initial virtual object pose from current rq_tool_tip poses
          - lock_grasp(T_A, T_B, T_V0)
          - set_virtual_object_pose(xi_V0, q_V0)
          - set_goal(xi_goal, q_goal)
          - set_mode / set_policy
        """
        if (not self._vo_enabled) or (self.coord_ds is None) or self._vo_initialized:
            return

        T_A = np.asarray(T_A, dtype=float).reshape(4, 4)
        T_B = np.asarray(T_B, dtype=float).reshape(4, 4)

        pA = _p_from_T(T_A)
        pB = _p_from_T(T_B)

        # Simple init: VO at midpoint, identity orientation (your convention)
        xi_V0 = 0.5 * (pA + pB)
        q_V0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        R_V0 = np.eye(3, dtype=float)
        T_V0 = _T_from_pR(xi_V0, R_V0)

        # lock grasp and initialize VO state
        self.coord_ds.lock_grasp(T_A=T_A, T_B=T_B, T_V=T_V0)
        self.coord_ds.set_virtual_object_pose(xi=xi_V0, q=q_V0)
        
        # cache for bridge convergence
        self._vo_xi = xi_V0.copy()
        self._vo_q  = q_V0.copy()

        # goal selection
        if self._vo_goal_type == "offset":
            xi_goal = xi_V0 + _as3(self._vo_offset_xyz)
        else:
            xi_goal = _as3(self._vo_xi_goal) if (self._vo_xi_goal is not None) else xi_V0.copy()

        q_goal = _as4(self._vo_q_goal)
        q_goal = q_goal / (np.linalg.norm(q_goal) + 1e-12)

        self.coord_ds.set_goal(xi_goal=xi_goal, q_goal=q_goal)
        # cache for bridge convergence
        self._vo_xi_goal_cache = xi_goal.copy()
        self._vo_q_goal_cache  = q_goal.copy()
        self.coord_ds.set_mode(
            move_pos=self._vo_move_pos,
            move_ori=self._vo_move_ori,
            constraint_only=self._vo_constraint_only,
        )
        self.coord_ds.set_policy(name=self._vo_policy_name, blended_start=self._vo_policy_blended_start)

        # cache for debugging
        self._T_A0 = T_A.copy()
        self._T_B0 = T_B.copy()
        self._T_V0 = T_V0.copy()
        self._vo_initialized = True

    # -----------------------------
    # One-step evaluation
    # -----------------------------

    def step(
        self,
        *,
        # current states
        x_list: List[np.ndarray],     # [x_B, x_A] positions (3,)
        q_list: List[np.ndarray],     # [q_B, q_A] quats (4,) xyzw

        # NEW: SE(3) hand poses (WORLD) for SpatialTemporalRigidBimanual
        T_A: Optional[np.ndarray] = None,  # 4x4, arm A
        T_B: Optional[np.ndarray] = None,  # 4x4, arm B

        # integration steps used inside the DS blocks
        dt_pos: float = 0.01,
        dt_ori: float = 0.01,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        """
        Returns:
          v_B, w_B, v_A, w_A   (each 3,)

        What happens inside:
          0) compute gamma(t)
          1) resolve taus (including "gamma") and push into both synchronizers
          2) build shared consensus clock z_c (with gamma masking rule for orientation)
          3) update orientation z only if COUPLED ORIENTATION is active (tau_cq != 0)
          4) compute term-(1+2) from temporal/async DS blocks
          5) compute term-3 from spatial CoordinationDS (optionally updating VO DS)
          6) sum: (term-(1+2)) + tau_vo*(term-3)
        """
        xB, xA = _as3(x_list[0]), _as3(x_list[1])
        qB, qA = _as4(q_list[0]), _as4(q_list[1])

        # ------------------------------------------------------------
        # 0) Compute gamma(t) ONLY if temporal regime is active
        # ------------------------------------------------------------

        if self._is_temporal_active():
            class _P:
                def __init__(self, pos, quat):
                    self.pos = pos
                    self.quat = quat

            goalB = _P(self.pos_ds.x2_list[0].tolist(), self.ori_ds.q2_list[0].tolist())
            goalA = _P(self.pos_ds.x2_list[1].tolist(), self.ori_ds.q2_list[1].tolist())
            curB  = _P(xB.tolist(), qB.tolist())
            curA  = _P(xA.tolist(), qA.tolist())

            gamma_fn = gamma_ori_then_pos if _infer_gamma_source(self.taus) == "ori_then_pos" else gamma_pos_then_ori
            gamma = float(gamma_fn(
                curA=curA, goalA=goalA,
                curB=curB, goalB=goalB
            ))
        else:
            gamma = 1.0

        # ------------------------------------------------------------
        # Resolve numeric taus for DS blocks this step (and push into DS)
        # ------------------------------------------------------------
        tau_sp_num = [float(_resolve_tau(self.taus.tau_sp[0], gamma=gamma)),
                      float(_resolve_tau(self.taus.tau_sp[1], gamma=gamma))]
        tau_cp_num = [float(_resolve_tau(self.taus.tau_cp[0], gamma=gamma)),
                      float(_resolve_tau(self.taus.tau_cp[1], gamma=gamma))]
        tau_sq_num = [float(_resolve_tau(self.taus.tau_sq[0], gamma=gamma)),
                      float(_resolve_tau(self.taus.tau_sq[1], gamma=gamma))]
        tau_cq_num = [float(_resolve_tau(self.taus.tau_cq[0], gamma=gamma)),
                      float(_resolve_tau(self.taus.tau_cq[1], gamma=gamma))]

        # Push into synchronizers every step (so gamma-changing gates are correct)
        if hasattr(self.pos_ds, "set_taus"):
            self.pos_ds.set_taus(tau_sp_list=tau_sp_num, tau_cp_list=tau_cp_num)
        else:
            self.pos_ds.tau_sp_list = tau_sp_num
            self.pos_ds.tau_cp_list = tau_cp_num

        if hasattr(self.ori_ds, "set_taus"):
            self.ori_ds.set_taus(tau_sq_list=tau_sq_num, tau_cq_list=tau_cq_num)
        else:
            self.ori_ds.tau_sq_list = tau_sq_num
            self.ori_ds.tau_cq_list = tau_cq_num

        if self._is_temporal_active():

            alpha_pos = [
                float(self.pos_ds.compute_alpha(xB, self.pos_ds.x1_list[0], self.pos_ds.x2_list[0])),
                float(self.pos_ds.compute_alpha(xA, self.pos_ds.x1_list[1], self.pos_ds.x2_list[1])),
            ]
            alpha_rot = list(map(float, self.ori_ds._all_alpha_rot([qB, qA])))

            pos_active = [
                _enabled_any(self.taus.tau_sp[0], self.taus.tau_cp[0]),
                _enabled_any(self.taus.tau_sp[1], self.taus.tau_cp[1]),
            ]
            rot_active = [
                _enabled_any(self.taus.tau_sq[0], self.taus.tau_cq[0]),
                _enabled_any(self.taus.tau_sq[1], self.taus.tau_cq[1]),
            ]
            gamma_pair_pos = [
                _enabled_pair(self.taus.tau_sp[0], self.taus.tau_cp[0]),
                _enabled_pair(self.taus.tau_sp[1], self.taus.tau_cp[1]),
            ]
            gamma_pair_rot = [
                _enabled_pair(self.taus.tau_sq[0], self.taus.tau_cq[0]),
                _enabled_pair(self.taus.tau_sq[1], self.taus.tau_cq[1]),
            ]

            m_pos = [
                0.0 if gamma_pair_pos[i] else (1.0 if pos_active[i] else 0.0)
                for i in range(2)
            ]
            m_rot = [
                0.0 if gamma_pair_rot[i] else (1.0 if rot_active[i] else 0.0)
                for i in range(2)
            ]

            z_c = float(build_consensus_clock(
                alpha_pos=alpha_pos,
                alpha_rot=alpha_rot,
                z_des=0.0,
                w_p=self.w_p,
                w_q=self.w_q,
                m_pos=m_pos,
                m_rot=m_rot,
                norm=self.clock_norm,
            ))
            
            # --- NEW: cache for external monitoring/plotting ---
            self.alpha_x_list = list(alpha_pos)
            self.alpha_q_list = list(alpha_rot)
            self.z_c_cached = z_c
            self.gamma_cached = float(gamma)

        else:
            z_c = 1.0
            # --- NEW: stale-hold on inactive steps (avoid gaps in the logged curve) ---
            if not hasattr(self, "alpha_x_list"):
                self.alpha_x_list = None
            if not hasattr(self, "alpha_q_list"):
                self.alpha_q_list = None
            if not hasattr(self, "z_c_cached"):
                self.z_c_cached = None
            self.gamma_cached = float(gamma) if "gamma" in dir() else getattr(self, "gamma_cached", None)

        # ------------------------------------------------------------
        # 2) Update ORIENTATION z only when coupled-orientation is active.
        #
        # IMPORTANT semantic:
        # - If tau_cq == 0 for all arms => orientation is async-only, so we should not
        #   advance the coupled clocked z_rot dynamics.
        # ------------------------------------------------------------
        eps = 1e-12
        coupled_ori_active = any(abs(t) > eps for t in tau_cq_num)
        if coupled_ori_active:
            alpha_q = self.ori_ds._all_alpha_rot([qB, qA])
            try:
                self.ori_ds._update_z_rot(alpha_q, z_c_global=z_c, dt=dt_ori)
            except TypeError:
                # backward-compatible signature
                self.ori_ds._update_z_rot(alpha_q, z_c_global=z_c)

        # ------------------------------------------------------------
        # 3) Compute term-(1+2) from async_sync synchronizers
        #    ONLY if temporal regime is active
        # ------------------------------------------------------------

        if self._is_temporal_active():

            try:
                v12_list = self.pos_ds.compute_velocity([xB, xA], z_c_rot=z_c, dt=dt_pos)
            except TypeError:
                try:
                    v12_list = self.pos_ds.compute_velocity([xB, xA], z_c_rot=z_c)
                except TypeError:
                    v12_list = self.pos_ds.compute_velocity([xB, xA], z_c)

            w12_list = self.ori_ds.compute_angular_velocity([qB, qA])

            vB_12, vA_12 = np.asarray(v12_list[0], float), np.asarray(v12_list[1], float)
            wB_12, wA_12 = np.asarray(w12_list[0], float), np.asarray(w12_list[1], float)

        else:
            vB_12 = _zeros3()
            vA_12 = _zeros3()
            wB_12 = _zeros3()
            wA_12 = _zeros3()

        # ------------------------------------------------------------
        # 4) Compute term-3 (spatial / VO) using SpatialTemporalRigidBimanual
        #
        # SpatialTemporalRigidBimanual.step(T_A, T_B, dt) returns WORLD twists:
        #   u_A_vo_6 = [vA_vo; wA_vo],  u_B_vo_6 = [vB_vo; wB_vo]
        # ------------------------------------------------------------
        vB_vo = _zeros3()
        wB_vo = _zeros3()
        vA_vo = _zeros3()
        wA_vo = _zeros3()

        spatial_active = self._is_spatial_active() and self._vo_enabled

        if spatial_active:
            if T_A is None or T_B is None:
                raise ValueError(
                    "Spatial/VO regime active but T_A / T_B not provided. "
                    "Provide WORLD SE(3) transforms to UnifiedBimanualDS.step()."
                )

            # ensure coord_ds exists
            if self.coord_ds is None:
                self.coord_ds = SpatialTemporalRigidBimanual()

            # one-time init (grasp lock + VO init + goal)
            self._ensure_vo_initialized(T_A=T_A, T_B=T_B)

            T_A = np.asarray(T_A, dtype=float).reshape(4, 4)
            T_B = np.asarray(T_B, dtype=float).reshape(4, 4)

            dt_vo = float(min(dt_pos, dt_ori))

            # IMPORTANT: SpatialTemporalRigidBimanual returns (u_A, u_B)
            uA_vo_6, uB_vo_6 = self.coord_ds.step(T_A=T_A, T_B=T_B, dt=dt_vo)
            
            # refresh VO pose cache for bridge convergence (best-effort)
                        # refresh VO pose cache for bridge convergence
            if hasattr(self.coord_ds, "xi_V") and hasattr(self.coord_ds, "q_V"):
                try:
                    self._vo_xi = _as3(getattr(self.coord_ds, "xi_V")).copy()
                    self._vo_q  = _as4(getattr(self.coord_ds, "q_V")).copy()
                except Exception:
                    pass
            elif hasattr(self.coord_ds, "xi") and hasattr(self.coord_ds, "q"):
                try:
                    self._vo_xi = _as3(getattr(self.coord_ds, "xi")).copy()
                    self._vo_q  = _as4(getattr(self.coord_ds, "q")).copy()
                except Exception:
                    pass
            elif hasattr(self.coord_ds, "get_virtual_object_pose"):
                try:
                    xi_now, q_now = self.coord_ds.get_virtual_object_pose()
                    self._vo_xi = _as3(xi_now).copy()
                    self._vo_q  = _as4(q_now).copy()
                except Exception:
                    pass

            uA_vo_6 = np.asarray(uA_vo_6, dtype=float).reshape(6)
            uB_vo_6 = np.asarray(uB_vo_6, dtype=float).reshape(6)

            vA_vo, wA_vo = uA_vo_6[:3], uA_vo_6[3:]
            vB_vo, wB_vo = uB_vo_6[:3], uB_vo_6[3:]
        # ------------------------------------------------------------
        # 5) Apply tau_vo gates and sum final twist
        # ------------------------------------------------------------
        tau_vo_p_num = [float(_resolve_tau(self.taus.tau_vo_p[0], gamma=gamma)),
                        float(_resolve_tau(self.taus.tau_vo_p[1], gamma=gamma))]
        tau_vo_q_num = [float(_resolve_tau(self.taus.tau_vo_q[0], gamma=gamma)),
                        float(_resolve_tau(self.taus.tau_vo_q[1], gamma=gamma))]

        vB = vB_12 + tau_vo_p_num[0] * vB_vo
        vA = vA_12 + tau_vo_p_num[1] * vA_vo
        wB = wB_12 + tau_vo_q_num[0] * wB_vo
        wA = wA_12 + tau_vo_q_num[1] * wA_vo

        return vB, wB, vA, wA
