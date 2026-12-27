"""
Base Version 1: Coupling Position DS to Orientation DS.
(Refactor: introduce τ_sp and τ_cp gates for mixing async vs coupled terms.)
"""

import numpy as np
from typing import List, Optional

def build_consensus_clock(
    alpha_pos: List[float],
    alpha_rot: List[float] = None,
    z_des: float = 0.0,
    # --- NEW knobs (default keep old behaviour) ---
    w_p: float = 1.0,             # weight for position progress
    w_q: float = 1.0,             # weight for orientation progress
    m_pos: List[float] = None,    # per-arm mask for position (0..1)
    m_rot: List[float] = None,    # per-arm mask for orientation (0..1), e.g. gamma_list
    norm: str = "mass"          # "legacy" = same normalization as before; "mass" = weighted by active masks
) -> float:
    """
    Build the shared consensus clock z_c.

    Defaults reproduce previous behaviour exactly when:
      - alpha_rot is provided
      - w_p = w_q = 1
      - m_pos, m_rot are None (treated as ones)
      - norm = "legacy"

    New behaviour:
      - Set m_rot (e.g., to orientation gates gamma_i) to *exclude* orientation from z_c
        until you want it to influence the clock.
      - Use norm="mass" to normalize by the total active mask "mass":
            z_c = (z_des + w_p * Σ m_pos*α_pos + w_q * Σ m_rot*α_rot) /
                  (1 + w_p*Σ m_pos + w_q*Σ m_rot)
    """
    Np = len(alpha_pos)
    if m_pos is None:
        m_pos = [1.0] * Np

    pos_sum = float(np.sum(np.array(alpha_pos) * np.array(m_pos)))
    if alpha_rot is None:
        if norm == "mass":
            denom = 1.0 + w_p * float(np.sum(m_pos))
        else:  # legacy: (z_des + Σ α_pos) / (N + 1)
            denom = (Np + 1)
        return (z_des + w_p * pos_sum) / max(denom, 1e-12)

    Nr = len(alpha_rot)
    if m_rot is None:
        m_rot = [1.0] * Nr
    rot_sum = float(np.sum(np.array(alpha_rot) * np.array(m_rot)))

    if norm == "mass":
        denom = 1.0 + w_p * float(np.sum(m_pos)) + w_q * float(np.sum(m_rot))
    else:
        # legacy normalization: when both modalities participate it was 2*(N+1)
        # If a modality weight is zero, fall back to counting only the active ones.
        active_modalities = int(w_p > 0.0) + int(w_q > 0.0)
        # Assume both lists refer to same set of agents; use Np for (+1) term.
        denom = max(active_modalities, 1) * (Np + 1)

    return (z_des + w_p * pos_sum + w_q * rot_sum) / max(denom, 1e-12)


class CoupledDSSynchronizer:
    """
    Coupled Dynamical System (DS) Synchronizer for multi-robot coordination (position part).

    This class computes per-arm task-space velocities using:
      - an "asynchronous" attraction term toward the final target (term2)
      - a "coupled/synchronous" term governed by an internal progress variable z_i (term1)

    Refactor note:
      We introduce two per-arm gates (τ_sp,i, τ_cp,i) so other modules can switch / blend behaviors:
        v_i = τ_cp * term1  +  τ_sp * term2

      Later, you can smoothly transition τ values (not just 0/1).
    """

    def __init__(
        self,
        x1_list: List[np.ndarray],
        x2_list: List[np.ndarray],
        beta1: float = 1.0,
        beta2: float = 0.5,
        A_gain: float = 1.0,
        tau_sp_list: Optional[List[float]] = None,   # per-arm async gate (scales term2)
        tau_cp_list: Optional[List[float]] = None,   # per-arm coupled-sync gate (scales term1)
    ):
        # --- problem dimensions ---
        self.n = len(x1_list)                       # number of manipulators
        self.d = x1_list[0].shape[0]                # task-space dimension

        # --- per-arm start/goal points (paper notation x^(1), x^(2)) ---
        self.x1_list = x1_list
        self.x2_list = x2_list

        # --- progress states z_i (internal "phase") ---
        self.z_list = [1.0 for _ in range(self.n)]  # start at 1.0 (far from goal in this convention)
        self.z_c = 1.0                              # last consensus clock (for logging)

        # --- z dynamics parameters (Eq. 5 style) ---
        self.beta1 = beta1
        self.beta2 = beta2

        # --- linear gains for task-space DS ---
        self.A_x = A_gain * np.eye(self.d)

        # --- τ gates (per-arm) ---
        if tau_sp_list is None:
            tau_sp_list = [0.0] * self.n
        if tau_cp_list is None:
            tau_cp_list = [0.0] * self.n

        if len(tau_sp_list) != self.n:
            raise ValueError(f"tau_sp_list must have length {self.n}, got {len(tau_sp_list)}")
        if len(tau_cp_list) != self.n:
            raise ValueError(f"tau_cp_list must have length {self.n}, got {len(tau_cp_list)}")

        self.tau_sp_list = [float(t) for t in tau_sp_list]
        self.tau_cp_list = [float(t) for t in tau_cp_list]


        # --- diagnostics ---
        self.alpha_list: List[float] = []
        
    def set_taus(self, tau_sp_list: List[float] = None, tau_cp_list: List[float] = None) -> None:
        """
        Set position gates (per-arm):
          - tau_sp_list: length n
          - tau_cp_list: length n
        """
        if tau_sp_list is not None:
            if len(tau_sp_list) != self.n:
                raise ValueError(f"tau_sp_list must have length {self.n}, got {len(tau_sp_list)}")
            self.tau_sp_list = [float(t) for t in tau_sp_list]

        if tau_cp_list is not None:
            if len(tau_cp_list) != self.n:
                raise ValueError(f"tau_cp_list must have length {self.n}, got {len(tau_cp_list)}")
            self.tau_cp_list = [float(t) for t in tau_cp_list]


    def compute_alpha(self, xi: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Relative progress scalar α_i ∈ [0, 1] along the line segment from x1 to x2.

        This is used for consensus clock building / logging.
        (Keeping your existing convention unchanged.)
        """
        delta = x2 - x1
        denom = np.dot(delta, delta)
        if denom < 1e-8:
            return 0.0
        return float(np.dot((x2 - xi), delta) / denom)

    def update_z(self, alpha_list: List[float], z_c_rot: float, z_d: float = 0.0, dt: float = 0.01):
        """
        Update each z_i toward the shared clock z_c (Eq. 5 + Eq. 10 style).

        Notes:
          - `z_c_rot` is the (possibly combined) consensus clock provided by the caller.
          - `alpha_list` is currently unused in the update (kept for API symmetry / future use).
          - `dt` should eventually be your control timestep.
        """
        self.z_c = z_c_rot

        new_z_list = []
        for z_i in self.z_list:
            # follow the shared clock using tanh dynamics
            dz = -self.beta1 * np.tanh(self.beta2 * (z_i - z_c_rot))
            new_z = z_i + dz * dt
            new_z_list.append(new_z)

        self.z_list = new_z_list

    def compute_velocity(self, x_list: List[np.ndarray], z_c_rot: float, dt: float = 0.01) -> List[np.ndarray]:
        """
        Compute desired task-space velocities for each manipulator.

        Output is a gated combination:
        term1 (coupled/sync):  -(z A + z_dot I) (x2 - x1)
        term2 (async):         -A (x - x2)

        Final:
        v = τ_cp * term1 + τ_sp * term2

        FIX:
        If τ_cp == 0 (async-only / uncoordinated), we skip all clock / z updates
        and return purely asynchronous attraction for each arm.
        """
        eps = 1e-12

        # ------------------------------------------------------------
        # ASYNC-ONLY fast path (uncoordinated): τ_cp = 0
        # ------------------------------------------------------------
        if all(abs(t) < eps for t in self.tau_cp_list):
            v_list: List[np.ndarray] = []
            for i in range(self.n):
                x  = x_list[i]
                x2 = self.x2_list[i]
                term2 = -self.A_x @ (x - x2)              # async attraction
                v = float(self.tau_sp_list[i]) * term2    # per-arm τ_sp
                v_list.append(v)
            # keep diagnostics sane
            self.alpha_list = [
                self.compute_alpha(x, x1, x2)
                for x, x1, x2 in zip(x_list, self.x1_list, self.x2_list)
            ]
            return v_list


        # ------------------------------------------------------------
        # Normal coupled path: compute alpha + update z + mixed output
        # ------------------------------------------------------------

        # 1) compute α_i for diagnostics / clock building
        self.alpha_list = [
            self.compute_alpha(x, x1, x2)
            for x, x1, x2 in zip(x_list, self.x1_list, self.x2_list)
        ]

        # 2) update internal progress z_i toward the shared clock
        self.update_z(self.alpha_list, z_c_rot, dt=dt)

        v_list: List[np.ndarray] = []
        for i in range(self.n):
            x  = x_list[i]
            x1 = self.x1_list[i]
            x2 = self.x2_list[i]
            z  = self.z_list[i]

            # direction of the nominal segment (unchanged)
            delta = x2 - x1

            # z dynamics derivative used in the coupled term
            target = self.z_c
            dz = -self.beta1 * np.tanh(self.beta2 * (z - target))

            # coupled / synchronous contribution (term1)
            term1 = -(z * self.A_x + dz * np.eye(self.d)) @ delta
            
            # # NEW: decay term1 by this arm's own progress so it vanishes
            # # as THIS arm nears ITS OWN goal, independent of the other arm/z_c.
            # alpha_i = float(np.clip(self.alpha_list[i], 0.0, 1.0))
            # term1 = alpha_i * term1

            # asynchronous attraction to final target (term2)
            term2 = -self.A_x @ (x - x2)

            # gated combination
            v = float(self.tau_cp_list[i]) * term1 + float(self.tau_sp_list[i]) * term2

            v_list.append(v)

        return v_list



class CoupledDSOrientationSynchronizer:
    """
    ========================================================================
      Coupled **Orientation** Dynamical-System (DS) Synchronizer
      (Quaternion version of Khadivar & Billard, IEEE T-RO 2023)
    ========================================================================

    Refactor note:
      Introduce per-arm gates τ_sq,i and τ_cq,i (no sign / math changes):
        ω = τ_cq * term1  +  τ_sq * term2
      where:
        term1 = -(z A_R + dz I) Δ        (coupled / sync contribution)
        term2 =  (A_R e)                (async contribution)   <-- unchanged sign
    """

    def __init__(
        self,
        q1_list: List[np.ndarray],                 # start orientations
        q2_list: List[np.ndarray],                 # goal  orientations
        beta1: float = 1.0,                        # Eq. 5 slope
        beta2: float = 0.5,                        # Eq. 5 slope
        A_gain: float = 1.0,                       # a  in  A_R = a I₃
        tau_sq_list: Optional[List[float]] = None,   # per-arm async gate
        tau_cq_list: Optional[List[float]] = None,   # per-arm coupled gate
    ):
        self.n = len(q1_list)
        self.q1_list = [self._normalize(q) for q in q1_list]
        self.q2_list = [self._normalize(q) for q in q2_list]

        # Coupling progress scalars (start at 1 → still at q1)
        self.z_rot_list = [1.0 for _ in range(self.n)]
        self.z_c_rot = 1.0  # last consensus clock (for logging)

        # Sigmoid parameters for z-dynamics  (Eq. 5)
        self.beta1 = beta1
        self.beta2 = beta2

        # Orientation gain  A_R  (taken identical for every arm)
        self.A_R = A_gain * np.eye(3)

        # --- τ gates (per-arm) ---
        # Default: if not provided, gates are 0 (channel disabled unless caller sets them)
        if tau_sq_list is None:
            tau_sq_list = [0.0] * self.n
        if tau_cq_list is None:
            tau_cq_list = [0.0] * self.n

        if len(tau_sq_list) != self.n:
            raise ValueError(f"tau_sq_list must have length {self.n}, got {len(tau_sq_list)}")
        if len(tau_cq_list) != self.n:
            raise ValueError(f"tau_cq_list must have length {self.n}, got {len(tau_cq_list)}")

        self.tau_sq_list = [float(t) for t in tau_sq_list]
        self.tau_cq_list = [float(t) for t in tau_cq_list]


        # diagnostics
        self.alpha_rot: List[float] = []

    def set_taus(
        self,
        tau_sq_list: Optional[List[float]] = None,
        tau_cq_list: Optional[List[float]] = None,
    ) -> None:
        """
        Set orientation gates (per-arm):
        - tau_sq_list: length n
        - tau_cq_list: length n
        """
        if tau_sq_list is not None:
            if len(tau_sq_list) != self.n:
                raise ValueError(f"tau_sq_list must have length {self.n}, got {len(tau_sq_list)}")
            self.tau_sq_list = [float(t) for t in tau_sq_list]

        if tau_cq_list is not None:
            if len(tau_cq_list) != self.n:
                raise ValueError(f"tau_cq_list must have length {self.n}, got {len(tau_cq_list)}")
            self.tau_cq_list = [float(t) for t in tau_cq_list]


    @staticmethod
    def _normalize(q: np.ndarray) -> np.ndarray:
        """Force unit norm."""
        return q / np.linalg.norm(q)

    @staticmethod
    def _quat_conj(q: np.ndarray) -> np.ndarray:
        """Quaternion conjugate (inverse for unit quats)."""
        return np.array([-q[0], -q[1], -q[2], q[3]])

    @staticmethod
    def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Hamilton product  q = q1 ⊗ q2 ."""
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ])

    @staticmethod
    def _log_quat(q: np.ndarray) -> np.ndarray:
        """
        Logarithm map  SO(3) → R³  (axis–angle vector).
        Returns zero-vector for tiny angles to avoid division by 0.
        """
        q = q / np.linalg.norm(q)
        v, w = q[:3], q[3]
        w = np.clip(w, -1.0, 1.0)
        theta = 2.0 * np.arccos(w)
        if theta < 1e-8:                    # near-identity → no rotation
            return np.zeros(3)
        return theta * v / np.sin(theta / 2.0)

    def _alpha_rot(self, q, q1, q2) -> float:
        """
        Relative rotational progress  α_i ∈[0,1].
        α = 0  → already at q₂ ;
        α = 1  → still at q₁ .
        """
        q, q1, q2 = map(self._normalize, (q, q1, q2))

        # Flip to common hemisphere  (shortest-arc)
        if np.dot(q2, q1) < 0:
            q1 = -q1
        if np.dot(q2, q) < 0:
            q = -q

        theta_tot = 2 * np.arccos(
            np.clip(abs(self._quat_mul(q2, self._quat_conj(q1))[3]), 0, 1)
        )
        theta_rem = 2 * np.arccos(
            np.clip(abs(self._quat_mul(q2, self._quat_conj(q))[3]), 0, 1)
        )

        if theta_tot < 1e-6:
            return 0.0
        return float(np.clip(theta_rem / theta_tot, 0.0, 1.0))

    def _all_alpha_rot(self, q_list: List[np.ndarray]) -> List[float]:
        """Compute α_i for every manipulator and keep a copy for inspection."""
        self.alpha_rot = [
            self._alpha_rot(q, q1, q2)
            for q, q1, q2 in zip(q_list, self.q1_list, self.q2_list)
        ]
        return self.alpha_rot

    def _update_z_rot(
        self,
        alpha_rot_list: List[float],
        z_c_global: float,
        lam: float = 0.0,
        dt: float = 1.0,
    ):
        """
        Integrate rotational progress scalars z_i toward a shared clock.
        (No changes to the math here.)
        """
        # store the clock for external inspection / logging
        self.z_c_rot = z_c_global

        new_z = []
        for z_i, alpha_i in zip(self.z_rot_list, alpha_rot_list):
            # reference phase for this arm (hybrid if lam > 0)
            z_ref = (1.0 - lam) * z_c_global + lam * alpha_i

            # sigmoid dynamics  (Eq. 5)
            dz = -self.beta1 * np.tanh(self.beta2 * (z_i - z_ref))

            # Euler integration
            new_z.append(z_i + dz * dt)

        self.z_rot_list = new_z

    def get_z_c_rot(self) -> float:
        """Return the current consensus phase z_c built from rotations."""
        return self.z_c_rot

    def compute_angular_velocity(
        self,
        q_list: List[np.ndarray],
    ) -> List[np.ndarray]:
        """
        Given the z_rot_list already updated by _update_z_rot(),
        compute ωᵈ using Eq. 6 with tanh-based dz.

        Output mixing (per-arm):
        ω_i = τ_cq,i * term1_i  +  τ_sq,i * term2_i


        FIX:
        - If τ_cq ≈ 0 (async-only / uncoordinated), skip all coupled logic
            (no z / dz / Delta needed) and return purely async term.
        """
        eps = 1e-12
        omega_list: List[np.ndarray] = []

        # -----------------------------
        # ASYNC-ONLY fast path
        # -----------------------------
        if all(abs(t) < eps for t in self.tau_cq_list):
            for i, q in enumerate(q_list):
                # Normalize & hemisphere align to goal
                q = self._normalize(q)
                q2 = self.q2_list[i]
                if np.dot(q2, q) < 0.0:
                    q = -q

                # async error term: e = log(q2 ⊗ q^{-1})
                e = self._log_quat(self._quat_mul(q2, self._quat_conj(q)))
                term2 = self.A_R @ e

                omega = float(self.tau_sq_list[i]) * term2
                omega_list.append(omega)

            return omega_list

        # -----------------------------
        # General (coupled + async) case
        # -----------------------------
        for i, q in enumerate(q_list):
            # Normalize & hemisphere align
            q = self._normalize(q)
            q1 = self.q1_list[i]
            q2 = self.q2_list[i]
            if np.dot(q2, q) < 0.0:
                q = -q
            if np.dot(q2, q1) < 0.0:
                q1 = -q1

            # Error & Δ (Eq.4)
            Delta = self._log_quat(self._quat_mul(q2, self._quat_conj(q1)))
            e     = self._log_quat(self._quat_mul(q2, self._quat_conj(q)))

            # Current phase & its derivative
            z = self.z_rot_list[i]
            z_ref = self.z_c_rot
            dz = -self.beta1 * np.tanh(self.beta2 * (z - z_ref))

            # Eq.6 terms
            term1 = -(z * self.A_R + dz * np.eye(3)) @ Delta   # coupled/sync
            
            # # NEW: decay term1 by this arm's own rotational progress
            # alpha_rot_i = float(np.clip(self.alpha_rot[i], 0.0, 1.0)) if i < len(self.alpha_rot) else 1.0
            # term1 = alpha_rot_i * term1
            
            term2 = self.A_R @ e                                # async (unchanged sign)

            omega = float(self.tau_cq_list[i]) * term1 + float(self.tau_sq_list[i]) * term2
            omega_list.append(omega)

        return omega_list


    def get_z_list_rot(self) -> List[float]:
        """Return current rotational progress scalars z_i (useful for logs)."""
        return self.z_rot_list

    def get_alpha_rot(self) -> List[float]:
        return self.alpha_rot


