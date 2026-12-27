"""The simulation's collision check must see a crash when there is one."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("hppfcl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "sim"))
from test_ds import URDF, planned  # noqa: E402


def test_distance_shrinks_to_a_collision_when_heal_is_driven_into_franka(tmp_path):
    from collision import Arms, nearest, prepare
    pl, cyc, _ = planned(tmp_path)
    arms = Arms(pl.cfg, pl.kin, URDF, pl.calib.franka_base_in_world())
    F = prepare(arms.bodies("franka", cyc[0].franka["meet"].q[-1], False, None))
    H = arms.bodies("heal", cyc[0].heal["roll"].q[-1], False, None)
    out = []
    for dx in (0.0, 0.04, 0.12):
        moved = []
        for n, g, T in H:
            T = T.copy()
            T[0, 3] -= dx
            moved.append((n, g, T))
        out.append(nearest(F, prepare(moved))[0])
    assert out[0] > out[1] > 0 > out[2], out
    # the FK of the check is the planner's own: tool at the planned pose
    assert np.allclose(arms.poses("heal", cyc[0].heal["roll"].q[-1])[1], cyc[0].heal["roll"].T_end, atol=1e-3)
