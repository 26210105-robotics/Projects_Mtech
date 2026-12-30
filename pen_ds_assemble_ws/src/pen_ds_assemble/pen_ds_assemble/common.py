"""Transforms, config and the two camera calibrations (no ROS)."""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

PKG = "pen_ds_assemble"


# ----------------------------------------------------------------------------- transforms
def make_T(R=None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def inv_T(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def orthonormalize(T) -> np.ndarray:
    T = np.array(T, float)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    return T


def pos_quat(T):
    return T[:3, 3].copy(), Rot.from_matrix(T[:3, :3]).as_quat()  # xyzw


def T_from_pos_quat(p, q_xyzw) -> np.ndarray:
    return make_T(Rot.from_quat(q_xyzw).as_matrix(), p)


def rot_angle_deg(R) -> float:
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(R).as_rotvec())))


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def fmt_T(T) -> str:
    p, q = pos_quat(T)
    rpy = Rot.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
    return (f"xyz [{p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}] m   rpy [{rpy[0]:+.1f} {rpy[1]:+.1f} {rpy[2]:+.1f}] deg")


# ----------------------------------------------------------------------------- config
def expand(p: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(p)))


def franka_description() -> str:
    """Folder of the Franka robot model: the one of the sourced workspace, which is the one the running robot uses. Robot
    file, its includes and meshes then all belong to the same version (2026-12-28: this PC has two that do not mix)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory("franka_description")
    except Exception:  # noqa: BLE001
        raise RuntimeError("no franka_description: source the Franka workspace first (the one the robot is launched from)")


def default_config_path() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory(PKG), "config", "pick_assemble.yaml")
        if os.path.isfile(p):
            return p
    except Exception:  # noqa: BLE001
        pass
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "pick_assemble.yaml")


def load_config(path: str | None = None) -> dict:
    with open(path or default_config_path()) as f:
        return yaml.safe_load(f)


def apply_dotted(cfg: dict, overrides: dict) -> dict:
    """{'a.b.c': v} -> cfg['a']['b']['c'] = v on a deep copy."""
    out = copy.deepcopy(cfg)
    for key, val in (overrides or {}).items():
        node = out
        *parents, last = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[last] = copy.deepcopy(val)
    return out


def data_dir(cfg: dict, *sub) -> str:
    d = os.path.join(expand(cfg["vision"]["data_dir"]), *sub)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    raise TypeError(type(x))


# ----------------------------------------------------------------------------- calibration
class Calibration:
    """The two overhead-camera calibrations and what follows from them.

    T_heal_camlink / T_franka_camlink : pose of the driver's camera_link in each base (tuned 2026-12-14)
    T_franka_world                    : world (= HEAL base) -> Franka base, derived from the camera
    """

    def __init__(self, cfg: dict):
        c = cfg["camera"]
        self.T_heal_camlink = orthonormalize(c["T_heal_camlink"])
        self.T_franka_camlink = orthonormalize(c["T_franka_camlink"])
        # point in world -> same point in the Franka base
        self.T_franka_world = self.T_franka_camlink @ inv_T(self.T_heal_camlink)

    def to_franka(self, T_world):
        return self.T_franka_world @ np.asarray(T_world, float)

    def point_to_franka(self, p_world):
        return (self.T_franka_world @ np.r_[np.asarray(p_world, float), 1.0])[:3]

    def franka_base_in_world(self):
        return inv_T(self.T_franka_world)


def ask_operator(prompt: str) -> str:
    """One answer typed AFTER the prompt appears, lower case. Keys pressed earlier (while an arm was moving) are
    thrown away: on 2026-12-23 a stray '\\' typed during a move aborted the next step, and a double Enter would have
    approved it unseen. An answer without any letter or digit ('\\', ']', an arrow key) is asked again; nothing
    moves meanwhile."""
    import re
    import sys
    while True:
        print(prompt, end="", flush=True)
        if sys.stdin.isatty():
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        raw = input()
        a = re.sub(r"\x1b(\[[0-9;]*[A-Za-z~]|O[A-Za-z])", "", raw).strip().lower()
        if not raw.strip() or any(c.isalnum() for c in a):
            return a
        print("   (stray key ignored - nothing moved, asking again)")
