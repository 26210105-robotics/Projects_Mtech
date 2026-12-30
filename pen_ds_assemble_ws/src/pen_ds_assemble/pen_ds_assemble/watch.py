"""Pause when something that is not an arm comes into the work area ('fast --watch', or 'pick_assemble watch' to try it
without moving). It uses the overhead depth camera.

NOT A SAFETY DEVICE. The camera gives about 5 pictures a second and the arms need time to stop: up to about 1.5 seconds pass,
in which an arm can still move tens of centimetres. It does not see: black or shiny things without depth, anything hidden
below or close to an arm, things lower than up_m, and things that stood there before the start. The E-stop stays in hand.

How: a depth picture before the start is the empty scene. Later, pixels that are clearly closer to the camera and do not
belong to an arm (its shape at the measured joint angles, made margin_m thicker) are something new. Both arms then slow
down along their paths and stand still (fast.Drive.run). No picture or no joint angles for stale_s: also a pause.

Going on: something that has moved right up to an arm or to the pen in its hand can no longer be told from the arm, so "not
seen any more" does not mean "gone". The arms therefore go on only after the operator has looked and pressed Enter
(resume: ask). The pen counts as part of Franka's hand: around hand and pen only pen_margin_m is left out."""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

DEFAULTS = dict(up_m=0.08, margin_m=0.08, pen_margin_m=0.04, max_speed=0.3, resume="ask", min_area_px=150, big_area_px=600, frames=2, clear_s=3.0, stale_s=1.0,
                window_s=0.6, box=dict(x=[-1.10, 0.15], y=[-0.05, 0.75], z=[0.38, 1.05]),
                models="~/Saikrishna/pen_ds_assemble_ws/curobo_server/robots")


def params(cfg) -> dict:
    return dict(DEFAULTS, **(cfg.get("watch") or {}))


class Hold:
    """What the arms ask 100 times a second. Shared between processes."""

    def __init__(self, ctx, stale_s=1.0):
        self.ev, self.beat, self.stale_s = ctx.Event(), ctx.Value("d", 0.0), float(stale_s)
        self.yes, self.ask = ctx.Event(), False                 # ask: only the operator (yes) ends a pause

    def held(self, now) -> bool:
        return self.ev.is_set() or now - self.beat.value > self.stale_s       # the watcher died or is blind: pause, too

    def alive(self):
        self.beat.value = time.monotonic()


class Shape:
    """An arm as spheres (the files of curobo_server/make_robots.py: they enclose the links, the gripper and a held part)."""

    def __init__(self, folder, name, base, margin=0.0, tool_margin=None):
        """margin, tool_margin: around the links / around the hand with what it holds."""
        folder = os.path.expanduser(folder)
        self.base = np.asarray(base, float)
        with open(os.path.join(folder, name + ".json")) as f:
            d = json.load(f)
        self.names, self.joints = list(d["joints"]), []
        for j in ET.parse(os.path.join(folder, name + ".urdf")).getroot().findall("joint"):
            o, A = j.find("origin"), np.eye(4)
            A[:3, 3] = [float(v) for v in o.get("xyz").split()]
            A[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
            child = j.find("child").get("link")
            s = np.array(d["spheres"][child], float).reshape(-1, 4)
            s = np.c_[s, np.full(len(s), margin if child != d["tool"] or tool_margin is None else tool_margin)]
            self.joints.append((A, None if j.get("type") == "fixed" else self.names.index(j.get("name")), s))
        self.root = np.array(d["spheres"][d["base"]], float).reshape(-1, 4)
        self.root = np.c_[self.root, np.full(len(self.root), margin)]

    def spheres(self, q):
        """(n, 5): centre in the world, radius, margin."""
        T, out = self.base, [self._put(self.base, self.root)]
        for A, k, s in self.joints:
            T = T @ A
            if k is not None:
                R = np.eye(4)
                R[:3, :3] = Rot.from_rotvec([0.0, 0.0, float(q[k])]).as_matrix()
                T = T @ R
            out.append(self._put(T, s))
        return np.vstack(out)

    @staticmethod
    def _put(T, s):
        return np.c_[s[:, :3] @ T[:3, :3].T + T[:3, 3], s[:, 3:]]


class Finder:
    """Finds what is new in a depth picture. Works at half resolution."""

    def __init__(self, p, K, T_world_cam):
        self.p, self.K, self.T = p, np.asarray(K, float) * [[0.5], [0.5], [1.0]], np.asarray(T_world_cam, float)
        self.Tc, self.ref, self.deeper = np.linalg.inv(self.T), None, None

    @staticmethod
    def _half(depth):
        return cv2.medianBlur(np.asarray(depth, np.float32)[::2, ::2].copy(), 5)

    def _heights(self, d):
        h, w = d.shape
        if getattr(self, "_rays", None) is None or self._rays.shape[:2] != (h, w):
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            r = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u, float)], -1)
            self._rays = (r @ self.T[:3, :3].T).astype(np.float32)
        return self._rays * d[..., None] + self.T[:3, 3].astype(np.float32)

    def start(self, depths):
        a = np.stack([self._half(d) for d in depths])
        a[a == 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.ref = np.nan_to_num(np.nanmedian(a, axis=0)).astype(np.float32)
        self.deeper = np.zeros(self.ref.shape, np.uint8)

    def arm_mask(self, X, spheres):
        """1 where the picture shows an arm: inside its outline (the spheres are a little thicker than the links, so its
        blurred edges are in it), or a point in space within the margin of it. What is seen beside an arm but well above or
        below it is NOT arm."""
        h, w = X.shape[:2]
        m, Y = np.zeros((h, w), np.uint8), X[::3, ::3].copy()          # the distances on every third point: 4 mm apart
        near, (h3, w3) = np.zeros(Y.shape[:2], np.uint8), Y.shape[:2]
        P = spheres[:, :3] @ self.Tc[:3, :3].T + self.Tc[:3, 3]
        f, S = max(self.K[0, 0], self.K[1, 1]), spheres.astype(np.float32)
        for (x, y, z), s in zip(P, S):
            z = max(z, 0.05)
            c = int(self.K[0, 0] * x / z + self.K[0, 2]), int(self.K[1, 1] * y / z + self.K[1, 2])
            cv2.circle(m, c, int(np.ceil(min(f * s[3] / z, 4000))), 1, -1)
            r = s[3] + s[4]
            k = int(np.ceil(min(f * r / max(z - r, 0.05), 4000)))
            u0, u1 = max(c[0] - k, 0) // 3, min((c[0] + k) // 3 + 1, w3)
            v0, v1 = max(c[1] - k, 0) // 3, min((c[1] + k) // 3 + 1, h3)
            if u0 < u1 and v0 < v1:
                D = Y[v0:v1, u0:u1] - s[:3]
                near[v0:v1, u0:u1] |= (np.einsum("ijk,ijk->ij", D, D) < r * r).astype(np.uint8)
        return m | cv2.resize(near, (3 * w3, 3 * h3), interpolation=cv2.INTER_NEAREST)[:h, :w]

    def look(self, depth, spheres):
        """spheres: of both arms, at all joint angles of the last moments. Returns (found or None, picture for the file)."""
        d, b = self._half(depth), self.p["box"]
        X = self._heights(d)
        arm = self.arm_mask(X, spheres)
        inside = np.ones(d.shape, bool)
        for k, a in enumerate("xyz"):
            inside &= (X[..., k] >= b[a][0]) & (X[..., k] <= b[a][1])
        seen, free = d > 0, arm == 0
        new = seen & free & inside & (self.ref > 0) & (self.ref - d > float(self.p["up_m"]))
        # where nothing was known before the start (an arm stood there with no depth): only by its height
        new |= seen & free & inside & (self.ref == 0) & (X[..., 2] > b["z"][0] + float(self.p["up_m"]))
        m = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        # the scene behind an arm that has moved away: deeper than remembered, twice in a row
        back = seen & free & ((d > self.ref + 0.05) | ((self.ref == 0) & (X[..., 2] < b["z"][0])))
        self.deeper = np.where(back, self.deeper + 1, 0).astype(np.uint8)
        self.ref = np.where(self.deeper >= 2, d, self.ref)
        pic = np.dstack([np.clip(d / 1.5 * 255, 0, 255).astype(np.uint8)] * 3)
        pic[arm > 0] = pic[arm > 0] // 2 + np.array([90, 40, 0], np.uint8)
        pic[m > 0] = (0, 0, 255)
        if n < 2:
            return None, pic
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < int(self.p["min_area_px"]):
            return None, pic
        at = np.median(X[(m > 0) & (np.hypot(*(np.indices(d.shape)[::-1] - cen[i][:, None, None])) < 40)], axis=0)
        return dict(area=area, xyz=[round(float(v), 2) for v in at]), pic


class Decide:
    """From single pictures to pause / go on."""

    def __init__(self, p):
        self.p, self.hits, self.held, self.last = p, 0, False, -1e9

    def blind(self, now):
        """No pictures for a while: what happened meanwhile is not known. A pause like any other."""
        self.held, self.last = True, now

    def __call__(self, found, now):
        """Returns 'pause', 'go' or None (no change)."""
        if found:
            self.hits, self.last = self.hits + 1, now
            if not self.held and (self.hits >= int(self.p["frames"]) or found["area"] >= int(self.p["big_area_px"])):
                self.held = True
                return "pause"
            return None
        self.hits = 0
        if self.held and now - self.last >= float(self.p["clear_s"]):
            self.held = False
            return "go"
        return None


def child(cfg, hold, stop, q):
    """The watcher's process."""
    import signal
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    def log(s):
        q.put(("log", f"[watch] {s}"))
    try:
        _watch(cfg, hold, stop, log, q)
    except BaseException as e:  # noqa: BLE001
        hold.ev.set()                                                # blind: the arms stand still
        q.put(("watch_error", f"the watcher stopped: {e}"))


def _watch(cfg, hold, stop, log, q):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from cv_bridge import CvBridge
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from .common import Calibration, data_dir
    from .vision_io import lookup_camlink_to_optical
    p, cal, br = params(cfg), Calibration(cfg), CvBridge()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("ppa_watch")
    T = cal.T_heal_camlink @ lookup_camlink_to_optical(node, cfg)
    got, joints = dict(K=None, d=deque(maxlen=8), n=0), dict(franka=deque(maxlen=2000), heal=deque(maxlen=2000))

    def depth(m):
        d = br.imgmsg_to_cv2(m, desired_encoding="passthrough")
        got["d"].append(d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else np.nan_to_num(d.astype(np.float32)))
        got["n"] += 1

    def info(m):
        got["K"] = np.array(m.k, float).reshape(3, 3)

    def js(w, names):
        def f(m):
            if joints[w] and time.monotonic() - joints[w][-1][0] < 0.01:       # 100 a second are enough
                return
            v = dict(zip(m.name, m.position))
            if all(k in v for k in names):
                joints[w].append((time.monotonic(), [v[k] for k in names]))
        return f
    node.create_subscription(Image, cfg["camera"]["depth_topic"], depth, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, cfg["camera"]["info_topic"], info, qos_profile_sensor_data)
    m = float(p["margin_m"])
    shape = dict(franka=Shape(p["models"], "franka", cal.franka_base_in_world(), m, float(p["pen_margin_m"])),
                 heal=Shape(p["models"], "heal", np.eye(4), m))
    for w in shape:
        node.create_subscription(JointState, cfg[w]["joint_states_topic"], js(w, shape[w].names), qos_profile_sensor_data)
    ex = SingleThreadedExecutor()
    ex.add_node(node)

    def spheres(now):
        """Both arms at all their joint angles of the last window_s (the picture is a little older than the joints)."""
        out = []
        for w, s in shape.items():
            Q = [x for x in joints[w] if now - x[0] <= float(p["window_s"])]
            if not Q or now - Q[-1][0] > 0.3:
                return None
            Q = [np.array(x[1]) for x in Q[::max(len(Q) // 3, 1)] + [Q[-1]]]
            out.append(s.spheres(Q[-1]))
            out += [s.spheres(x) for x in Q[:-1] if np.abs(x - Q[-1]).max() > 0.004]      # standing still: once is enough
        return np.vstack(out)
    t0 = time.monotonic()
    while got["K"] is None or got["n"] < 6 or not all(joints.values()):
        ex.spin_once(timeout_sec=0.05)
        if stop.is_set():
            return
        if time.monotonic() - t0 > 15.0:
            raise RuntimeError(f"camera {'ok' if got['n'] else 'silent'}, joint angles from "
                               f"{[w for w in joints if joints[w]] or 'no arm'}")
    find, decide, seen, files = Finder(p, got["K"], T), Decide(p), got["n"], 0
    find.start(list(got["d"])[-5:])
    log("ready: the scene as it is now counts as empty")
    q.put(("watching",))
    folder, asked = data_dir(cfg, "watch"), False
    hold.alive()
    while not stop.is_set():
        ex.spin_once(timeout_sec=0.02)
        if got["n"] == seen:
            continue
        seen, now = got["n"], time.monotonic()
        S = spheres(now)
        if S is None:
            continue                                                 # no joint angles: no sign of life, the arms pause
        if now - hold.beat.value > float(p["stale_s"]):
            log("no pictures or joint angles for a moment: the arms pause")
            hold.ev.set()
            decide.blind(now)
            asked = False
        found, pic = find.look(got["d"][-1], S)
        if found and asked:                                          # came back while the operator was being asked
            asked = False
            hold.yes.clear()
        what = decide(found, now)
        if what == "pause":
            hold.ev.set()
            if files < 30:
                files += 1
                cv2.imwrite(os.path.join(folder, time.strftime("%Y%m%d_%H%M%S") + ".png"), pic)
            log(f"SOMETHING NEW at x {found['xyz'][0]:+.2f}  y {found['xyz'][1]:+.2f}  z {found['xyz'][2]:+.2f} m "
                f"({found['area']} px): both arms pause")
            asked = False
        elif what == "go" and not hold.ask:
            hold.ev.clear()
            log(f"clear for {float(p['clear_s']):.0f} s: the arms go on")
        elif what == "go":
            decide.held = True                                       # until the operator has looked
            if not asked:
                asked = True
                hold.yes.clear()
                q.put(("clear?",))
            elif hold.yes.is_set():
                asked = decide.held = False
                hold.yes.clear()
                hold.ev.clear()
                log("the arms go on")
        hold.alive()
    rclpy.try_shutdown()
