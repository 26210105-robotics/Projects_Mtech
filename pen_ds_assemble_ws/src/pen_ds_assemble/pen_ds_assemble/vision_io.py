"""Overhead-camera pen detection: ROS camera topics -> Vision_assembly (imported read-only) -> parts in world.

Adapted from heal_eye_in_hand/pen_io.py (RosFrameSource): the RealSense ROS driver owns the camera,
Vision_assembly only receives frames. The camera is fixed, so the camera pose is the overhead calibration:
T_world_cam = T_heal_camlink @ T_camlink_coloroptical (the latter from the driver's own TF).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from .common import Calibration, T_from_pos_quat, apply_dotted, data_dir, expand, save_json


def import_vision_assembly(path: str):
    root = expand(path)
    if not os.path.isfile(os.path.join(root, "vision", "scan.py")):
        raise FileNotFoundError(f"Vision_assembly not found at {root}")
    if root not in sys.path:
        sys.path.insert(0, root)
    from vision import load_config
    from vision.camera import Frame, Intrinsics
    from vision.scan import Scanner, draw_world
    return dict(load_config=load_config, Frame=Frame, Intrinsics=Intrinsics, Scanner=Scanner,
                draw_world=draw_world, root=root)


def _stamp(st) -> float:
    return st.sec + st.nanosec * 1e-9


class CameraListener(Node):
    """Keeps recent colour + aligned depth frames and the intrinsics."""

    def __init__(self, cfg: dict, name="pen_camera"):
        super().__init__(name)
        from cv_bridge import CvBridge
        c = cfg["camera"]
        self._br = CvBridge()
        self._lock = threading.Lock()
        self._cq, self._dq = deque(maxlen=12), deque(maxlen=24)
        self.K = None
        self.create_subscription(Image, c["color_topic"], self._color, qos_profile_sensor_data)
        self.create_subscription(Image, c["depth_topic"], self._depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, c["info_topic"], self._info, qos_profile_sensor_data)

    def _color(self, m):
        img = self._br.imgmsg_to_cv2(m, desired_encoding="bgr8")
        with self._lock:
            self._cq.append((_stamp(m.header.stamp), img))

    def _depth(self, m):
        d = self._br.imgmsg_to_cv2(m, desired_encoding="passthrough")
        d = d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else np.nan_to_num(d.astype(np.float32))
        with self._lock:
            self._dq.append((_stamp(m.header.stamp), d))

    def _info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def pair(self, max_dt: float, timeout_s: float = 2.0):
        """One colour and one depth image of the same moment (stamps within max_dt), taken after this call: for a picture
        while an arm moves."""
        with self._lock:
            after = max([q[-1][0] for q in (self._cq, self._dq) if q] or [-1.0])
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self._lock:
                c = [(abs(a[0] - b[0]), a[1], b[1]) for a in self._cq for b in self._dq if min(a[0], b[0]) > after]
            c = [x for x in c if x[0] <= max_dt]
            if c and self.K is not None:
                return min(c, key=lambda x: x[0])[1:]
            time.sleep(0.02)
        raise RuntimeError(f"camera: no colour + depth pair within {max_dt * 1000:.0f} ms")

    def frames(self, n_depth: int, timeout_s: float = 15.0):
        """Newest colour image + median of the newest n_depth aligned depth frames taken after this call."""
        t_start = time.time()
        with self._lock:
            after = self._dq[-1][0] if self._dq else -1.0
        while True:
            with self._lock:
                dq = [d for d in self._dq if d[0] > after]
                cq = list(self._cq)
            if len(dq) >= n_depth and cq and self.K is not None:
                break
            if time.time() - t_start > timeout_s:
                raise RuntimeError(f"camera: got {len(dq)}/{n_depth} depth frames, colour {len(cq)}, "
                                   f"camera_info {'yes' if self.K is not None else 'no'} - is the RealSense "
                                   "running with align_depth.enable:=true?")
            time.sleep(0.02)
        img = cq[-1][1]
        stack = np.stack([d for _, d in dq[-n_depth:]]).astype(np.float32)
        if stack.shape[1:] != img.shape[:2]:
            raise RuntimeError(f"depth {stack.shape[1:]} not aligned to colour {img.shape[:2]}: use the "
                               "aligned_depth_to_color topic")
        stack[stack == 0] = np.nan
        with np.errstate(all="ignore"):
            depth = np.nan_to_num(np.nanmedian(stack, axis=0)).astype(np.float32)
        return img, depth, self.K.copy()


class DepthOnCall(Node):
    """Depth of a second camera, received only while frames() waits for it: its pictures must not load the network and the
    computer while the arms move. The thread that spins this node calls tick() between two spins."""

    def __init__(self, cfg: dict, name="pen_camera2"):
        super().__init__(name)
        from cv_bridge import CvBridge
        self._br, self._c = CvBridge(), cfg["camera"]
        self._want, self._subs, self._got, self._K = threading.Event(), [], [], None

    def tick(self):
        if self._want.is_set() and not self._subs:
            self._subs = [self.create_subscription(Image, self._c["depth_topic"], self._depth, qos_profile_sensor_data),
                          self.create_subscription(CameraInfo, self._c["info_topic"], self._info, qos_profile_sensor_data)]
        elif self._subs and not self._want.is_set():
            for s in self._subs:
                self.destroy_subscription(s)
            self._subs = []

    def _depth(self, m):
        d = self._br.imgmsg_to_cv2(m, desired_encoding="passthrough")
        self._got.append(d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else np.nan_to_num(d.astype(np.float32)))

    def _info(self, m):
        self._K = np.array(m.k, float).reshape(3, 3)

    def frames(self, n_depth: int, timeout_s: float = 10.0):
        """(None, median of n_depth depth pictures taken after this call, K)."""
        self._got, self._K, t0 = [], None, time.time()
        self._want.set()
        try:
            while len(self._got) < n_depth or self._K is None:
                if time.time() - t0 > timeout_s:
                    raise RuntimeError(f"camera: got {len(self._got)}/{n_depth} depth pictures, camera_info "
                                       f"{'yes' if self._K is not None else 'no'}")
                time.sleep(0.02)
        finally:
            self._want.clear()
        a = np.stack(self._got[-n_depth:])
        a[a == 0] = np.nan
        with np.errstate(all="ignore"):
            return None, np.nan_to_num(np.nanmedian(a, axis=0)).astype(np.float32), self._K.copy()


def lookup_camlink_to_optical(node: Node, cfg: dict, timeout_s: float = 5.0) -> np.ndarray:
    """camera_link -> colour optical frame from the RealSense driver's TF (internal to the camera tree)."""
    import tf2_ros
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf, node)
    c = cfg["camera"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rclpy.spin_once(node, timeout_sec=0.05)
        try:
            t = buf.lookup_transform(c["link_frame"], c["optical_frame"], rclpy.time.Time()).transform
            return T_from_pos_quat([t.translation.x, t.translation.y, t.translation.z],
                                   [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError(f"no TF {c['link_frame']} -> {c['optical_frame']} from the camera driver")


def _flip_part(p):
    """Swap a part's two ends (assembly end <-> other end): 180 deg about its z."""
    from scipy.spatial.transform import Rotation
    p["assembly_end_base_m"], p["other_end_base_m"] = p["other_end_base_m"], p["assembly_end_base_m"]
    R = np.asarray(p["R_base_part"], float).copy()
    R[:, 0] *= -1
    R[:, 1] *= -1
    p["R_base_part"] = R.tolist()
    p["quat_base_part_xyzw"] = Rotation.from_matrix(R).as_quat().tolist()


def _rect_fill(blob):
    """(convex hull area / its minimum-area rectangle area, hull) of a 0/1 blob."""
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    (_, (rw, rh), _) = cv2.minAreaRect(hull)
    return cv2.contourArea(hull) / max(rw * rh, 1.0), hull


def paper_mask(color, pc: dict) -> np.ndarray:
    """uint8 mask (1 = on a white sheet): bright, unsaturated regions bigger than min_area_px, filled to their
    convex hull (parts lying on the sheet are inside it), then shrunk by erode_px so sheet edges never count."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    bright = ((hsv[..., 2] >= int(pc["v_min"])) & (hsv[..., 1] <= int(pc["s_max"]))).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    mask = np.zeros(bright.shape, np.uint8)
    min_area, fill_min = int(pc["min_area_px"]), float(pc.get("min_rect_fill", 0.9))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        blob = (lab == i).astype(np.uint8)
        fill, hull = _rect_fill(blob)
        # a sheet is a rectangle: its hull fills its minimum-area rectangle (robot links / round shapes do not)
        if fill >= fill_min:
            cv2.fillPoly(mask, [hull], 1)
            continue
        # 2026-12-16: a white robot link touching a white tray in the image merges the two into one blob that is
        # not rectangular, and the whole tray vanished (Franka's home after a run). Erode the blob step by step
        # until a part separates that is a rectangle again, grow that part back inside the blob, keep it.
        for k in range(5, int(pc.get("split_max_px", 30)) + 1, 5):
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            m, plab, pst, _ = cv2.connectedComponentsWithStats(cv2.erode(blob, ker), 8)
            hulls = []
            for j in range(1, m):
                if pst[j, cv2.CC_STAT_AREA] < min_area:
                    continue
                pf, ph = _rect_fill(cv2.dilate((plab == j).astype(np.uint8), ker) & blob)
                if pf >= fill_min:
                    hulls.append(ph)
            if hulls:
                for ph in hulls:
                    cv2.fillPoly(mask, [ph], 1)
                break
    e = int(pc.get("erode_px", 0))
    if e > 0:
        mask = cv2.erode(mask, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    return mask


class PenDetector:
    """One detection = one overhead view through Vision_assembly's Scanner, fused parts in WORLD (HEAL base)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.va = import_vision_assembly(cfg["vision"]["vision_assembly_path"])
        self.va_cfg = apply_dotted(self.va["load_config"](), cfg["vision"].get("va_overrides") or {})
        self.va_cfg["robot"]["base_frame"] = cfg["frames"]["world"]
        self.calib = Calibration(cfg)

    def detect(self, color, depth, K, T_camlink_opt, save: bool = True, mask=None, plane=None):
        """mask, plane: use this sheet mask (uint8, 1 = sheet) and this table plane instead of finding them."""
        h, w = color.shape[:2]
        color_raw = color
        depth_raw = depth
        pc = self.cfg["vision"].get("paper_only") or {}
        if not pc.get("enabled"):
            mask = None
        else:
            # Only the white sheets exist for the detector: everything else is painted sheet-white (nothing
            # to segment) and its depth removed (the table plane is fitted to the sheets).
            mask = paper_mask(color, pc) if mask is None else mask
            self.last_mask = mask
            if mask.sum() == 0:
                raise RuntimeError("no white sheet found in the image (vision.paper_only)")
            color = color.copy()
            depth = depth.copy()
            sheet = np.median(color[mask > 0], axis=0).astype(np.uint8)
            color[mask == 0] = sheet
            depth[mask == 0] = 0.0
        intr = self.va["Intrinsics"](w, h, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        frame = self.va["Frame"](color, depth, intr)
        T_world_cam = self.calib.T_heal_camlink @ T_camlink_opt
        out_dir = data_dir(self.cfg, "detections", time.strftime("%Y%m%d_%H%M%S"))
        sc = self.va["Scanner"](self.va_cfg, out_dir=out_dir, save=save)
        if mask is not None:
            # Vision_assembly keeps only ONE connected table region (the one under the image centre); with
            # several sheets the others would be dropped. In paper mode the table is exactly the sheets.
            sheets = mask > 0
            sc.det.table_mask = lambda _frame: sheets
        if plane is not None:                 # with arms over the trays the fit can land on another sheet
            sc.det.set_plane(plane)
            sc.det.refit_plane = lambda _frame: 1.0
        view = sc.add_frame(frame, T_world_cam, time.time())
        self.last_plane = sc.det.plane
        res = sc.finish()
        self._cap_open_end(res, color_raw, T_world_cam, intr)
        roi = self.cfg["vision"]["roi_world_xy"]
        Tc = np.linalg.inv(T_world_cam)
        for p in res["parts"]:
            c = np.asarray(p["center_base_m"])
            p["in_roi"] = bool(roi["x"][0] <= c[0] <= roi["x"][1] and roi["y"][0] <= c[1] <= roi["y"][1])
            if mask is not None:          # paper mode: the part must lie on a sheet (ROI box not used)
                q = Tc[:3, :3] @ c + Tc[:3, 3]
                u, v = int(round(intr.fx * q[0] / q[2] + intr.ppx)), int(round(intr.fy * q[1] / q[2] + intr.ppy))
                p["in_roi"] = bool(0 <= v < h and 0 <= u < w and mask[v, u] > 0)
            box = (self.cfg["vision"].get("part_area_world") or {}).get(p["label"])
            if box is not None and not (box["x"][0] <= c[0] <= box["x"][1]):
                p["in_roi"] = False       # e.g. Franka's black jaws at the pen tray, taken for caps (2026-12-24)
        self._attachment_grasps(res)
        if mask is not None:
            self._finger_clearance(res, depth_raw, T_world_cam, intr)
        self._neighbours(res)
        res["view"] = view
        res["T_world_cam"] = T_world_cam.tolist()
        res["out_dir"] = out_dir
        overlay = self.va["draw_world"](sc.last_overlay if sc.last_overlay is not None else color, res,
                                        T_world_cam, intr)
        if mask is not None:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnts, -1, (0, 255, 255), 2)
        else:
            self._draw_roi(overlay, T_world_cam, intr, res.get("table_height_m"))
        res["overlay_path"] = os.path.join(out_dir, "result.png")
        cv2.imwrite(res["overlay_path"], overlay)
        save_json(os.path.join(out_dir, "result.json"), res)
        return res, overlay

    def _cap_open_end(self, res, color, T_world_cam, intr):
        """Caps whose ends Vision_assembly left unknown: decide the open end by flat-vs-dome (end_cue.py),
        then re-plan the grasps (a cap with known ends becomes pickable)."""
        cc = self.cfg["vision"].get("cap_end_cue") or {}
        if not cc.get("enabled", True):
            return
        from vision.grasp import plan_grasps
        from .end_cue import flat_end
        Tc = np.linalg.inv(T_world_cam)

        def px(p):
            q = Tc[:3, :3] @ np.asarray(p, float) + Tc[:3, 3]
            return np.array([intr.fx * q[0] / q[2] + intr.ppx, intr.fy * q[1] / q[2] + intr.ppy])
        changed = False
        check_known = bool(cc.get("check_known", False))
        # 2026-12-16 (user): caps are always laid in the tray with the OPEN end toward Franka. With
        # cap_open_end_toward_world set, that end is the open end - no vote / flat-dome guess needed - for every
        # cap whose axis is within ~70 deg of that direction (a cap lying across it falls back to the cues below).
        tw = self.cfg["vision"].get("cap_open_end_toward_world")
        ruled = set()
        if tw is not None:
            tw = np.asarray(tw, float)
            tw = tw / np.linalg.norm(tw)
            min_cos = float(self.cfg["vision"].get("cap_open_end_min_cos", 0.34))
            for p in res["parts"]:
                if p["label"] != "cap":
                    continue
                a, o = np.asarray(p["assembly_end_base_m"]), np.asarray(p["other_end_base_m"])
                ax = a - o
                c = float(ax[:2] @ tw[:2]) / max(float(np.linalg.norm(ax[:2])), 1e-9)
                if abs(c) < min_cos:
                    p["direction_source_note"] = f"lies across the open-end rule direction (cos {c:+.2f})"
                    continue
                if c < 0:
                    _flip_part(p)
                if c < 0 or not p.get("direction_known"):
                    changed = True
                p["direction_known"] = True
                p["direction_source"] = "placement rule: open end toward Franka"
                ruled.add(id(p))
        for p in res["parts"]:
            if id(p) in ruled:
                continue
            if p["label"] != "cap" or (p.get("direction_known") and not check_known):
                continue
            a, o = np.asarray(p["assembly_end_base_m"]), np.asarray(p["other_end_base_m"])
            try:
                idx, rises = flat_end(color, px(a), px(o), cc.get("min_ratio", 1.3), cc.get("min_diff_px", 0.4))
            except ValueError as e:
                p["end_cue"] = f"failed: {e}"
                continue
            p["end_cue"] = dict(rise_px_asm_end=round(rises[0], 2), rise_px_other_end=round(rises[1], 2),
                                flat=("assembly_end" if idx == 0 else "other_end" if idx == 1 else "unclear"))
            if p.get("direction_known"):
                # 2026-12-15: a single-view vote (0.6) put cap #4's open end on the wrong side. Ends already
                # "known" from the vote are cross-checked: if the flat end disagrees, the cap is not used.
                if idx == 1:
                    p["direction_known"] = False
                    p["direction_source"] = "vote and flat/dome end cue disagree - not used"
                    p["pickable"] = False
                    p["pick_blocked"] = "open end unsure (vote vs end cue)"
                    changed = True
                elif idx == 0:
                    p["direction_source"] = "vote + flat/dome end cue agree"
                continue
            if idx is None:
                continue
            if idx == 1:                                  # the flat (open) end is the other one: flip the part
                _flip_part(p)
            p["direction_known"] = True
            p["direction_source"] = "flat/dome end cue"
            changed = True
        if changed:
            res["pick_order"] = plan_grasps(res["parts"], self.va_cfg)
            for p in res["parts"]:
                if p.get("pickable"):
                    p.pop("pick_blocked", None)

    def _attachment_grasps(self, res):
        """Gripper attachments: move each grasp to where the part's rear end sits in the pocket."""
        from vision.grasp import plan_grasps
        from . import plan
        for p in res["parts"]:
            arm = plan.PICKS.get(p["label"])
            if arm is None or plan.attachment(self.cfg, arm) is None:
                continue
            if p.get("pick_blocked") in ("fingers blocked by a neighbour", "another part lies across it"):
                p.pop("pick_blocked")                 # judged with the real jaws in _neighbours, not Vision_assembly's
                plan_grasps([p], self.va_cfg)
            if not p.get("pickable") or not isinstance(p.get("grasp"), dict):
                continue
            c, _ = plan.attachment_grasp_point(p, self.cfg, self.va_cfg)
            p["grasp"]["position_base_m"] = c.tolist()
            p["grasp"]["offset_along_part_mm"] = round(float(
                (c - np.asarray(p["center_base_m"])) @ np.asarray(p["R_base_part"])[:, 0]) * 1000, 1)

    def _neighbours(self, res):
        """Neighbours in the way of the jaws. blocked_by: the pick waits until these are gone. near: only under the OPEN
        jaws of an arm whose jaws pass over them (HEAL) - allowed, but caps with free space around go first."""
        from . import plan
        for p in res["parts"]:
            arm = plan.PICKS.get(p["label"])
            a = plan.attachment(self.cfg, arm) if arm else None
            if a is None or not p.get("pickable"):
                continue
            hit = plan.attachment_neighbours(p, res["parts"], self.cfg, self.va_cfg)
            hard = (plan.attachment_neighbours(p, res["parts"], self.cfg, self.va_cfg, closed=True)
                    if a.get("open_jaws_pass_over") else hit)
            p["blocked_by"] = [q["id"] for q in hard]
            p["near"] = [q["id"] for q in hit if q["id"] not in p["blocked_by"]]
            if hard:
                p["pickable"] = False
                p["pick_blocked"] = f"jaws would hit {hard[0]['label']} #{hard[0]['id']}"

    def _finger_clearance(self, res, depth_raw, T_world_cam, intr):
        """Parts in trays: refuse a grasp whose OPEN fingers would come down on the tray wall / rim. The camera
        reads the top of whatever is at a spot: every point of both pad footprints (fully open, plus margin) must
        read within max_above_surface_m of the sheet plane (a wall or rim reads up to ~7 cm higher)."""
        fc = self.cfg["vision"].get("finger_clearance") or {}
        if not fc.get("enabled", True):
            return
        from .plan import PICKS, attachment, attachment_jaw_span, surface_z
        Tc = np.linalg.inv(T_world_cam)
        h, w = depth_raw.shape
        tol = float(fc.get("max_above_surface_m", 0.015))
        for p in res["parts"]:
            g = p.get("grasp")
            if not p.get("pickable") or not isinstance(g, dict) or "R_base_grasp" not in g:
                continue
            o = (fc.get("open_width_m") or {}).get(p["label"])
            if o is None:
                continue
            c = np.asarray(g["position_base_m"], float)
            R = np.asarray(g["R_base_grasp"], float)
            half_w = 0.5 * float(fc.get("pad_width_m", 0.02))
            inner = 0.5 * float(o)
            outer = inner + float(fc.get("pad_thickness_m", 0.01)) + float(fc.get("margin_m", 0.005))
            arm = PICKS.get(p["label"])
            att = attachment(self.cfg, arm) if arm else None
            if att is not None:                                  # the attachments have their own jaw size
                half_w = 0.5 * float(att["jaw_width_m"])
                inner, outer = attachment_jaw_span(self.cfg, arm)
                outer += float(fc.get("margin_m", 0.005))
            worst = -np.inf
            for sy in (-1.0, 1.0):
                for d in np.linspace(inner, outer, max(3, int(np.ceil((outer - inner) / 0.0075)) + 1)):
                    for sx in (-half_w, 0.0, half_w):
                        q = c + R[:, 1] * sy * d + R[:, 0] * sx
                        zs = surface_z(self.cfg, q[0], q[1])
                        if zs is None:
                            zs = float(res.get("table_height_m") or c[2])
                        qc = Tc[:3, :3] @ np.array([q[0], q[1], zs]) + Tc[:3, 3]
                        u = int(round(intr.fx * qc[0] / qc[2] + intr.ppx))
                        v = int(round(intr.fy * qc[1] / qc[2] + intr.ppy))
                        if not (2 <= v < h - 2 and 2 <= u < w - 2):
                            worst = np.inf
                            continue
                        win = depth_raw[v - 2:v + 3, u - 2:u + 3]
                        win = win[win > 0]
                        if win.size == 0:
                            continue                      # no depth (dark spot): not evidence of a wall
                        dm = float(np.median(win))
                        ray = np.array([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, 1.0]) * dm
                        zw = float((T_world_cam[:3, :3] @ ray + T_world_cam[:3, 3])[2])
                        worst = max(worst, zw - zs)
            p["finger_height_above_sheet_mm"] = None if not np.isfinite(worst) else round(worst * 1000, 1)
            if worst > tol:
                p["pickable"] = False
                p["pick_blocked"] = ("open fingers would land on the tray wall/rim "
                                     f"({'off image' if not np.isfinite(worst) else f'{worst*1000:.0f} mm above the sheet'})")

    def _draw_roi(self, img, T_world_cam, intr, table_z):
        roi = self.cfg["vision"]["roi_world_xy"]
        z = table_z if table_z is not None else 0.0
        (x0, x1), (y0, y1) = roi["x"], roi["y"]
        pts = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        Tc = np.linalg.inv(T_world_cam)
        pc = (Tc[:3, :3] @ pts.T).T + Tc[:3, 3]
        uv = np.c_[intr.fx * pc[:, 0] / pc[:, 2] + intr.ppx, intr.fy * pc[:, 1] / pc[:, 2] + intr.ppy]
        cv2.polylines(img, [uv.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)


def usable_parts(res: dict, label: str, cfg: dict) -> list:
    """All pickable parts of this label inside the ROI (and with known ends when required); raises if there is none."""
    need_dir = label in (cfg["vision"].get("require_direction") or [])
    cands, why = [], []
    for p in res["parts"]:
        if p["label"] != label:
            continue
        if not p.get("in_roi"):
            why.append(f"#{p['id']} outside the ROI")
        elif not p.get("pickable"):
            why.append(f"#{p['id']} not pickable ({p.get('pick_blocked')})")
        elif need_dir and not p.get("direction_known"):
            why.append(f"#{p['id']} ends unknown (which end is the {p.get('assembly_end')}?)")
        else:
            cands.append(p)
    if not cands:
        raise RuntimeError(f"no usable {label}: " + ("; ".join(why) if why else "none detected"))
    return cands


def pick_convenient(res: dict, label: str, cfg: dict) -> dict:
    """The next part for the fast cycle: first those no open jaw has to pass over a neighbour for, then those an arm hid in the
    last check (their pose only gets older; the visible ones are checked again every cycle), then the ones with the most
    free space around them (1 cm steps), then the nearest."""
    def line(p):
        a, o = (np.asarray(p[k], float)[:2] for k in ("assembly_end_base_m", "other_end_base_m"))
        return o + np.linspace(0.0, 1.0, 30)[:, None] * (a - o)
    base = Calibration(cfg).franka_base_in_world()[:2, 3] if label == "housing" else np.zeros(2)
    lines = {p["id"]: line(p) for p in res["parts"] if p.get("assembly_end_base_m") and p.get("in_roi")}

    def key(p):
        gaps = [np.linalg.norm(lines[p["id"]][:, None] - L[None], axis=2).min() for k, L in lines.items() if k != p["id"]]
        return (bool(p.get("near")), not p.get("unseen"), -int(min(gaps + [0.08]) / 0.01),
                float(np.linalg.norm(np.asarray(p["center_base_m"])[:2] - base)))
    return min(usable_parts(res, label, cfg), key=key)


def pick_part(res: dict, label: str, cfg: dict) -> dict:
    """Best pickable part of this label inside the ROI (and with known ends when required)."""
    cands = usable_parts(res, label, cfg)
    cands = [p for p in cands if not p.get("near")] or cands
    pn = cfg["vision"].get("prefer_near_base") or {}
    if pn.get("enabled"):
        # the raised trays are at the edge of the arms' reach (HEAL especially): of the confident parts take the
        # one nearest to the robot that picks it (housing: Franka, cap: HEAL)
        base = np.zeros(3)
        if label == "housing":
            base = Calibration(cfg).franka_base_in_world()[:3, 3]
        good = [p for p in cands if p.get("confidence", 0.0) >= float(pn.get("min_confidence", 0.5))] or cands
        return min(good, key=lambda p: float(np.linalg.norm(np.asarray(p["center_base_m"])[:2] - base[:2])))
    return max(cands, key=lambda p: p.get("confidence", 0.0))


def without(res: dict, gone) -> dict:
    """The detection after the parts with these ids were taken away: what only they blocked is pickable again."""
    gone, parts = set(gone), []
    for p in res["parts"]:
        if p["id"] in gone:
            continue
        p = dict(p)
        if p.get("blocked_by") or p.get("near"):
            was = bool(p.get("blocked_by"))
            p["blocked_by"] = [k for k in p.get("blocked_by") or [] if k not in gone]
            p["near"] = [k for k in p.get("near") or [] if k not in gone]
            if was and not p["blocked_by"]:
                p["pickable"] = True
                p.pop("pick_blocked", None)
        parts.append(p)
    return dict(res, parts=parts)


class Tracker:
    """The parts of a run, checked again by the camera while the arms work.

    An arm over a tray hides parts: pixels that stand higher than in the picture before the run are the arm. A part under
    them keeps its last pose (marked 'unseen'). A visible part takes its new pose; one that is no longer found is not
    picked until it is seen again."""

    def __init__(self, det: PenDetector, res: dict, depth, K, T_lo):
        self.det, self.K, self.T_lo = det, K, T_lo
        self.res, self.depth0, self.mask0, self.plane0 = res, depth.copy(), det.last_mask, det.last_plane
        self.f = det.cfg["fast"]["recheck"]
        self.gone = set()
        self.T = det.calib.T_heal_camlink @ T_lo

    def take(self, *ids):
        self.gone.update(ids)

    def parts(self) -> dict:
        return without(self.res, self.gone)

    def _px(self, P):
        Tc = np.linalg.inv(self.T)
        q = np.asarray(P, float).reshape(-1, 3) @ Tc[:3, :3].T + Tc[:3, 3]
        return np.c_[self.K[0, 0] * q[:, 0] / q[:, 2] + self.K[0, 2], self.K[1, 1] * q[:, 1] / q[:, 2] + self.K[1, 2]]

    def arm_mask(self, depth):
        """uint8, 1 where something stands over the trays that was not there before the run (dilated)."""
        up = float(self.f["arm_height_m"])
        a0, a1 = self.depth0 > 0, depth > 0
        hi = (a0 & a1 & (self.depth0 - depth > up)) | (a0 & ~a1)               # black arm parts give no depth
        m = cv2.morphologyEx((hi & (self.mask0 > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= int(self.f["arm_min_px"])])
        k = 2 * int(self.f["arm_grow_px"]) + 1
        return cv2.dilate(keep.astype(np.uint8), np.ones((k, k), np.uint8))

    def _hidden(self, p, arm):
        a, o = (np.asarray(p[k], float) for k in ("assembly_end_base_m", "other_end_base_m"))
        uv = np.round(self._px(o + np.linspace(0, 1, 25)[:, None] * (a - o))).astype(int)
        h, w = arm.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return not ok.all() or bool(arm[uv[:, 1], uv[:, 0]].any())

    def update(self, color, depth, first=False):
        """New picture -> new poses. Returns the lines to log. first: the early look of a cycle, while HEAL still moves:
        only what is clearly found counts, nothing is declared lost or new."""
        arm = self.arm_mask(depth)
        mask = (self.mask0 * (arm == 0)).astype(np.uint8)
        new, _ = self.det.detect(color, depth, self.K, self.T_lo, save=False, mask=mask, plane=self.plane0)
        return self.merge(new["parts"], lambda p: self._hidden(p, arm),
                          np.where(arm > 0, self.depth0, depth).astype(np.float32), first)

    def merge(self, found, hidden, depth, first=False):
        log = []
        found = [p for p in found if p["label"] in ("housing", "cap") and p.get("in_roi") and p.get("direction_known")
                 and isinstance(p.get("grasp"), dict) and not hidden(p)]
        old = [p for p in self.res["parts"] if p["id"] not in self.gone]
        fixed, free = [], []
        for p in old:
            (fixed if p["label"] not in ("housing", "cap") or not p.get("in_roi") or hidden(p) else free).append(p)

        def off(p, q):
            return float(np.linalg.norm(np.asarray(p["center_base_m"])[:2] - np.asarray(q["center_base_m"])[:2]))
        pairs = sorted(((off(p, q), i, j) for i, p in enumerate(free) for j, q in enumerate(found)
                        if p["label"] == q["label"]), key=lambda t: t[0])
        got, used = {}, set()
        for d, i, j in pairs:
            if d <= float(self.f["match_m"]) and i not in got and j not in used:
                got[i] = j
                used.add(j)
        lost = 0 if first else sum(i not in got and not p.get("lost") for i, p in enumerate(free))
        if lost > max(1, len(free) // 3):
            raise RuntimeError(f"{lost} of {len(free)} parts in view not found at once")
        if first:
            self.missed = {free[i]["id"] for i in range(len(free)) if i not in got}
            self._early = {free[i]["id"] for i in got}
        for p in fixed:                                       # hidden now, but maybe seen in this cycle's early look
            p["unseen"] = first or p["id"] not in getattr(self, "_early", ())
        out = list(fixed)
        for i, p in enumerate(free):
            if i not in got and first:
                p["unseen"] = True
                out.append(p)
                continue
            if i not in got:
                p["unseen"], p["lost"] = True, True
                log.append(f"{p['label']} #{p['id']} not found any more: left alone")
                out.append(p)
                continue
            q = found[got[i]]
            u, v = (np.asarray(x["R_base_part"], float)[:2, 0] for x in (p, q))
            ang = float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
            d = off(p, q)
            if d > float(self.f["same_m"]) or ang > float(self.f["same_deg"]) or p.get("lost"):
                log.append(f"{p['label']} #{p['id']} moved {d * 1000:.0f} mm / {ang:.0f} deg: using the new pose")
                q = dict(q, id=p["id"])
            else:
                q = p
            q["unseen"] = q["lost"] = False
            out.append(q)
        n = max([p["id"] for p in self.res["parts"]] + [-1]) + 1
        taken = [p for p in self.res["parts"] if p["id"] in self.gone]
        for j, q in enumerate(found):
            if first or j in used or any(p["label"] == q["label"] and off(p, q) < 0.02 for p in out):
                continue
            back = next((p for p in taken if p["label"] == q["label"] and off(p, q) < 0.02), None)
            log.append(f"{q['label']} #{n} is new on the sheet" if back is None else
                       f"WARNING: {q['label']} #{back['id']} still lies in the tray - its pick missed? Now #{n}")
            out.append(dict(q, id=n, unseen=False))
            n += 1
        for p in out:                                         # judge walls and neighbours again
            if isinstance(p.get("grasp"), dict) and p.get("direction_known"):
                p["pickable"] = True
                for k in ("pick_blocked", "blocked_by", "near"):
                    p.pop(k, None)
        self.res = dict(self.res, parts=out + taken)
        now = dict(self.res, parts=out)
        if self.K is not None:
            h, w = depth.shape
            intr = self.det.va["Intrinsics"](w, h, *(float(self.K[a, b]) for a, b in ((0, 0), (1, 1), (0, 2), (1, 2))))
            self.det._finger_clearance(now, depth, self.T, intr)
        self.det._neighbours(now)
        for p in out:
            if p.get("lost"):
                p["pickable"], p["blocked_by"], p["pick_blocked"] = False, [], "not found any more"
        if not first:
            self._early = set()
        return log


def moved_by(p, q):
    """(metres, degrees) between two poses of a part on the sheet."""
    u, v = (np.asarray(x["R_base_part"], float)[:2, 0] for x in (p, q))
    c = u @ v / np.linalg.norm(u) / np.linalg.norm(v)
    return (float(np.linalg.norm(np.asarray(p["center_base_m"])[:2] - np.asarray(q["center_base_m"])[:2])),
            float(np.degrees(np.arccos(np.clip(c, -1, 1)))))


class LastCheck:
    """The pen and the cap the arms are on their way to, checked until just before the grasp.

    A part counts as moved when two pictures in a row show it at the same new pose (a hand still pushing it, or an arm's
    shadow, does not). A part under an arm cannot be checked: it keeps its pose. look() returns what an arm shall pick
    instead, best first: the part at its new pose, else others of its kind."""
    ARM = dict(housing="franka", cap="heal")

    def __init__(self, tr: Tracker, pictures, pick, on_used=lambda *a: None, log=lambda s: None):
        """pictures(): one (color, depth, ...). pick: vision_io.pick_convenient. on_used(which, i, part, end, off)."""
        self.tr, self.pictures, self.pick, self.on_used, self.log = tr, pictures, pick, on_used, log
        self.f = tr.det.cfg["fast"]["last_check"]
        self.part, self.done = {}, []

    def start(self, c):
        self.sync()
        self.part = dict(franka=c.pen, heal=c.cap)
        self.prev, self.miss, self.busy = {}, dict(franka=0, heal=0), set()
        self.sent, self.seen, self.looks = (dict(franka=0, heal=0) for _ in range(3))
        self.done = []

    def used(self, which, i, part, end, off):
        """An arm has planned again with this part (called from another thread than look)."""
        self.on_used(which, i, part, end, off)
        self.done.append((which, part))

    def sync(self):
        """Books the parts the arms took instead."""
        while self.done:
            which, part = self.done.pop(0)
            if part["id"] != self.part[which]["id"]:
                self.tr.gone.discard(self.part[which]["id"])
                self.tr.take(part["id"])
            self.part[which] = part
            self.busy.discard(which)
            self.prev.pop(which, None)
            self.miss[which] = 0

    def look(self, arms) -> dict:
        self.sync()
        pic = self.pictures()
        ids = {p["id"] for p in self.part.values()}
        early = getattr(self.tr, "_early", set())
        self.tr.gone -= ids
        try:
            self.tr.update(*pic[:2], first=True)
            now = {p["id"]: p for p in self.tr.res["parts"]}
            missed = set(self.tr.missed)
        finally:
            self.tr.gone |= ids
            self.tr._early = early                          # belongs to the early look of the cycle
        out = {}
        for w in arms:
            self.looks[w] += 1
            if w in self.busy or self.sent[w] >= int(self.f["max_corrections"]):
                continue
            old, p = self.part[w], now.get(self.part[w]["id"])
            if p is None:
                continue
            if p["id"] in missed:
                self.prev.pop(w, None)
                self.miss[w] += 1
                if self.miss[w] >= 2:
                    others = self._others(p)
                    if others:                              # last choice: where it was, the camera may be wrong
                        self._send(out, w, others + [old], f"{p['label']} #{p['id']} is gone")
                continue
            self.miss[w] = 0
            if p.get("unseen"):
                self.prev.pop(w, None)
                continue
            self.seen[w] += 1
            d, a = moved_by(old, p)
            if d <= float(self.f["move_m"]) and a <= float(self.f["move_deg"]):
                self.prev.pop(w, None)
                continue
            before, self.prev[w] = self.prev.get(w), dict(p)
            if before is None:
                continue
            d2, a2 = moved_by(before, p)
            if d2 > float(self.f["move_m"]) or a2 > float(self.f["move_deg"]):
                continue                                    # still moving
            cands = ([dict(p)] if p.get("pickable") else []) + self._others(p)
            what = f"{p['label']} #{p['id']} moved {d * 1000:.0f} mm / {a:.0f} deg"
            if not cands:
                from .fast import NoPart
                raise NoPart(f"{what}, cannot be picked there ({p.get('pick_blocked')}) and there is no other one")
            self._send(out, w, cands, what)
        return out

    def _send(self, out, w, cands, what):
        out[w] = cands
        self.busy.add(w)
        self.sent[w] += 1
        self.log(f"   [camera] {what}: {w} gets a new path to #{cands[0]['id']}")

    def _others(self, p, n=2):
        """Up to n other pickable parts of this kind; p still lies in the way."""
        mine = {x["id"] for x in self.part.values()}
        left = without(self.tr.res, self.tr.gone - {p["id"]})
        out = []
        while len(out) < n:
            skip = mine | {o["id"] for o in out}
            try:
                out.append(self.pick(dict(left, parts=[x for x in left["parts"] if x["id"] not in skip]), p["label"],
                                     self.tr.det.cfg))
            except RuntimeError:
                break
        return out

    def summary(self):
        self.sync()
        return ["checked before the grasp: " + ", ".join(
            f"{self.part[w]['label']} #{self.part[w]['id']} seen in {self.seen[w]} of {self.looks[w]} pictures"
            + (f", {self.sent[w]} new path(s)" if self.sent[w] else "") for w in ("franka", "heal"))]
