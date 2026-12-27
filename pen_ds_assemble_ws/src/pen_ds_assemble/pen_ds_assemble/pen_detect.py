"""Live overhead pen detection for tuning (no robot motion).

    ros2 run pen_ds_assemble pen_detect            # window with the overlay, re-detects every --period s
    ros2 run pen_ds_assemble pen_detect --once     # one detection, prints the parts, saves the overlay

Overlay: Vision_assembly's drawing (part axes, assembly-end dot, grasp bar) + the ROI box (yellow).
Keys in the window: q = quit, s = keep this detection's files (always saved under data/detections/).
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.executors import SingleThreadedExecutor

from .common import load_config
from .vision_io import CameraListener, PenDetector, lookup_camlink_to_optical


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--period", type=float, default=3.0)
    ap.add_argument("--config", default=None)
    args, _ = ap.parse_known_args(argv)
    cfg = load_config(args.config)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C -> KeyboardInterrupt; context stays valid for the stop
    tfn = rclpy.create_node("pen_detect_tf")
    T_lo = lookup_camlink_to_optical(tfn, cfg)
    tfn.destroy_node()
    cam = CameraListener(cfg, "pen_detect")
    ex = SingleThreadedExecutor()
    ex.add_node(cam)
    threading.Thread(target=ex.spin, daemon=True).start()
    det = PenDetector(cfg)
    try:
        while rclpy.ok():
            color, depth, K = cam.frames(int(cfg["camera"]["depth_frames"]))
            try:
                res, overlay = det.detect(color, depth, K, T_lo)
            except RuntimeError as e:
                print(f"detection failed: {e}")
                overlay, res = color.copy(), None
                cv2.putText(overlay, str(e)[:90], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if res is not None:
                inside = [p for p in res["parts"] if p["in_roi"]]
                print(f"{time.strftime('%H:%M:%S')}  table z {res.get('table_height_m')}  in ROI: " +
                      ", ".join(f"#{p['id']} {p['label']}{'' if p.get('direction_known') else '?'}"
                                f"{'' if p.get('pickable') else ' (blocked)'}" for p in inside))
                for p in inside:
                    c = np.asarray(p["center_base_m"]) * 1000
                    print(f"   #{p['id']:2d} {p['label']:8s} [{c[0]:7.1f} {c[1]:7.1f} {c[2]:6.1f}] mm  "
                          f"len {p.get('length_mm', float('nan')):.0f} w {p.get('width_mm', float('nan')):.1f}  "
                          f"conf {p.get('confidence')}  ends {'known' if p.get('direction_known') else '?'}  "
                          + (f"fingers {p['finger_height_above_sheet_mm']:+.0f} mm  "
                             if p.get('finger_height_above_sheet_mm') is not None else "")
                          + f"{'' if p.get('pickable') else (p.get('pick_blocked') or 'blocked')}")
                print(f"   overlay: {res['overlay_path']}")
            if args.once:
                break
            cv2.imshow("pen_detect (q quits)", overlay)
            t0 = time.time()
            while time.time() - t0 < args.period:
                if (cv2.waitKey(50) & 0xFF) == ord("q"):
                    return
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
