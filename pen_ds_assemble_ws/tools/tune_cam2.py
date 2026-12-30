"""Finds the exact pose of the second camera (cam2) in the frame the arms are driven in. Moves nothing.

    python3 tools/tune_cam2.py            # takes one picture with both cameras, fits, saves the pose when it is good
    python3 tools/tune_cam2.py --add      # one more picture (move the arms first: another pose makes it more exact)
    python3 tools/tune_cam2.py --fit      # no new picture, only the fit again (works with everything switched off)
(without --add or --fit the old pictures are put aside: right after cam2 was moved)

Both arms standing still with empty hands, controllers on (their joint angles are needed), both cameras running, nobody and
nothing extra in the work area."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # the robot controllers run on this computer
    os.environ[_k] = "2"
os.nice(15)
import glob
import json
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from pen_ds_assemble import cam2, simdrive
from pen_ds_assemble.common import Calibration, T_from_pos_quat, data_dir, load_config
from pen_ds_assemble.vision_io import CameraListener, DepthOnCall, lookup_camlink_to_optical
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


def grab(cfg, cal, folder):
    rclpy.init()
    tf = rclpy.create_node("tune_cam2_tf")
    T1 = cal.T_heal_camlink @ lookup_camlink_to_optical(tf, cfg)
    names = [n for n, _ in tf.get_topic_names_and_types() if "cam2" in n and "depth" in n]
    tf.destroy_node()
    # one camera after the other: Franka lost its connection on 2026-12-28 while both came in at once
    ex, q = SingleThreadedExecutor(), {}
    two = DepthOnCall(cam2.config(cfg), "tune_cam2")
    ex.add_node(two)
    run = threading.Event()
    run.set()

    def spin():
        while run.is_set():
            ex.spin_once(timeout_sec=0.05)
            two.tick()
    threading.Thread(target=spin, daemon=True).start()
    try:
        _, d2, K2 = two.frames(8, 20.0)
    except RuntimeError as e:
        raise SystemExit(f"cam2: {e}\nwanted: {cfg['camera2']['depth_topic']}\ndepth topics of cam2 seen: {names or 'none'}")
    time.sleep(0.5)                                                        # cam2 is no longer received
    one = CameraListener(cfg, "tune_cam1")
    for w in ("franka", "heal"):
        def js(m, w=w):
            v = dict(zip(m.name, m.position))
            if all(k in v for k in cfg[w]["joint_names"]):
                q.setdefault(w, []).append([v[k] for k in cfg[w]["joint_names"]])
        one.create_subscription(JointState, cfg[w]["joint_states_topic"], js, qos_profile_sensor_data)
    ex.add_node(one)
    c1, d1, K1 = one.frames(8)
    t0 = time.time()
    while len(q) < 2 and time.time() - t0 < 3.0:
        time.sleep(0.05)
    if len(q) < 2:
        raise SystemExit(f"no joint angles of {[w for w in ('franka', 'heal') if w not in q]}: are the controllers on?")
    for w in q:
        if np.ptp(np.array(q[w]), axis=0).max() > 0.01:
            raise SystemExit(f"{w} was moving: again, with both arms standing")
    name = os.path.join(folder, time.strftime("grab_%Y%m%d_%H%M%S"))
    np.savez_compressed(name + ".npz", depth1=(d1 * 1000).astype(np.uint16), K1=K1, T1=T1, depth2=(d2 * 1000).astype(np.uint16),
                        K2=K2, **{"q_" + w: np.array(q[w][-1]) for w in q})
    c2 = np.clip(d2 / 2.5 * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(name + ".png", np.hstack([c1, cv2.resize(np.dstack([c2] * 3), c1.shape[1::-1])]))
    print(f"   picture saved: {name}.png   depth: cam1 {100 * (d1 > 0).mean():.0f} %, cam2 {100 * (d2 > 0).mean():.0f} %")


def main():
    cfg = load_config()
    cal, folder = Calibration(cfg), data_dir(cfg, "cam2")
    if not {"--add", "--fit"} & set(sys.argv):
        for f in glob.glob(os.path.join(folder, "grab_*.npz")):              # kept, but no longer used
            os.rename(f, f + ".old")
    if "--fit" not in sys.argv:
        grab(cfg, cal, folder)
    grabs = []
    for f in sorted(glob.glob(os.path.join(folder, "grab_*.npz")))[-6:]:
        z = np.load(f)
        grabs.append({k: (z[k] / 1000.0 if k.startswith("depth") else z[k]) for k in z.files})
    if not grabs:
        raise SystemExit("no picture yet")
    urdf, base = simdrive.urdfs(), cal.franka_base_in_world()

    def T(d):
        w, x, y, z = d["quaternion_wxyz"]
        return T_from_pos_quat(d["position"], [x, y, z, w])
    starts = [base @ T(cfg["camera2"]["T_franka_cam"]), T(cfg["camera2"]["T_world_cam"])]
    out = cam2.tune(cfg, grabs, starts, simdrive.kins(cfg, urdf), urdf, base)
    for k in ("before", "after"):
        print(f"   {k:6s} " + "   ".join(f"{n}: {v['median_mm']} mm ({100 * (v['below_1cm'] or 0):.0f} % below 1 cm, {v['n']})"
                                         for n, v in out[k].items()))
    print(f"   moved by up to {out['moved_mm']} mm in the work area; two halves of the points agree to {out['halves_mm']} mm")
    with open(os.path.join(folder, "last_fit.json"), "w") as f:
        json.dump(out, f, indent=1)
    if not out["ok"]:
        print("NOT SAVED: " + "; ".join(out["why"]))
        return 1
    path = os.path.expanduser(cfg["camera2"]["pose_file"])
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"GOOD, saved: {path}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as e:
        print(f"ERROR: {e}" if isinstance(e.code, str) else "")
        code = 2
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}")
        code = 2
    sys.stdout.flush()
    os._exit(code)
