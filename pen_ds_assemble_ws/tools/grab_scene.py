"""Saves the whole overhead view as it is now to data/scene/: colour picture, depth, camera pose, joint angles. Moves nothing.
    python3 tools/grab_scene.py"""
import os
import time

import cv2
import numpy as np
import rclpy
from pen_ds_assemble.common import Calibration, data_dir, load_config
from pen_ds_assemble.vision_io import CameraListener, lookup_camlink_to_optical
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
import threading

cfg = load_config()
rclpy.init()
tf = rclpy.create_node("grab_scene_tf")
T = Calibration(cfg).T_heal_camlink @ lookup_camlink_to_optical(tf, cfg)
tf.destroy_node()
cam, q = CameraListener(cfg, "grab_scene"), {}
for w in ("franka", "heal"):
    def js(m, w=w):
        v = dict(zip(m.name, m.position))
        if all(k in v for k in cfg[w]["joint_names"]):
            q[w] = [v[k] for k in cfg[w]["joint_names"]]
    cam.create_subscription(JointState, cfg[w]["joint_states_topic"], js, qos_profile_sensor_data)
ex = SingleThreadedExecutor()
ex.add_node(cam)
threading.Thread(target=ex.spin, daemon=True).start()
color, depth, K = cam.frames(8)
t0 = time.time()
while len(q) < 2 and time.time() - t0 < 2.0:
    time.sleep(0.05)
folder = data_dir(cfg, "scene")
cv2.imwrite(os.path.join(folder, "scene.png"), color)
np.savez_compressed(os.path.join(folder, "scene.npz"), depth_mm=(depth * 1000).astype(np.uint16), K=K, T_world_cam=T,
                    **{"q_" + w: np.array(v) for w, v in q.items()})
print(f"saved in {folder}  {time.strftime('%H:%M:%S')}  depth in {100 * (depth > 0).mean():.0f} % of the picture, "
      f"joint angles: {sorted(q) or 'none (controllers off)'}")
os._exit(0)
