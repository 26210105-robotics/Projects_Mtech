import csv
from datetime import datetime
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# DIGIT TACTILE SENSOR - RELATIVE FORCE, TORQUE & SLIP LOGGER
# ============================================================
#
# Outputs:
#   Contact, contact area (%), contact center (cx, cy), deformation
#   Relative Fx, Fy, Fz (image-based tactile indices, uncalibrated)
#   Relative Tx, Ty, Tz (image-based moment/twist indices, uncalibrated)
#   Motion and slip flag
#
# Controls (focus the OpenCV window):
#   B = Capture 15-frame averaged no-contact background
#   R = Reset background
#   Q = Quit and save CSV
#
# ============================================================


# ============================================================
# CAMERA & PROCESSING PARAMETERS
# ============================================================

DIGIT_DEVICE_PATH = "/dev/v4l/by-id/usb-Facebook_DIGIT_D21540-video-index0"
DIGIT_FALLBACK_INDEX = 2

TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
TARGET_FPS = 10

BACKGROUND_AVERAGE_FRAMES = 15
IMAGE_THRESHOLD = 15
CONTACT_PIXEL_THRESHOLD = 100
SLIP_THRESHOLD = 1.0
PLOT_EVERY_N_FRAMES = 10
MAX_PLOT_POINTS = 300


def open_digit_camera(device_path: str, fallback_index: int) -> cv2.VideoCapture:
    """Open DIGIT via persistent udev symlink first, falling back to V4L2 index."""
    cap = cv2.VideoCapture(device_path)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(fallback_index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    return cap


def capture_averaged_background(cap: cv2.VideoCapture, num_frames: int) -> np.ndarray | None:
    """Average multiple grayscale frames to reduce sensor noise in background subtraction."""
    frames = []
    for _ in range(num_frames):
        ok, frame = cap.read()
        if ok and frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            frames.append(gray)

    if not frames:
        return None

    return np.mean(frames, axis=0).astype(np.uint8)


def compute_tactile_indices(
    gray: np.ndarray,
    background: np.ndarray,
    previous_gray: np.ndarray | None,
) -> dict:
    """Compute contact mask, geometry, relative force/torque indices, and motion/slip."""
    diff = cv2.absdiff(gray, background)
    _, mask = cv2.threshold(diff, IMAGE_THRESHOLD, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    changed_pixels = cv2.countNonZero(mask)
    total_pixels = mask.shape[0] * mask.shape[1]
    change_percentage = (changed_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    contact = changed_pixels > CONTACT_PIXEL_THRESHOLD

    cx = -1.0
    cy = -1.0
    deformation = 0.0
    fx = 0.0
    fy = 0.0
    fz = 0.0
    tx = 0.0
    ty = 0.0
    tz = 0.0
    motion_value = 0.0
    slip = False

    if contact:
        moments = cv2.moments(mask)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])

        ys, xs = np.where(mask > 0)
        contact_diff = diff[ys, xs].astype(np.float64)

        if len(contact_diff) > 0:
            deformation = float(np.mean(contact_diff))

        weight_sum = float(np.sum(contact_diff))
        if len(xs) > 10 and weight_sum > 0.0:
            x_rel = xs.astype(np.float64) - cx
            y_rel = ys.astype(np.float64) - cy

            # Intensity-weighted shear shift relative to geometric contact centroid
            weighted_dx = float(np.sum(x_rel * contact_diff) / weight_sum)
            weighted_dy = float(np.sum(y_rel * contact_diff) / weight_sum)

            fx = weighted_dx
            fy = weighted_dy
            fz = deformation

            # First moments of weighted deformation around contact center
            tx = float(np.sum(y_rel * contact_diff) / weight_sum)
            ty = float(-np.sum(x_rel * contact_diff) / weight_sum)

            # Spatial gradient curl around (cx, cy) as a relative planar twist (Tz) index
            grad_x = cv2.Sobel(diff.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(diff.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            gx_c = grad_x[ys, xs].astype(np.float64)
            gy_c = grad_y[ys, xs].astype(np.float64)
            tz = float(np.mean(x_rel * gy_c - y_rel * gx_c))

        if previous_gray is not None:
            frame_diff = cv2.absdiff(gray, previous_gray)
            contact_motion = frame_diff[ys, xs]
            if len(contact_motion) > 0:
                motion_value = float(np.mean(contact_motion))

        slip = motion_value > SLIP_THRESHOLD

    return {
        "mask": mask,
        "contact": contact,
        "change_percentage": change_percentage,
        "cx": cx,
        "cy": cy,
        "deformation": deformation,
        "fx": fx,
        "fy": fy,
        "fz": fz,
        "tx": tx,
        "ty": ty,
        "tz": tz,
        "motion": motion_value,
        "slip": slip,
    }


def draw_overlay(display: np.ndarray, background_ready: bool, fps: float, metrics: dict | None) -> None:
    """Draw status and tactile telemetry text onto the OpenCV preview frame."""
    if not background_ready or metrics is None:
        cv2.putText(display, "NO BACKGROUND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(display, "Press B (keep DIGIT untouched)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return

    contact_text = "CONTACT: YES" if metrics["contact"] else "CONTACT: NO"
    contact_color = (0, 255, 0) if metrics["contact"] else (200, 200, 200)
    slip_text = "SLIP: POSSIBLE" if metrics["slip"] else "SLIP: NO"
    slip_color = (0, 0, 255) if metrics["slip"] else (0, 255, 255)

    if metrics["contact"] and metrics["cx"] >= 0 and metrics["cy"] >= 0:
        contours, _ = cv2.findContours(metrics["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display, contours, -1, (0, 255, 0), 2)
        cv2.circle(display, (int(metrics["cx"]), int(metrics["cy"])), 7, (0, 0, 255), -1)

    cv2.putText(display, contact_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, contact_color, 2)
    cv2.putText(display, slip_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, slip_color, 2)
    cv2.putText(display, f"FPS: {fps:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display, f"Changed area: {metrics['change_percentage']:.2f} %", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Center: ({metrics['cx']:.1f}, {metrics['cy']:.1f})", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Deformation: {metrics['deformation']:.2f}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(display, f"Fx*: {metrics['fx']:.2f}", (10, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Fy*: {metrics['fy']:.2f}", (140, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Fz*: {metrics['fz']:.2f}", (270, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(display, f"Tx*: {metrics['tx']:.2f}", (10, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Ty*: {metrics['ty']:.2f}", (140, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, f"Tz*: {metrics['tz']:.2f}", (270, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(display, f"Motion: {metrics['motion']:.2f}", (10, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    mask_bgr = cv2.cvtColor(metrics["mask"], cv2.COLOR_GRAY2BGR)
    mask_thumb = cv2.resize(mask_bgr, (160, 120))
    h, w = display.shape[:2]
    if h >= 120 and w >= 160:
        display[h - 120 : h, w - 160 : w] = mask_thumb


def main() -> None:
    cap = open_digit_camera(DIGIT_DEVICE_PATH, DIGIT_FALLBACK_INDEX)
    if not cap.isOpened():
        print("----------------------------------------")
        print("ERROR: Cannot open DIGIT camera")
        print("----------------------------------------")
        print("Check:")
        print("  ls -l /dev/v4l/by-id/")
        print("  ls -l /dev/video*")
        return

    print("----------------------------------------")
    print("DIGIT TACTILE SENSOR")
    print("----------------------------------------")
    print("Camera resolution:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("Camera FPS:", cap.get(cv2.CAP_PROP_FPS))
    print("----------------------------------------")
    print("\nB = Capture background")
    print("R = Reset background")
    print("Q = Quit\n")
    print("Keep DIGIT untouched before pressing B.\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"digit_tactile_data_{timestamp}.csv"
    csv_file = open(csv_filename, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "time",
        "Fx",
        "Fy",
        "Fz",
        "Tx",
        "Ty",
        "Tz",
        "contact_area_percent",
        "deformation",
        "motion",
        "contact",
        "slip",
        "center_x",
        "center_y",
    ])

    print("CSV recording:")
    print(csv_filename)
    print()

    plt.ion()
    fig, axes = plt.subplots(4, 1, figsize=(10, 11))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("DIGIT Tactile Sensor - Live Analysis")

    ax_force, ax_torque, ax_contact, ax_motion = axes

    (line_fx,) = ax_force.plot([], [], label="Fx")
    (line_fy,) = ax_force.plot([], [], label="Fy")
    (line_fz,) = ax_force.plot([], [], label="Fz")
    ax_force.set_title("Relative Force Indices")
    ax_force.set_ylabel("Force Index")
    ax_force.legend(loc="upper right")
    ax_force.grid(True)

    (line_tx,) = ax_torque.plot([], [], label="Tx")
    (line_ty,) = ax_torque.plot([], [], label="Ty")
    (line_tz,) = ax_torque.plot([], [], label="Tz")
    ax_torque.set_title("Relative Torque Indices")
    ax_torque.set_ylabel("Torque Index")
    ax_torque.legend(loc="upper right")
    ax_torque.grid(True)

    (line_area,) = ax_contact.plot([], [], label="Contact Area (%)")
    (line_deformation,) = ax_contact.plot([], [], label="Deformation")
    ax_contact.set_title("Contact Area and Deformation")
    ax_contact.set_ylabel("Value")
    ax_contact.legend(loc="upper right")
    ax_contact.grid(True)

    (line_motion,) = ax_motion.plot([], [], label="Motion")
    ax_motion.axhline(SLIP_THRESHOLD, linestyle="--", label="Slip Threshold")
    ax_motion.set_title("Motion / Slip Detection")
    ax_motion.set_xlabel("Time (s)")
    ax_motion.set_ylabel("Motion")
    ax_motion.legend(loc="upper right")
    ax_motion.grid(True)

    plt.tight_layout()
    plt.show(block=False)

    background: np.ndarray | None = None
    previous_gray: np.ndarray | None = None

    fps_counter = 0
    fps_timer = time.perf_counter()
    fps = 0.0
    frame_counter = 0
    start_time = time.perf_counter()

    time_data: list[float] = []
    fx_data: list[float] = []
    fy_data: list[float] = []
    fz_data: list[float] = []
    tx_data: list[float] = []
    ty_data: list[float] = []
    tz_data: list[float] = []
    area_data: list[float] = []
    deformation_data: list[float] = []
    motion_data: list[float] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("\nERROR: Failed to grab DIGIT frame.")
                break

            frame_counter += 1
            fps_counter += 1
            now = time.perf_counter()
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = now

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            display = frame.copy()
            metrics = None

            if background is not None:
                metrics = compute_tactile_indices(gray, background, previous_gray)
                current_time = now - start_time

                time_data.append(current_time)
                fx_data.append(metrics["fx"])
                fy_data.append(metrics["fy"])
                fz_data.append(metrics["fz"])
                tx_data.append(metrics["tx"])
                ty_data.append(metrics["ty"])
                tz_data.append(metrics["tz"])
                area_data.append(metrics["change_percentage"])
                deformation_data.append(metrics["deformation"])
                motion_data.append(metrics["motion"])

                csv_writer.writerow([
                    f"{current_time:.4f}",
                    f"{metrics['fx']:.5f}",
                    f"{metrics['fy']:.5f}",
                    f"{metrics['fz']:.5f}",
                    f"{metrics['tx']:.5f}",
                    f"{metrics['ty']:.5f}",
                    f"{metrics['tz']:.5f}",
                    f"{metrics['change_percentage']:.5f}",
                    f"{metrics['deformation']:.5f}",
                    f"{metrics['motion']:.5f}",
                    int(metrics["contact"]),
                    int(metrics["slip"]),
                    f"{metrics['cx']:.3f}",
                    f"{metrics['cy']:.3f}",
                ])

                if frame_counter % PLOT_EVERY_N_FRAMES == 0:
                    t_win = time_data[-MAX_PLOT_POINTS:]
                    line_fx.set_data(t_win, fx_data[-MAX_PLOT_POINTS:])
                    line_fy.set_data(t_win, fy_data[-MAX_PLOT_POINTS:])
                    line_fz.set_data(t_win, fz_data[-MAX_PLOT_POINTS:])

                    line_tx.set_data(t_win, tx_data[-MAX_PLOT_POINTS:])
                    line_ty.set_data(t_win, ty_data[-MAX_PLOT_POINTS:])
                    line_tz.set_data(t_win, tz_data[-MAX_PLOT_POINTS:])

                    line_area.set_data(t_win, area_data[-MAX_PLOT_POINTS:])
                    line_deformation.set_data(t_win, deformation_data[-MAX_PLOT_POINTS:])
                    line_motion.set_data(t_win, motion_data[-MAX_PLOT_POINTS:])

                    for ax in axes:
                        ax.relim()
                        ax.autoscale_view()

                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
                    plt.pause(0.001)

            draw_overlay(display, background is not None, fps, metrics)
            cv2.imshow("DIGIT Tactile Analysis", display)
            previous_gray = gray.copy()

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("b"), ord("B")):
                bg = capture_averaged_background(cap, BACKGROUND_AVERAGE_FRAMES)
                if bg is not None:
                    background = bg
                    previous_gray = bg.copy()
                    print("\n========================================")
                    print(f"BACKGROUND CAPTURED ({BACKGROUND_AVERAGE_FRAMES}-frame average)")
                    print("Now apply contact/shear on DIGIT.")
                    print("========================================\n")
                else:
                    print("\nWARNING: Could not capture background frames.\n")

            elif key in (ord("r"), ord("R")):
                background = None
                previous_gray = None
                print("\nBackground reset. Press B again.\n")

            elif key in (ord("q"), ord("Q")):
                break

    finally:
        print("\nStopping DIGIT...")
        cap.release()
        cv2.destroyAllWindows()
        csv_file.close()
        plt.close("all")
        print("\n----------------------------------------")
        print("DIGIT recording finished")
        print("----------------------------------------")
        print("\nCSV saved as:")
        print(csv_filename)
        print()


if __name__ == "__main__":
    main()
