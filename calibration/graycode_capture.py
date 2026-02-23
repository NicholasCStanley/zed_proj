"""
Display Gray code patterns on the projector and capture each frame
with the ZED camera.

Requires:
  - ZED camera connected
  - Projector connected as secondary display  (or use --windowed for testing)

Usage:
    python3 -m calibration.graycode_capture            # fullscreen on projector
    python3 -m calibration.graycode_capture --windowed  # windowed preview (no projector)
"""
import argparse
import os
import time

import glfw
import numpy as np
from OpenGL.GL import *

from config import Calibration, Projector, ZED as ZEDCfg
from calibration.graycode_generator import generate_all_patterns


def _upload_pattern(pattern, width, height):
    """Draw a grayscale pattern to the current GL context."""
    # Convert to RGB for glTexImage2D
    rgb = np.stack([pattern, pattern, pattern], axis=-1)
    # Flip vertically for OpenGL coordinate system
    rgb = np.flipud(rgb).copy()

    glClear(GL_COLOR_BUFFER_BIT)
    glRasterPos2f(-1, -1)
    glDrawPixels(width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb)


def run(windowed=False):
    import pyzed.sl as sl
    import cv2

    # ── Generate patterns ────────────────────────────────────────────
    patterns = generate_all_patterns()
    print(f"Generated {len(patterns)} patterns")

    # ── Init ZED ─────────────────────────────────────────────────────
    zed = sl.Camera()
    init_p = sl.InitParameters()
    init_p.camera_resolution = ZEDCfg.RESOLUTION
    init_p.camera_fps = ZEDCfg.FPS
    init_p.depth_mode = sl.DEPTH_MODE.NONE  # depth not needed for calibration
    status = zed.open(init_p)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Cannot open ZED camera: {status}")
    print("ZED camera opened")

    # ── Init GLFW window ─────────────────────────────────────────────
    if not glfw.init():
        raise RuntimeError("GLFW init failed")

    monitors = glfw.get_monitors()
    monitor = None
    w, h = Projector.WIDTH, Projector.HEIGHT

    if windowed:
        w, h = 960, 540
        print(f"Windowed preview mode: {w}x{h}")
    elif len(monitors) > Projector.DISPLAY_ID:
        monitor = monitors[Projector.DISPLAY_ID]
        print(f"Fullscreen on display {Projector.DISPLAY_ID}")
    else:
        print("Projector display not found — falling back to windowed mode")
        w, h = 960, 540

    glfw.window_hint(glfw.DECORATED, glfw.TRUE if monitor is None else glfw.FALSE)
    win = glfw.create_window(w, h, "GrayCode Calibration", monitor, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")

    glfw.make_context_current(win)
    glViewport(0, 0, w, h)

    # ── Capture directory ────────────────────────────────────────────
    os.makedirs(Calibration.CAPTURE_DIR, exist_ok=True)

    print("Ready. Make sure the scene is static and the room is dark.")
    print("Press ENTER in this terminal to start capture...")
    input()

    image_mat = sl.Mat()
    rt = sl.RuntimeParameters()
    captured = 0

    for i, (name, pattern) in enumerate(patterns):
        # Resize pattern to window size if windowed
        if pattern.shape[1] != w or pattern.shape[0] != h:
            display_pat = cv2.resize(pattern, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            display_pat = pattern

        _upload_pattern(display_pat, w, h)
        glfw.swap_buffers(win)
        glfw.poll_events()

        # Wait for projector latency + camera exposure
        time.sleep(Calibration.CAPTURE_DELAY)

        # Grab a frame
        if zed.grab(rt) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image_mat, sl.VIEW.LEFT)
            frame = image_mat.get_data()[:, :, :3]  # BGRA→BGR
            path = os.path.join(Calibration.CAPTURE_DIR, f"{name}.png")
            cv2.imwrite(path, frame)
            captured += 1
            print(f"  [{i+1}/{len(patterns)}] {name}")
        else:
            print(f"  [{i+1}/{len(patterns)}] {name}  ** grab failed **")

        if glfw.window_should_close(win):
            print("Window closed — aborting")
            break

    zed.close()
    glfw.destroy_window(win)
    glfw.terminate()
    print(f"Captured {captured}/{len(patterns)} frames → {Calibration.CAPTURE_DIR}")


# ── CLI ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windowed", action="store_true",
                        help="Use a small window instead of fullscreen projector")
    args = parser.parse_args()
    run(windowed=args.windowed)
