"""
Global configuration for the projection mapping system.
"""
import pyzed.sl as sl
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class ZED:
    RESOLUTION = sl.RESOLUTION.HD720  # 1280x720 @ 60fps max
    DEPTH_MODE = sl.DEPTH_MODE.NEURAL
    FPS = 30
    DEPTH_MIN = 0.3   # meters
    DEPTH_MAX = 20.0


class Projector:
    WIDTH = 1920
    HEIGHT = 1080
    FPS = 60
    DISPLAY_ID = 1  # secondary display (0 = primary)


class Calibration:
    BITS_X = 11  # ceil(log2(1920))
    BITS_Y = 11  # ceil(log2(1080))
    PATTERN_DIR = os.path.join(PROJECT_ROOT, "calibration", "patterns")
    CAPTURE_DIR = os.path.join(PROJECT_ROOT, "calibration", "captures")
    LUT_PATH = os.path.join(PROJECT_ROOT, "calibration", "lut.npy")
    CAPTURE_DELAY = 0.15  # seconds between pattern display and capture


class DepthMask:
    MIN = 0.5   # meters — only project on surfaces this close or farther
    MAX = 4.0
    FILTER_KERNEL = 5  # median filter kernel size


class Segmentation:
    ENABLED = False
    ONNX_PATH = os.path.join(PROJECT_ROOT, "models", "deeplabv3.onnx")
    ENGINE_PATH = os.path.join(PROJECT_ROOT, "models", "deeplabv3.engine")
    INPUT_SIZE = (512, 512)
    TARGET_CLASSES = [0, 9, 15]  # background, chair, person (PASCAL VOC)


class Render:
    TARGET_FPS = 30
    VERTEX_SHADER = os.path.join(PROJECT_ROOT, "shaders", "warp.vert")
    FRAGMENT_SHADER = os.path.join(PROJECT_ROOT, "shaders", "warp.frag")
    # When True, use a windowed preview instead of fullscreen on projector
    WINDOWED_PREVIEW = True
    PREVIEW_WIDTH = 960
    PREVIEW_HEIGHT = 540
