"""
ZED stereo camera capture wrapper.
"""
import numpy as np
import pyzed.sl as sl

from config import ZED as ZEDCfg


class ZEDCapture:
    def __init__(self):
        self.camera = sl.Camera()
        init_p = sl.InitParameters()
        init_p.camera_resolution = ZEDCfg.RESOLUTION
        init_p.camera_fps = ZEDCfg.FPS
        init_p.depth_mode = ZEDCfg.DEPTH_MODE
        init_p.coordinate_units = sl.UNIT.METER
        init_p.depth_minimum_distance = ZEDCfg.DEPTH_MIN
        init_p.depth_maximum_distance = ZEDCfg.DEPTH_MAX

        status = self.camera.open(init_p)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {status}")

        info = self.camera.get_camera_information()
        res = info.camera_configuration.resolution
        self.width = res.width
        self.height = res.height

        self._rgb = sl.Mat()
        self._depth = sl.Mat()
        self._rt = sl.RuntimeParameters()

        print(f"ZED ready: {self.width}x{self.height}")

    def grab(self):
        """Return (rgb, depth) or (None, None) on failure.

        rgb   : uint8  (H, W, 3) RGB
        depth : float32 (H, W)   metres
        """
        if self.camera.grab(self._rt) != sl.ERROR_CODE.SUCCESS:
            return None, None

        self.camera.retrieve_image(self._rgb, sl.VIEW.LEFT)
        self.camera.retrieve_measure(self._depth, sl.MEASURE.DEPTH)

        # BGRA → RGB (copy ensures contiguous memory for OpenGL)
        bgra = self._rgb.get_data()
        rgb = np.ascontiguousarray(bgra[:, :, :3][:, :, ::-1])

        depth = self._depth.get_data().copy()
        return rgb, depth

    def close(self):
        self.camera.close()
        print("ZED closed")
