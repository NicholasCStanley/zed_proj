"""
TensorRT semantic segmentation (optional).

Converts an ONNX segmentation model to a TensorRT engine and runs
inference on ZED frames.  Enable via config.Segmentation.ENABLED.
"""
import os

import cv2
import numpy as np

from config import Segmentation

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401 — initialises CUDA context
    HAS_TRT = True
except ImportError:
    HAS_TRT = False


class TRTSegmentation:
    """Run a segmentation network via TensorRT on the Orin GPU."""

    def __init__(self, onnx_path=None, engine_path=None):
        if not HAS_TRT:
            raise RuntimeError("tensorrt / pycuda not available")

        onnx_path = onnx_path or Segmentation.ONNX_PATH
        engine_path = engine_path or Segmentation.ENGINE_PATH

        self.logger = trt.Logger(trt.Logger.WARNING)

        if engine_path and os.path.exists(engine_path):
            self._load_engine(engine_path)
        else:
            self._build_engine(onnx_path, engine_path)

        self._alloc_buffers()
        self.input_h, self.input_w = Segmentation.INPUT_SIZE

    # ── Engine management ────────────────────────────────────────────
    def _build_engine(self, onnx_path, save_path):
        print(f"Building TensorRT engine from {onnx_path} …")
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, self.logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                raise RuntimeError("ONNX parse failed")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        blob = builder.build_serialized_network(network, config)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        self.context = self.engine.create_execution_context()

        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(blob)
            print(f"Engine saved → {save_path}")

    def _load_engine(self, path):
        print(f"Loading TensorRT engine from {path} …")
        with open(path, "rb") as f:
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

    # ── Buffer allocation ────────────────────────────────────────────
    def _alloc_buffers(self):
        self.inputs = []
        self.outputs = []
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape))
            device = cuda.mem_alloc(size * np.dtype(dtype).itemsize)
            self.bindings.append(int(device))

            entry = {"name": name, "shape": shape, "dtype": dtype,
                     "device": device, "size": size}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)

    # ── Inference ────────────────────────────────────────────────────
    def infer(self, rgb):
        """
        Run segmentation on an RGB image.

        Returns (H, W) int32 class-label map at the original resolution.
        """
        tensor = self._preprocess(rgb)
        cuda.memcpy_htod(self.inputs[0]["device"], tensor)
        self.context.execute_v2(self.bindings)

        out = np.empty(self.outputs[0]["size"],
                       dtype=self.outputs[0]["dtype"])
        cuda.memcpy_dtoh(out, self.outputs[0]["device"])
        out = out.reshape(self.outputs[0]["shape"])

        return self._postprocess(out, rgb.shape[:2])

    def _preprocess(self, rgb):
        resized = cv2.resize(rgb, (self.input_w, self.input_h))
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        arr = arr.transpose(2, 0, 1)[np.newaxis]
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _postprocess(self, out, orig_hw):
        if out.ndim == 4:
            mask = np.argmax(out[0], axis=0)
        else:
            mask = out[0]
        mask = cv2.resize(mask.astype(np.float32), (orig_hw[1], orig_hw[0]),
                          interpolation=cv2.INTER_NEAREST)
        return mask.astype(np.int32)

    def close(self):
        """Free CUDA device memory."""
        for entry in self.inputs + self.outputs:
            entry["device"].free()
        self.inputs.clear()
        self.outputs.clear()
        self.bindings.clear()
        print("Segmentation closed")
