#!/usr/bin/env python3
"""
Download a pre-trained DeepLabV3 MobileNetV2 segmentation model
and export it to ONNX for TensorRT.

Requires: pip3 install torch torchvision  (only for export, not runtime)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Segmentation

ONNX_PATH = Segmentation.ONNX_PATH


def main():
    try:
        import torch
        import torchvision
    except ImportError:
        print("Install PyTorch first:  pip3 install torch torchvision")
        print("(Only needed once for ONNX export, not at runtime.)")
        sys.exit(1)

    print("Loading DeepLabV3-MobileNetV2 …")
    model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(
        weights="DEFAULT")
    model.eval()

    h, w = Segmentation.INPUT_SIZE
    dummy = torch.randn(1, 3, h, w)

    os.makedirs(os.path.dirname(ONNX_PATH), exist_ok=True)

    print(f"Exporting to {ONNX_PATH} …")
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes=None,
    )
    print("Done.  Now run main.py with Segmentation.ENABLED = True")
    print("The first run will build a TensorRT engine (one-time cost).")


if __name__ == "__main__":
    main()
