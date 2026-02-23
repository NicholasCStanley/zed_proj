#!/usr/bin/env python3
"""
Dynamic Projection Mapping — main loop.

  Capture (ZED) → Depth mask → LUT warp → Projector

Usage:
    python3 main.py                # run with current config
    python3 main.py --windowed     # force windowed preview (no projector)
    python3 main.py --no-mask      # skip depth masking (pass-through)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Calibration, Render, Segmentation
from pipeline.zed_capture import ZEDCapture
from pipeline.depth_processor import DepthProcessor
from pipeline.renderer import WarpRenderer


def main():
    parser = argparse.ArgumentParser(description="Projection Mapping")
    parser.add_argument("--windowed", action="store_true",
                        help="Force windowed preview")
    parser.add_argument("--no-mask", action="store_true",
                        help="Disable depth masking")
    parser.add_argument("--lut", default=Calibration.LUT_PATH,
                        help="Path to calibration LUT (.npy)")
    args = parser.parse_args()

    if not os.path.exists(args.lut):
        print(f"ERROR: LUT not found at {args.lut}")
        print("Run calibration first:")
        print("  python3 -m calibration.graycode_capture")
        print("  python3 -m calibration.lut_generator")
        sys.exit(1)

    print("=== Dynamic Projection Mapping ===")

    zed = ZEDCapture()
    depth_proc = DepthProcessor() if not args.no_mask else None
    renderer = WarpRenderer(args.lut, windowed=args.windowed or Render.WINDOWED_PREVIEW)

    # Optional ML segmentation
    segmenter = None
    if Segmentation.ENABLED:
        try:
            from pipeline.segmentation import TRTSegmentation
            segmenter = TRTSegmentation()
            print("Segmentation enabled")
        except Exception as e:
            print(f"Segmentation unavailable: {e}")

    print("Running — press Ctrl+C or close the window to stop\n")

    times = []
    count = 0

    try:
        while True:
            t0 = time.time()

            rgb, depth = zed.grab()
            if rgb is None:
                continue

            # Build mask
            mask = None
            if depth_proc is not None and depth is not None:
                if segmenter:
                    seg = segmenter.infer(rgb)
                    mask = depth_proc.create_combined_mask(
                        depth, seg, Segmentation.TARGET_CLASSES)
                else:
                    mask = depth_proc.create_mask(depth)

            if not renderer.render(rgb, mask):
                break

            dt = time.time() - t0
            times.append(dt)
            count += 1

            if len(times) >= 30:
                avg = sum(times) / len(times)
                print(f"frame {count:>6d}  |  {1/avg:.1f} FPS  |  {avg*1000:.1f} ms")
                times.clear()

    except KeyboardInterrupt:
        print("\nStopping…")
    finally:
        if segmenter is not None:
            segmenter.close()
        zed.close()
        renderer.close()


if __name__ == "__main__":
    main()
