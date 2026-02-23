#!/usr/bin/env python3
"""
Quick smoke test: open the ZED, grab 10 frames, print stats.
No display required — runs headless.
"""
import time

import numpy as np

from pipeline.zed_capture import ZEDCapture


def main():
    zed = ZEDCapture()

    successes = 0
    t0 = time.time()

    for i in range(10):
        rgb, depth = zed.grab()
        if rgb is None:
            print(f"  frame {i}: grab failed")
            continue
        successes += 1
        finite = np.isfinite(depth)
        print(f"  frame {i}: rgb {rgb.shape} depth min={np.nanmin(depth[finite]):.2f}m "
              f"max={np.nanmax(depth[finite]):.2f}m")

    elapsed = time.time() - t0
    print(f"\n{successes}/10 frames captured in {elapsed:.2f}s "
          f"({successes/elapsed:.1f} FPS)")

    zed.close()
    return 0 if successes == 10 else 1


if __name__ == "__main__":
    sys.exit(main())
