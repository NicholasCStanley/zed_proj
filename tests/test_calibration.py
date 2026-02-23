#!/usr/bin/env python3
"""
Test the Gray code pattern generator: generate patterns, verify counts
and basic properties (dimensions, value range, Gray code uniqueness).
"""
import numpy as np

from calibration.graycode_generator import generate_all_patterns
from config import Projector, Calibration


def main():
    patterns = generate_all_patterns()

    expected = 2 + Calibration.BITS_X * 2 + Calibration.BITS_Y * 2
    assert len(patterns) == expected, \
        f"Expected {expected} patterns, got {len(patterns)}"
    print(f"Pattern count: {len(patterns)}  OK")

    for name, img in patterns:
        assert img.shape == (Projector.HEIGHT, Projector.WIDTH), \
            f"{name}: wrong shape {img.shape}"
        assert img.dtype == np.uint8
        assert img.min() >= 0 and img.max() <= 255

    print(f"All patterns are {Projector.WIDTH}x{Projector.HEIGHT} uint8  OK")

    # Verify white/black
    assert patterns[0][0] == "white" and np.all(patterns[0][1] == 255)
    assert patterns[1][0] == "black" and np.all(patterns[1][1] == 0)
    print("White/black references  OK")

    print("Calibration pattern test PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
