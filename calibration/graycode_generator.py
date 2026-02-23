"""
Generate Gray code structured light patterns for ProCam calibration.

Each projector pixel column/row is assigned a unique Gray code.
Patterns are displayed sequentially; the camera captures each one.
The captured sequence lets us determine which projector pixel
illuminated each camera pixel.
"""
import os

import cv2
import numpy as np

from config import Projector, Calibration


def _binary_to_gray(n):
    return n ^ (n >> 1)


def generate_horizontal_pattern(bit_index, width, height, num_bits):
    """One horizontal-stripe pattern encoding a single bit of the column index."""
    pattern = np.zeros((height, width), dtype=np.uint8)
    for x in range(width):
        gray = _binary_to_gray(x)
        bit = (gray >> (num_bits - 1 - bit_index)) & 1
        pattern[:, x] = 255 if bit else 0
    return pattern


def generate_vertical_pattern(bit_index, width, height, num_bits):
    """One vertical-stripe pattern encoding a single bit of the row index."""
    pattern = np.zeros((height, width), dtype=np.uint8)
    for y in range(height):
        gray = _binary_to_gray(y)
        bit = (gray >> (num_bits - 1 - bit_index)) & 1
        pattern[y, :] = 255 if bit else 0
    return pattern


def generate_all_patterns(width=None, height=None, bits_x=None, bits_y=None,
                          save_dir=None):
    """
    Generate the full set of Gray code patterns plus inverses and
    white/black reference frames.

    Returns list of (name, ndarray) tuples.
    """
    width = width or Projector.WIDTH
    height = height or Projector.HEIGHT
    bits_x = bits_x or Calibration.BITS_X
    bits_y = bits_y or Calibration.BITS_Y

    patterns = []

    # White / black references (used for per-pixel thresholding)
    patterns.append(("white", np.full((height, width), 255, dtype=np.uint8)))
    patterns.append(("black", np.zeros((height, width), dtype=np.uint8)))

    # Horizontal (encode X / column)
    for b in range(bits_x):
        p = generate_horizontal_pattern(b, width, height, bits_x)
        patterns.append((f"h_{b:02d}", p))
        patterns.append((f"h_{b:02d}_inv", 255 - p))

    # Vertical (encode Y / row)
    for b in range(bits_y):
        p = generate_vertical_pattern(b, width, height, bits_y)
        patterns.append((f"v_{b:02d}", p))
        patterns.append((f"v_{b:02d}_inv", 255 - p))

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for name, img in patterns:
            cv2.imwrite(os.path.join(save_dir, f"{name}.png"), img)

    return patterns


# ── CLI ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    patterns = generate_all_patterns(save_dir=Calibration.PATTERN_DIR)
    print(f"Generated {len(patterns)} patterns in {Calibration.PATTERN_DIR}")
