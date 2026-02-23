"""
Decode captured Gray code images into per-pixel camera→projector correspondences.

For each camera pixel (u_c, v_c) we recover the projector pixel (u_p, v_p)
that illuminated it.
"""
import os

import cv2
import numpy as np

from config import Calibration


def _gray_to_binary_vec(gray):
    """
    Convert Gray-coded integers to binary using parallel prefix XOR.

    This is a true vectorized implementation — operates on entire arrays
    without Python loops. ~10-100x faster than np.vectorize.
    """
    gray = gray.astype(np.int32)
    gray ^= gray >> 1
    gray ^= gray >> 2
    gray ^= gray >> 4
    gray ^= gray >> 8
    # For 11-bit codes (max 2048), 16-bit shift not needed but harmless
    return gray


def decode(capture_dir=None, bits_x=None, bits_y=None, threshold_ratio=0.3):
    """
    Decode captured Gray code images.

    Returns
    -------
    proj_x : ndarray (cam_h, cam_w)  int32   projector column (-1 = invalid)
    proj_y : ndarray (cam_h, cam_w)  int32   projector row    (-1 = invalid)
    valid  : ndarray (cam_h, cam_w)  bool    mask of reliable pixels
    """
    capture_dir = capture_dir or Calibration.CAPTURE_DIR
    bits_x = bits_x or Calibration.BITS_X
    bits_y = bits_y or Calibration.BITS_Y

    # ── Load reference images ────────────────────────────────────────
    white = cv2.imread(os.path.join(capture_dir, "white.png"), cv2.IMREAD_GRAYSCALE)
    black = cv2.imread(os.path.join(capture_dir, "black.png"), cv2.IMREAD_GRAYSCALE)
    if white is None or black is None:
        raise FileNotFoundError("white.png / black.png not found in " + capture_dir)

    cam_h, cam_w = white.shape
    # Per-pixel threshold halfway between lit and unlit
    thresh = (white.astype(np.float32) + black.astype(np.float32)) / 2.0
    # Minimum contrast required to trust a pixel
    contrast = white.astype(np.float32) - black.astype(np.float32)
    reliable = contrast > (thresh * threshold_ratio)

    # ── Decode horizontal (X) ────────────────────────────────────────
    gray_x = np.zeros((cam_h, cam_w), dtype=np.int32)
    valid_x = reliable.copy()

    for b in range(bits_x):
        pos = cv2.imread(os.path.join(capture_dir, f"h_{b:02d}.png"),
                         cv2.IMREAD_GRAYSCALE)
        neg = cv2.imread(os.path.join(capture_dir, f"h_{b:02d}_inv.png"),
                         cv2.IMREAD_GRAYSCALE)
        if pos is None or neg is None:
            raise FileNotFoundError(f"h_{b:02d}.png / h_{b:02d}_inv.png missing")

        diff = pos.astype(np.float32) - neg.astype(np.float32)
        bit_val = (diff > 0).astype(np.int32)
        # Mark low-confidence pixels
        valid_x &= (np.abs(diff) > contrast * 0.2)

        # MSB first (bit 0 = most significant)
        gray_x |= bit_val << (bits_x - 1 - b)

    proj_x = _gray_to_binary_vec(gray_x)
    proj_x[~valid_x] = -1

    # ── Decode vertical (Y) ─────────────────────────────────────────
    gray_y = np.zeros((cam_h, cam_w), dtype=np.int32)
    valid_y = reliable.copy()

    for b in range(bits_y):
        pos = cv2.imread(os.path.join(capture_dir, f"v_{b:02d}.png"),
                         cv2.IMREAD_GRAYSCALE)
        neg = cv2.imread(os.path.join(capture_dir, f"v_{b:02d}_inv.png"),
                         cv2.IMREAD_GRAYSCALE)
        if pos is None or neg is None:
            raise FileNotFoundError(f"v_{b:02d}.png / v_{b:02d}_inv.png missing")

        diff = pos.astype(np.float32) - neg.astype(np.float32)
        bit_val = (diff > 0).astype(np.int32)
        valid_y &= (np.abs(diff) > contrast * 0.2)

        gray_y |= bit_val << (bits_y - 1 - b)

    proj_y = _gray_to_binary_vec(gray_y)
    proj_y[~valid_y] = -1

    valid = valid_x & valid_y
    proj_x[~valid] = -1
    proj_y[~valid] = -1

    n_valid = int(np.sum(valid))
    print(f"Decoded {n_valid}/{cam_h*cam_w} valid correspondences "
          f"({n_valid / (cam_h*cam_w) * 100:.1f}%)")

    return proj_x, proj_y, valid


# ── CLI ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    proj_x, proj_y, valid = decode()

    # Quick visualisation
    vis_x = np.zeros_like(proj_x, dtype=np.uint8)
    vis_x[valid] = (proj_x[valid] * 255 // max(1, proj_x[valid].max())).astype(np.uint8)
    vis_y = np.zeros_like(proj_y, dtype=np.uint8)
    vis_y[valid] = (proj_y[valid] * 255 // max(1, proj_y[valid].max())).astype(np.uint8)

    out = os.path.join(Calibration.CAPTURE_DIR, "decoded_x.png")
    cv2.imwrite(out, vis_x)
    out = os.path.join(Calibration.CAPTURE_DIR, "decoded_y.png")
    cv2.imwrite(out, vis_y)
    print("Saved decoded_x.png / decoded_y.png")
