"""
Build the inverse Look-Up Table (LUT) from decoded correspondences.

The LUT is indexed by *projector* pixel (u_p, v_p) and stores the
corresponding *camera* UV coordinates in [0, 1].  This allows the
fragment shader to ask: "For this projector pixel, where should I
sample the camera image?"
"""
import os

import cv2
import numpy as np

from config import Calibration, Projector
from calibration.graycode_decoder import decode


def _fill_holes_float32(data, hole_mask):
    """
    Fill holes in float32 data using iterative neighbor averaging.

    This preserves full float32 precision unlike cv2.inpaint which
    requires uint8 input.

    Parameters
    ----------
    data      : (H, W) float32 array with valid data where hole_mask is False
    hole_mask : (H, W) bool array, True = hole to fill

    Returns
    -------
    filled : (H, W) float32 array with holes filled
    """
    filled = data.copy()
    mask = hole_mask.copy()

    # 3x3 kernel for neighbor averaging (excludes center)
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.float32)

    # Maximum iterations = diagonal length (sufficient for any hole)
    max_iter = int(np.sqrt(data.shape[0]**2 + data.shape[1]**2)) + 1

    for _ in range(max_iter):
        if not np.any(mask):
            break

        # Compute sum of valid neighbors for each pixel
        valid_data = np.where(mask, 0.0, filled)
        neighbor_sum = cv2.filter2D(valid_data, -1, kernel,
                                    borderType=cv2.BORDER_REPLICATE)

        # Count valid neighbors for each pixel
        valid_count = cv2.filter2D((~mask).astype(np.float32), -1, kernel,
                                   borderType=cv2.BORDER_REPLICATE)

        # Fill hole pixels that have at least one valid neighbor
        fillable = mask & (valid_count > 0)
        filled[fillable] = neighbor_sum[fillable] / valid_count[fillable]
        mask[fillable] = False

    return filled


def build_lut(proj_x, proj_y, valid, proj_w=None, proj_h=None):
    """
    Build inverse LUT: projector pixel → camera UV.

    Parameters
    ----------
    proj_x, proj_y : (cam_h, cam_w) int32  — projector coords per camera pixel
    valid          : (cam_h, cam_w) bool
    proj_w, proj_h : projector resolution

    Returns
    -------
    lut : (proj_h, proj_w, 2) float32  — camera (u, v) in [0,1];  -1 = unmapped
    """
    proj_w = proj_w or Projector.WIDTH
    proj_h = proj_h or Projector.HEIGHT
    cam_h, cam_w = proj_x.shape

    lut = np.full((proj_h, proj_w, 2), -1.0, dtype=np.float32)

    # Scatter camera UVs into projector-space LUT
    ys, xs = np.where(valid)
    px = proj_x[ys, xs]
    py = proj_y[ys, xs]

    # Bounds check
    mask = (px >= 0) & (px < proj_w) & (py >= 0) & (py < proj_h)
    px, py, xs, ys = px[mask], py[mask], xs[mask], ys[mask]

    cam_u = xs.astype(np.float32) / cam_w
    cam_v = ys.astype(np.float32) / cam_h

    # If multiple camera pixels map to the same projector pixel, last write wins
    lut[py, px, 0] = cam_u
    lut[py, px, 1] = cam_v

    # ── Fill holes via iterative neighbor averaging ─────────────────
    hole_mask = lut[:, :, 0] < 0
    mapped_count = int(np.sum(~hole_mask))
    print(f"Direct coverage: {mapped_count}/{proj_w*proj_h} "
          f"({mapped_count / (proj_w*proj_h) * 100:.1f}%)")

    if mapped_count > 0 and np.any(hole_mask):
        # Initialize holes to 0 before filling (required for averaging)
        lut[hole_mask, 0] = 0.0
        lut[hole_mask, 1] = 0.0

        # Fill each channel separately, preserving float32 precision
        lut[:, :, 0] = _fill_holes_float32(lut[:, :, 0], hole_mask)
        lut[:, :, 1] = _fill_holes_float32(lut[:, :, 1], hole_mask)

        filled_count = int(np.sum(hole_mask))
        print(f"Filled {filled_count} holes via neighbor averaging")

    return lut


def save_lut(lut, path=None):
    path = path or Calibration.LUT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, lut)
    print(f"LUT saved → {path}  shape={lut.shape}")


# ── CLI ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    proj_x, proj_y, valid = decode()
    lut = build_lut(proj_x, proj_y, valid)
    save_lut(lut)
