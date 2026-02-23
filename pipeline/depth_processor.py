"""
Create projection masks from ZED depth data (and optional segmentation).
"""
import cv2
import numpy as np

from config import DepthMask


class DepthProcessor:
    def __init__(self, min_depth=DepthMask.MIN, max_depth=DepthMask.MAX):
        self.min_depth = min_depth
        self.max_depth = max_depth
        # Cache structuring element (avoid per-frame allocation)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def create_mask(self, depth):
        """Binary mask: 255 where projection is allowed, 0 elsewhere."""
        ok = np.isfinite(depth) & (depth >= self.min_depth) & (depth <= self.max_depth)
        mask = (ok * 255).astype(np.uint8)

        # Clean up with morphology
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.medianBlur(mask, DepthMask.FILTER_KERNEL)
        return mask

    def create_combined_mask(self, depth, seg_mask, target_classes):
        """AND depth mask with semantic segmentation mask."""
        d_mask = self.create_mask(depth)
        s_mask = np.isin(seg_mask, target_classes).astype(np.uint8) * 255
        return cv2.bitwise_and(d_mask, s_mask)
