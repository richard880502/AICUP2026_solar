"""ROI images for the VLM stage (plan §12-14): global view, local crop, mask-highlighted crop.

One call per candidate instance (a polygon from the segmentation model or from GT). The images
come from a single modality (EO crops for crack candidates, IR crops for hotspot candidates):
EO and IR are only scene-paired, not pixel-aligned, so a panel cannot be cropped "in both" yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RoiImages:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 of the crop in the source image
    crop: np.ndarray  # plain crop
    overlay: np.ndarray  # same crop, polygon filled red (semi-transparent) + outline
    global_view: np.ndarray  # whole image downscaled, polygon outlined


def expand_box(poly: np.ndarray, w: int, h: int, margin: float = 0.15, min_size: int = 32) -> tuple[int, int, int, int]:
    """Polygon bbox grown by ``margin`` of its size on each side (so surrounding context is visible),
    at least ``min_size`` px, clipped to the image."""
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    mx, my = max((x1 - x0) * margin, (min_size - (x1 - x0)) / 2, 0), max((y1 - y0) * margin, (min_size - (y1 - y0)) / 2, 0)
    bx0, by0 = int(max(0, np.floor(x0 - mx))), int(max(0, np.floor(y0 - my)))
    bx1, by1 = int(min(w, np.ceil(x1 + mx))), int(min(h, np.ceil(y1 + my)))
    return bx0, by0, max(bx1, bx0 + 1), max(by1, by0 + 1)


def build_roi(img: np.ndarray, poly: np.ndarray, margin: float = 0.15, crop_side: int | None = 448,
              global_side: int = 768, alpha: float = 0.35) -> RoiImages:
    """``img`` is HxWx3 (RGB order; gray IR should be replicated to 3 channels by the caller)."""
    h, w = img.shape[:2]
    poly = np.asarray(poly, np.float32)
    x0, y0, x1, y1 = expand_box(poly, w, h, margin)
    crop = img[y0:y1, x0:x1].copy()

    local = np.round(poly - [x0, y0]).astype(np.int32)
    fill = crop.copy()
    cv2.fillPoly(fill, [local], (255, 0, 0))
    overlay = cv2.addWeighted(fill, alpha, crop, 1 - alpha, 0)
    cv2.polylines(overlay, [local], True, (255, 0, 0), 2)

    g = img.copy()
    cv2.polylines(g, [np.round(poly).astype(np.int32)], True, (255, 0, 0), max(2, round(max(h, w) / 300)))
    s = global_side / max(h, w)
    if s < 1:
        g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    if crop_side:  # keep aspect ratio, longest side -> crop_side (also upsamples small panels)
        s = crop_side / max(crop.shape[:2])
        size = (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        overlay = cv2.resize(overlay, size, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return RoiImages((x0, y0, x1, y1), crop, overlay, g)
