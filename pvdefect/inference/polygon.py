"""Mask -> polygon conversion (plan §10).

Every knob here (threshold, min_area, epsilon, ...) is meant to be searched against
the official evaluator on validation rather than hand-set; defaults are only a
starting point.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PolygonParams:
    mask_threshold: float = 0.5
    min_area: float = 16.0  # px^2, applied per contour
    epsilon_ratio: float = 0.002  # approxPolyDP epsilon as a fraction of contour perimeter
    keep_holes: bool = False  # holes are dropped by default; polygon formats rarely express them
    max_polygons: int | None = None  # keep the N largest contours per mask


def mask_to_polygons(mask: np.ndarray, p: PolygonParams = PolygonParams()) -> list[np.ndarray]:
    """Return a list of (N, 2) float32 arrays of (x, y) vertices, largest contour first.

    ``mask`` may be bool/uint8 or float probabilities; floats are thresholded at
    ``p.mask_threshold``.
    """
    if mask.dtype == bool:
        binary = mask.astype(np.uint8)
    elif np.issubdtype(mask.dtype, np.floating):
        binary = (mask >= p.mask_threshold).astype(np.uint8)
    else:
        binary = (mask > 0).astype(np.uint8)

    mode = cv2.RETR_CCOMP if p.keep_holes else cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)

    polys = []
    for c in contours:
        if cv2.contourArea(c) < p.min_area:
            continue
        eps = p.epsilon_ratio * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True) if eps > 0 else c
        if len(approx) < 3:
            continue
        polys.append(approx.reshape(-1, 2).astype(np.float32))

    polys.sort(key=lambda a: -cv2.contourArea(a))
    return polys[: p.max_polygons] if p.max_polygons else polys


def simplify(poly: np.ndarray, epsilon_ratio: float) -> np.ndarray:
    """approxPolyDP on an existing (N, 2) polygon; falls back to the input if it collapses below 3 points."""
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    eps = epsilon_ratio * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2) if eps > 0 else c.reshape(-1, 2)
    return approx.astype(np.float32) if len(approx) >= 3 else np.asarray(poly, np.float32)


def fit_quad(poly: np.ndarray) -> np.ndarray:
    """Minimum-area rotated rectangle as 4 vertices. Ground truth is ~99% four-vertex
    polygons (panels, cracks, hotspots), so this is a strong prior for the final shape."""
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, np.float32).reshape(-1, 1, 2))).astype(np.float32)


def polygons_to_mask(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    """Rasterise polygons back to a bool mask (for round-trip checks and GT loading)."""
    out = np.zeros((h, w), np.uint8)
    for poly in polys:
        cv2.fillPoly(out, [np.round(poly).astype(np.int32)], 1)
    return out.astype(bool)
