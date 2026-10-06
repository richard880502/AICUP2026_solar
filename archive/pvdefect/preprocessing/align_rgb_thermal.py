"""RGB <-> Thermal alignment diagnostics (plan §26, "one of the most important EDA steps").

This only *measures* residual misalignment; it does not register the images. Gradient
magnitude is used because raw intensities of RGB and thermal are not comparable, but
strong edges (panel frame, cell grid, busbars) usually show up in both.

Treat the result as a heuristic: a low ``response`` means "cannot tell", not "aligned".
Always eyeball an overlay (``edge_overlay``) for a handful of pairs before deciding
between feature-level and ROI-level fusion.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ShiftEstimate:
    dx: float  # thermal needs to move by (dx, dy) px, in RGB resolution, to match RGB
    dy: float
    response: float  # phase-correlation peak in [0, 1]; ~0 means unreliable


def _grad_mag(gray01: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray01.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy)


def _to_gray01(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, (1, 99))
    return np.clip((x - lo) / max(float(hi - lo), 1e-6), 0, 1)


def estimate_shift(rgb: np.ndarray, thermal: np.ndarray, work_size: int = 512) -> ShiftEstimate:
    """Estimate the translation between an RGB image (HxWx3, RGB order) and a thermal image.

    The thermal image is resized to the RGB size first, so a pure resolution difference
    is not reported as a shift; a field-of-view / aspect mismatch will still show up as a
    large shift or a low response.
    """
    h, w = rgb.shape[:2]
    s = work_size / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    a = _grad_mag(cv2.resize(_to_gray01(rgb), size, interpolation=cv2.INTER_AREA))
    b = _grad_mag(cv2.resize(_to_gray01(thermal), size, interpolation=cv2.INTER_AREA))
    win = cv2.createHanningWindow(size, cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, win)
    # phaseCorrelate returns the shift of b relative to a; invert so it is "how to move thermal".
    return ShiftEstimate(dx=-dx / s, dy=-dy / s, response=float(response))


def edge_overlay(rgb: np.ndarray, thermal: np.ndarray) -> np.ndarray:
    """RGB image with the thermal edge map painted red, for visual inspection."""
    h, w = rgb.shape[:2]
    t = cv2.resize(_to_gray01(thermal), (w, h), interpolation=cv2.INTER_AREA)
    e = _grad_mag(t)
    e = e / max(float(np.percentile(e, 99)), 1e-6)
    out = rgb.astype(np.float32).copy()
    out[..., 0] = np.clip(out[..., 0] + 255 * e, 0, 255)
    return out.astype(np.uint8)
