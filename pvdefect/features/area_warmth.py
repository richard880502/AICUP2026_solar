"""Extracts whole-panel warmth features from raw restored thermal gray levels.

Peer residuals vanish when a whole array is warm, and percentile ranks squeeze
a scene in which many panels are hot. These features instead compare each
panel's raw gray level with the non-panel background, and split the panel
means of one image into a cool and a warm cluster with Otsu's criterion.
Gray levels are only relative: cameras stretch every image to its own range,
so contrasts are also reported in units of the image's 1-99 percentile span.

Example:
    features = area_features(gray_image, panel_polygons)
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

FEATURE_NAMES = (
    "contrast_raw",
    "contrast_span",
    "minus_median_span",
    "otsu_margin",
    "in_warm_cluster",
    "warm_fraction",
    "cluster_separation",
    "warm_times_separation",
)
_BACKGROUND_MAXIMUM = 5
_DILATION = 15
_MINIMUM_BACKGROUND = 50
_MINIMUM_PANELS = 6
_SEPARATION_FLOOR = 0.02


def _otsu_threshold(values: np.ndarray) -> tuple[float, float]:
    """Best two-cluster split of one-dimensional values.

    Returns:
        The threshold midway between the clusters and the between-cluster
        gap divided by the pooled within-cluster spread.
    """
    ordered = np.sort(values)
    count = len(ordered)
    best_score, best_index = -1.0, 1
    for index in range(1, count):
        low, high = ordered[:index], ordered[index:]
        weight = index * (count - index) / count**2
        score = weight * (high.mean() - low.mean()) ** 2
        if score > best_score:
            best_score, best_index = score, index
    low, high = ordered[:best_index], ordered[best_index:]
    threshold = float((ordered[best_index - 1] + ordered[best_index]) / 2)
    spread = float(np.sqrt(
        (low.var() * len(low) + high.var() * len(high)) / count,
    ))
    return threshold, float(high.mean() - low.mean()) / (
        spread + _SEPARATION_FLOOR)


def area_features(  # pylint: disable=too-many-locals
    image: np.ndarray,
    polygons: Sequence[np.ndarray],
) -> np.ndarray:
    """Builds raw-contrast and warm-cluster features for every panel.

    Args:
        image: An eight-bit grayscale thermal image.
        polygons: Panel polygons in image coordinates.

    Returns:
        A float32 matrix with one row per polygon, columns as FEATURE_NAMES.

    Raises:
        ValueError: If no polygons are supplied or the image is not uint8.
    """
    if not polygons:
        raise ValueError("At least one panel polygon is required.")
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Thermal image must be a two-dimensional uint8 array.")
    foreground = image > _BACKGROUND_MAXIMUM
    union = np.zeros(image.shape, dtype=np.uint8)
    means = np.zeros(len(polygons))
    for index, polygon in enumerate(polygons):
        corners = np.round(np.asarray(polygon)).astype(np.int32)
        mask = np.zeros(image.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [corners], 1)
        union |= mask
        inside = (mask > 0) & foreground
        means[index] = image[inside].mean() if inside.any() else 0.0
    background = foreground & (cv2.dilate(
        union, np.ones((_DILATION, _DILATION), np.uint8)) == 0)
    reference = background if (
        background.sum() >= _MINIMUM_BACKGROUND) else foreground
    background_level = float(np.median(image[reference]))
    low, high = np.percentile(image[foreground], (1, 99))
    span = max(float(high - low), 1.0)
    contrast_raw = (means - background_level) / 255.0
    contrast_span = (means - background_level) / span
    minus_median = (means - np.median(means)) / span
    margin = minus_median.copy()
    warm = np.zeros(len(means))
    separation = np.zeros(len(means))
    if len(means) >= _MINIMUM_PANELS:
        threshold, gap = _otsu_threshold(means)
        margin = (means - threshold) / span
        warm = (means > threshold).astype(float)
        separation[:] = min(gap, 10.0)
    fraction = np.full(len(means), warm.mean())
    return np.column_stack((
        contrast_raw,
        contrast_span,
        minus_median,
        margin,
        warm,
        fraction,
        separation,
        warm * separation,
    )).astype(np.float32)
