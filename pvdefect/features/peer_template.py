"""Extracts peer-relative thermal features from rectified panel images.

The representation converts an entire thermal image to foreground percentile
ranks, rectifies each panel, and compares it with nearby panels and the robust
image-level panel template.  It therefore uses temperature ordering within a
scene instead of camera-specific absolute intensity.

Example:
    features = peer_features(gray_image, panel_polygons)
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

# OpenCV exposes extension members dynamically, which pylint cannot inspect.
# pylint: disable=no-member

_CROP_WIDTH = 32
_CROP_HEIGHT = 16
_BACKGROUND_MAXIMUM = 5


def rank_foreground(image: np.ndarray) -> np.ndarray:
    """Maps foreground pixels to midpoint percentile ranks.

    Args:
        image: An eight-bit, single-channel thermal image.

    Returns:
        A float32 image in the range zero to one. Background remains zero.

    Raises:
        ValueError: If the input is not an eight-bit grayscale image or has
            fewer than 50 foreground pixels.
    """
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Thermal image must be a two-dimensional uint8 array.")
    foreground = image > _BACKGROUND_MAXIMUM
    foreground_count = int(np.count_nonzero(foreground))
    if foreground_count < 50:
        raise ValueError("Thermal image has fewer than 50 foreground pixels.")
    counts = np.bincount(image[foreground], minlength=256).astype(np.float64)
    starts = np.cumsum(counts) - counts
    midpoint = starts + ((counts - 1.0) / 2.0)
    lookup = midpoint / max(foreground_count - 1, 1)
    ranked = np.zeros(image.shape, dtype=np.float32)
    ranked[foreground] = lookup[image[foreground]].astype(np.float32)
    return ranked


def _ordered_rectangle(points: np.ndarray) -> np.ndarray:
    """Returns a clockwise minimum-area rectangle with a long first edge."""
    polygon = np.asarray(points, dtype=np.float32)
    rectangle = cv2.minAreaRect(cv2.convexHull(polygon))
    corners = cv2.boxPoints(rectangle).astype(np.float32)
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    ordered = corners[np.argsort(angles)]
    edges = np.linalg.norm(
        np.roll(ordered, -1, axis=0) - ordered,
        axis=1,
    )
    ordered = np.roll(ordered, -int(np.argmax(edges)), axis=0)
    first_edge = ordered[1] - ordered[0]
    second_edge = ordered[2] - ordered[1]
    cross_product = (
        first_edge[0] * second_edge[1]
        - first_edge[1] * second_edge[0]
    )
    if cross_product < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def _rectify(ranked_image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rectifies one panel to a compact, fixed-size horizontal crop."""
    source = _ordered_rectangle(points)
    destination = np.asarray(
        (
            (0, 0),
            (_CROP_WIDTH - 1, 0),
            (_CROP_WIDTH - 1, _CROP_HEIGHT - 1),
            (0, _CROP_HEIGHT - 1),
        ),
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        ranked_image,
        transform,
        (_CROP_WIDTH, _CROP_HEIGHT),
        flags=cv2.INTER_LINEAR,
    ).astype(np.float32)


def peer_features(
    image: np.ndarray,
    polygons: Sequence[np.ndarray],
    neighbor_count: int = 4,
) -> np.ndarray:
    """Builds relative thermal features for every panel in one image.

    Args:
        image: An eight-bit grayscale thermal image.
        polygons: Panel polygons in image coordinates.
        neighbor_count: Maximum spatial neighbors used for the local template.

    Returns:
        A float32 feature matrix with one row per polygon and 12 columns.

    Raises:
        ValueError: If no polygons are supplied or neighbor_count is negative.
    """
    if not polygons:
        raise ValueError("At least one panel polygon is required.")
    if neighbor_count < 0:
        raise ValueError("Neighbor count must be non-negative.")
    ranked = rank_foreground(image)
    crops = np.stack(
        [_rectify(ranked, np.asarray(polygon)) for polygon in polygons],
    )
    global_template = np.median(crops, axis=0)
    centers = np.stack(
        [np.asarray(polygon).mean(axis=0) for polygon in polygons],
    )
    distances = np.linalg.norm(
        centers[:, None] - centers[None],
        axis=2,
    )
    actual_neighbor_count = min(neighbor_count, len(crops) - 1)
    if actual_neighbor_count:
        neighbor_indices = np.argsort(distances, axis=1)[
            :, 1:actual_neighbor_count + 1
        ]
        local_templates = crops[neighbor_indices].mean(axis=1)
    else:
        local_templates = np.broadcast_to(global_template, crops.shape)
    local_residuals = crops - local_templates
    global_residuals = crops - global_template
    features = np.column_stack(
        (
            crops.mean(axis=(1, 2)),
            np.percentile(crops, 90, axis=(1, 2)),
            crops.std(axis=(1, 2)),
            local_residuals.mean(axis=(1, 2)),
            np.percentile(local_residuals, 90, axis=(1, 2)),
            np.percentile(local_residuals, 99, axis=(1, 2)),
            np.maximum(local_residuals, 0).mean(axis=(1, 2)),
            (local_residuals > 0.08).mean(axis=(1, 2)),
            global_residuals.mean(axis=(1, 2)),
            np.percentile(global_residuals, 90, axis=(1, 2)),
            np.maximum(global_residuals, 0).mean(axis=(1, 2)),
            (global_residuals > 0.08).mean(axis=(1, 2)),
        ),
    )
    return features.astype(np.float32)
