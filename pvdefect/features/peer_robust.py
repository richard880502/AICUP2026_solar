"""Extracts robust peer-relative thermal features that separate arrays.

The existing peer template averages the four nearest panels, so one hot
neighbour pollutes the reference, and its image template is produced by the
panels being judged. These features instead use a median reference of the
nearest panels inside the same array, a reference built only from panels of
the other arrays, and a shape-only score for how far a whole array departs
from the rest of the image. The array score is an image-morphology statistic:
without an external temperature reference it cannot be read as an
array-wide hot spot.

Example:
    features = robust_features(gray_image, panel_polygons)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from pvdefect.features import peer_template

# The rectification helpers are shared with the original peer template.
# pylint: disable=protected-access

FEATURE_NAMES = (
    "local_median_mean",
    "local_median_p90",
    "local_median_p99",
    "local_median_positive_mean",
    "local_residual_area_ratio",
    "cross_array_mean",
    "cross_array_p90",
    "cross_array_area_ratio",
    "has_other_array",
    "has_same_array_peers",
    "array_anomaly_score",
    "panel_vs_array_median",
    "log_array_size",
)
_AREA_THRESHOLD = 0.08
_LINK_RATIO = 1.2
_MAD_FLOOR = 0.02


def panel_arrays(
    polygons: Sequence[np.ndarray],
    link_ratio: float = _LINK_RATIO,
) -> np.ndarray:
    """Groups panels into arrays of mutually adjacent panels.

    Two panels are linked when their centers are closer than link_ratio times
    the mean of their long edges; arrays are the connected components.

    Args:
        polygons: Panel polygons in image coordinates.
        link_ratio: Link distance in units of the mean long edge.

    Returns:
        An integer array label per polygon.
    """
    rectangles = [
        peer_template._ordered_rectangle(np.asarray(polygon))
        for polygon in polygons
    ]
    centers = np.stack([rectangle.mean(axis=0) for rectangle in rectangles])
    lengths = np.asarray(
        [np.linalg.norm(rectangle[1] - rectangle[0])
         for rectangle in rectangles],
    )
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    limit = link_ratio * (lengths[:, None] + lengths[None]) / 2
    adjacency = scipy.sparse.csr_matrix(distances < limit)
    return scipy.sparse.csgraph.connected_components(
        adjacency,
        directed=False,
    )[1]


def _residual_features(residuals: np.ndarray) -> list[np.ndarray]:
    """Mean, p90 and area-ratio statistics of per-panel residual crops."""
    return [
        residuals.mean(axis=(1, 2)),
        np.percentile(residuals, 90, axis=(1, 2)),
        (residuals > _AREA_THRESHOLD).mean(axis=(1, 2)),
    ]


def robust_features(  # pylint: disable=too-many-locals
    image: np.ndarray,
    polygons: Sequence[np.ndarray],
    neighbor_count: int = 4,
) -> np.ndarray:
    """Builds robust, array-aware relative features for every panel.

    Args:
        image: An eight-bit grayscale thermal image.
        polygons: Panel polygons in image coordinates.
        neighbor_count: Maximum same-array neighbors in the local median.

    Returns:
        A float32 matrix with one row per polygon, columns as FEATURE_NAMES.

    Raises:
        ValueError: If no polygons are supplied.
    """
    if not polygons:
        raise ValueError("At least one panel polygon is required.")
    ranked = peer_template.rank_foreground(image)
    crops = np.stack(
        [peer_template._rectify(ranked, np.asarray(polygon))
         for polygon in polygons],
    )
    count = len(crops)
    arrays = panel_arrays(polygons)
    centers = np.stack(
        [np.asarray(polygon).mean(axis=0) for polygon in polygons],
    )
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    global_template = np.median(crops, axis=0)
    local = np.broadcast_to(global_template, crops.shape).copy()
    cross = local.copy()
    same_peers = np.zeros(count, dtype=bool)
    other_array = np.zeros(count, dtype=bool)
    for label in np.unique(arrays):
        inside = arrays == label
        if (~inside).any():
            cross[inside] = np.median(crops[~inside], axis=0)
            other_array[inside] = True
        for index in np.flatnonzero(inside):
            peers = np.flatnonzero(inside & (np.arange(count) != index))
            if len(peers) >= 2:
                nearest = peers[np.argsort(distances[index, peers])]
                local[index] = np.median(
                    crops[nearest[:neighbor_count]],
                    axis=0,
                )
                same_peers[index] = True
    local_residuals = crops - local
    cross_residuals = crops - cross
    means = crops.mean(axis=(1, 2))
    anomaly = np.zeros(count)
    versus_array = np.zeros(count)
    sizes = np.zeros(count)
    for label in np.unique(arrays):
        inside = arrays == label
        sizes[inside] = inside.sum()
        versus_array[inside] = means[inside] - np.median(means[inside])
        if (~inside).any():
            others = means[~inside]
            scale = 1.4826 * np.median(np.abs(others - np.median(others)))
            anomaly[inside] = np.clip(
                (means[inside].mean() - np.median(others))
                / (scale + _MAD_FLOOR),
                -10,
                10,
            )
    local_mean, local_p90, local_area = _residual_features(local_residuals)
    cross_mean, cross_p90, cross_area = _residual_features(cross_residuals)
    features = np.column_stack((
        local_mean,
        local_p90,
        np.percentile(local_residuals, 99, axis=(1, 2)),
        np.maximum(local_residuals, 0).mean(axis=(1, 2)),
        local_area,
        cross_mean,
        cross_p90,
        cross_area,
        other_array.astype(float),
        same_peers.astype(float),
        anomaly,
        versus_array,
        np.log1p(sizes),
    ))
    return features.astype(np.float32)
