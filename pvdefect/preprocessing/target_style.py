"""Transfers unlabeled target-domain intensity statistics to source images."""

import pathlib

import numpy as np


def _histogram_lut(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Creates a rank-preserving source-to-target intensity lookup table."""
    source_hist = np.bincount(source, minlength=256).astype(np.float64)
    target_hist = np.bincount(target, minlength=256).astype(np.float64)
    source_cdf = np.cumsum(source_hist) / source_hist.sum()
    target_cdf = np.cumsum(target_hist) / target_hist.sum()
    return np.searchsorted(target_cdf, source_cdf).clip(0, 255).astype(
        np.uint8,
    )


def transfer_histogram(
    source_image: np.ndarray,
    target_image: np.ndarray,
) -> np.ndarray:
    """Transfers non-background intensity statistics to a source image.

    Args:
        source_image: Labelled grayscale training image.
        target_image: Unlabelled, grayscale-normalised test image.

    Returns:
        A uint8 image with source geometry and target intensity distribution.

    Raises:
        ValueError: If either image lacks enough non-background pixels.
    """
    source_mask = source_image > 5
    target_mask = target_image > 5
    if np.count_nonzero(source_mask) < 50:
        raise ValueError("Source image has fewer than 50 foreground pixels.")
    if np.count_nonzero(target_mask) < 50:
        raise ValueError("Target image has fewer than 50 foreground pixels.")
    lookup = _histogram_lut(
        source_image[source_mask],
        target_image[target_mask],
    )
    transferred = np.zeros_like(source_image)
    transferred[source_mask] = lookup[source_image[source_mask]]
    return transferred


def rank_normalize(image: np.ndarray) -> np.ndarray:
    """Maps foreground intensities to their within-image percentile ranks.

    This representation is invariant to monotonic camera contrast mappings.
    Spatial structure and black background pixels are preserved.

    Args:
        image: Grayscale thermal image.

    Returns:
        A uint8 percentile-rank image with black background.

    Raises:
        ValueError: If the image lacks enough non-background pixels.
    """
    foreground = image > 5
    values = image[foreground]
    if values.size < 50:
        raise ValueError("Image has fewer than 50 foreground pixels.")
    histogram = np.bincount(values, minlength=256).astype(np.float64)
    cumulative = np.cumsum(histogram)
    cumulative /= cumulative[-1]
    lookup = np.rint(6 + (249 * cumulative)).clip(6, 255).astype(np.uint8)
    normalized = np.zeros_like(image)
    normalized[foreground] = lookup[values]
    return normalized


def ir_yolo_data_yaml(dataset_root: pathlib.Path) -> str:
    """Returns the shared two-class IR dataset configuration."""
    return (
        f"path: {dataset_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: solar_panel\n"
        "  1: hotspot\n"
    )
