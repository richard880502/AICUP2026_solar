"""Tests target-domain histogram transfer for thermal imagery."""

import numpy as np
import pytest

from pvdefect.preprocessing import target_style


def test_transfer_preserves_background_and_intensity_order() -> None:
    """Leaves the canvas black and keeps source thermal ordering."""
    source: np.ndarray = np.zeros((10, 10), dtype=np.uint8)
    source[:5] = np.arange(10, 60, dtype=np.uint8).reshape(5, 10)
    target: np.ndarray = np.arange(
        100,
        200,
        dtype=np.uint8,
    ).reshape(10, 10)

    transferred = target_style.transfer_histogram(source, target)

    assert np.all(transferred[5:] == 0)
    assert np.all(np.diff(transferred[:5].ravel()) >= 0)
    assert transferred[source > 5].min() >= 100
    assert transferred[source > 5].max() <= 199


def test_transfer_rejects_empty_foreground() -> None:
    """Rejects images without a meaningful foreground histogram."""
    empty: np.ndarray = np.zeros((10, 10), dtype=np.uint8)
    valid: np.ndarray = np.full((10, 10), 100, dtype=np.uint8)

    with pytest.raises(ValueError, match="Source image"):
        target_style.transfer_histogram(empty, valid)
    with pytest.raises(ValueError, match="Target image"):
        target_style.transfer_histogram(valid, empty)


def test_rank_normalize_is_invariant_to_monotonic_mapping() -> None:
    """Produces equal ranks after a strictly monotonic intensity mapping."""
    source: np.ndarray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    source[source <= 5] = 0
    remapped: np.ndarray = np.where(
        source > 5,
        (source.astype(np.uint16) * 2) + 20,
        0,
    ).astype(np.uint8)

    normalized_source = target_style.rank_normalize(source)
    normalized_remapped = target_style.rank_normalize(remapped)

    assert np.array_equal(normalized_source, normalized_remapped)
    assert np.all(normalized_source[source == 0] == 0)
