"""Tests peer-relative thermal panel features."""

import cv2
import numpy as np

from pvdefect.features import peer_template

# OpenCV exposes extension members dynamically, which pylint cannot inspect.
# pylint: disable=no-member


def _panels() -> list[np.ndarray]:
    """Returns three simple panel polygons."""
    return [
        np.asarray(((4, 4), (27, 4), (27, 19), (4, 19))),
        np.asarray(((35, 4), (58, 4), (58, 19), (35, 19))),
        np.asarray(((66, 4), (89, 4), (89, 19), (66, 19))),
    ]


def _thermal_image() -> np.ndarray:
    """Builds a small image with one hotter panel."""
    image: np.ndarray = np.zeros((24, 96), dtype=np.uint8)
    for index, polygon in enumerate(_panels()):
        cv2.fillPoly(image, (polygon.astype(np.int32),), 80 + index * 30)
    return image


def test_rank_foreground_is_monotonic_invariant() -> None:
    """Produces equal ranks after a strictly monotonic remapping."""
    image = _thermal_image()
    remapped = np.where(image > 5, image.astype(np.uint16) * 2, 0)
    remapped = remapped.clip(0, 255).astype(np.uint8)
    np.testing.assert_allclose(
        peer_template.rank_foreground(image),
        peer_template.rank_foreground(remapped),
    )


def test_peer_features_are_finite_and_panel_aligned() -> None:
    """Returns one finite feature vector per supplied panel."""
    features = peer_template.peer_features(_thermal_image(), _panels())
    assert features.shape == (3, 12)
    assert np.isfinite(features).all()
    assert features[2, 0] > features[0, 0]


def test_peer_features_support_a_single_panel() -> None:
    """Uses the global template when no spatial neighbor exists."""
    features = peer_template.peer_features(
        _thermal_image(),
        _panels()[:1],
    )
    assert features.shape == (1, 12)
    np.testing.assert_allclose(features[0, 3:], 0.0)
