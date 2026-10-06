import cv2
import numpy as np
import pytest

from pvdefect.datasets.splits import group_split
from pvdefect.datasets.thermal import to_3ch, to_float01
from pvdefect.preprocessing.align_rgb_thermal import estimate_shift


def test_thermal_percentile_and_fixed():
    x = np.linspace(0, 65535, 10000, dtype=np.uint16).reshape(100, 100)
    y = to_float01(x)
    assert y.dtype == np.float32 and 0 <= y.min() and y.max() <= 1
    z = to_float01(x, mode="fixed", lo=0, hi=65535)
    assert z.max() == pytest.approx(1.0) and z.min() == 0
    assert to_3ch(z).shape == (100, 100, 3)
    with pytest.raises(ValueError):
        to_float01(x, mode="fixed")


def test_group_split_has_no_leakage():
    groups = np.repeat(np.arange(40), 5)  # 40 panels x 5 frames
    tr, va = group_split(groups, val_fraction=0.2, seed=1)
    assert set(groups[tr]).isdisjoint(groups[va])
    assert len(tr) + len(va) == len(groups) and len(va) > 0


def _scene(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    img = np.zeros(size, np.float32)
    for _ in range(25):
        x, y = rng.integers(10, size[1] - 40), rng.integers(10, size[0] - 40)
        w, h = rng.integers(10, 35), rng.integers(10, 35)
        img[y : y + h, x : x + w] = rng.uniform(0.3, 1.0)
    return cv2.GaussianBlur(img, (0, 0), 2)


def test_estimate_shift_recovers_known_translation():
    base = _scene()
    rgb = np.repeat((base * 255).astype(np.uint8)[..., None], 3, -1)
    # thermal = same scene shifted right by 8 px, down by 4 px, different intensity scale
    M = np.float32([[1, 0, 8], [0, 1, 4]])
    thermal = cv2.warpAffine(base * 60 + 20, M, (base.shape[1], base.shape[0]))
    est = estimate_shift(rgb, thermal.astype(np.float32), work_size=320)
    assert est.dx == pytest.approx(-8, abs=1.5) and est.dy == pytest.approx(-4, abs=1.5)
    assert est.response > 0.1


def test_estimate_shift_zero_when_aligned():
    base = _scene(1)
    rgb = np.repeat((base * 255).astype(np.uint8)[..., None], 3, -1)
    est = estimate_shift(rgb, base * 40 + 10, work_size=320)
    assert abs(est.dx) < 1 and abs(est.dy) < 1
