"""Tests of the area-preserving cross-image transplant (--area-preserve, issue #1 / v23)."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pipeline"))
import make_transplant as mt  # noqa: E402  pylint: disable=wrong-import-position


def _quad(x0: int, y0: int, w: int = 60, h: int = 90) -> np.ndarray:
    return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], np.float32)


def _scene(levels: dict[int, int], size: tuple[int, int] = (240, 400)) -> tuple[np.ndarray, list[np.ndarray]]:
    """Grey image with one flat 60x90 panel every 70 px; ``levels[i]`` = grey level of panel i (default 100)."""
    img = np.zeros(size, np.uint8)
    quads = [_quad(10 + 70 * i, 20) for i in range(5)]
    for i, q in enumerate(quads):
        x0, y0 = q[0].astype(int)
        img[y0:y0 + 90, x0:x0 + 60] = levels.get(i, 100)
    return img, quads


def _inside_median(img: np.ndarray, quad: np.ndarray) -> float:
    return float(np.median(img[mt.region_median(img, quad)[1]]))


def test_area_shift_is_hotspot_minus_neighbours() -> None:
    """Source normal median 100, hotspot 140 -> shift 40 (cap 40)."""
    img, quads = _scene({2: 140})
    shift = mt.area_shift(img, quads[2], quads[:2] + quads[3:], k=4, min_neighbours=3, max_delta=40)
    assert shift == pytest.approx(40.0)


def test_area_shift_clipped_and_never_negative() -> None:
    """A bigger gap is clipped to max_delta, a colder panel gives 0."""
    hot, quads = _scene({2: 170})
    assert mt.area_shift(hot, quads[2], quads[:2] + quads[3:], k=4, min_neighbours=3, max_delta=40) == pytest.approx(40.0)
    cold, quads = _scene({2: 60})
    assert mt.area_shift(cold, quads[2], quads[:2] + quads[3:], k=4, min_neighbours=3, max_delta=40) == pytest.approx(0.0)


def test_area_shift_falls_back_without_reliable_neighbours() -> None:
    """Fewer than three usable neighbours -> None, so the caller uses the plain v22 alignment."""
    img, quads = _scene({2: 140})
    assert mt.area_shift(img, quads[2], quads[:2], k=4, min_neighbours=3, max_delta=40) is None
    black = np.zeros_like(img)
    assert mt.area_shift(black, quads[2], quads[:2] + quads[3:], k=4, min_neighbours=3, max_delta=40) is None


def test_transplant_area_keeps_relative_brightness_point_does_not() -> None:
    """Target normal 80: area paste ~120 (80 + 40), point paste ~80 (v22 median alignment)."""
    src, sq = _scene({2: 140})
    tgt, tq = _scene({2: 80})
    shift = mt.area_shift(src, sq[2], sq[:2] + sq[3:], k=4, min_neighbours=3, max_delta=40)
    area = mt.transplant(tgt, tq[2], src, sq[2], 1.0, shift)
    point = mt.transplant(tgt, tq[2], src, sq[2], 1.0, 0.0)
    assert _inside_median(area, tq[2]) == pytest.approx(120, abs=1)
    assert _inside_median(point, tq[2]) == pytest.approx(80, abs=1)


def test_transplant_default_matches_v22_formula_and_touches_only_the_target_quad() -> None:
    """shift=0 reproduces the old clip((w - med_s) * gain + med_t); pixels outside the target panel are unchanged."""
    src, sq = _scene({2: 150})
    rng = np.random.default_rng(0)
    src = np.clip(src.astype(int) + rng.integers(-5, 6, src.shape), 0, 255).astype(np.uint8)
    tgt, tq = _scene({2: 70})
    out = mt.transplant(tgt, tq[2], src, sq[2], 1.1)
    med_s, mask = mt.region_median(src, sq[2])
    med_t, _ = mt.region_median(tgt, tq[2])
    expected = np.clip((src[mask].astype(np.float32) - med_s) * 1.1 + med_t, 0, 255)
    assert np.allclose(np.sort(out[mt.region_median(tgt, tq[2])[1]]), np.sort(expected), atol=3)
    outside = ~mt.region_median(tgt, tq[2])[1]
    assert np.array_equal(out[outside], tgt[outside])


def test_transplant_saturates_at_255() -> None:
    """A large shift on a bright target is clipped, never wrapped."""
    src, sq = _scene({2: 140})
    tgt, tq = _scene({2: 240})
    out = mt.transplant(tgt, tq[2], src, sq[2], 1.0, 40.0)
    assert out.max() <= 255 and _inside_median(out, tq[2]) == pytest.approx(255, abs=1)
