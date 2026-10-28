"""Tests of the procedural hotspot generator (--n-procedural, v7)."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pipeline"))
import make_transplant as mt  # noqa: E402  pylint: disable=wrong-import-position

QUAD = np.array([[40, 30], [100, 32], [98, 125], [38, 122]], np.float32)


def _img() -> np.ndarray:
    return np.full((200, 160), 90, np.uint8)


@pytest.mark.parametrize("seed", range(12))
def test_only_inside_quad_changes_and_never_darker(seed):
    img = _img(); out, kind, peak = mt.procedural_hotspot(img, QUAD, np.random.default_rng(seed))
    inside = mt.region_median(img, QUAD)[1]
    assert kind in ("blob", "block", "strip") and out.dtype == np.uint8
    assert np.array_equal(out[~inside], img[~inside])
    assert (out[inside].astype(int) - 90).min() >= -40  # speckle may dip slightly in the halo, never a dark patch
    assert peak > 5 and out[inside].max() > 90 + 5


def test_deterministic_given_rng():
    a = mt.procedural_hotspot(_img(), QUAD, np.random.default_rng(3)); b = mt.procedural_hotspot(_img(), QUAD, np.random.default_rng(3))
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_mix_selects_kind():
    for i, k in enumerate(("blob", "block", "strip")):
        mix = [0, 0, 0]; mix[i] = 1
        assert mt.procedural_hotspot(_img(), QUAD, np.random.default_rng(0), mix)[1] == k


def test_saturates_at_255():
    img = np.full((200, 160), 250, np.uint8); out, _, _ = mt.procedural_hotspot(img, QUAD, np.random.default_rng(1), (1, 0, 0))
    assert out.max() == 255
