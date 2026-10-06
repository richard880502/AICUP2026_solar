"""Thermal image normalisation (plan §5).

Assumes the thermal file stores a *single scalar channel* (8/16-bit gray or radiometric
values). If the competition ships pseudo-colour thermal JPGs (iron/rainbow palettes) the
temperature is not recoverable from a single channel; treat those as RGB and decide
the encoder input after looking at the data.
"""
from __future__ import annotations

import numpy as np


def to_float01(
    thermal: np.ndarray,
    mode: str = "percentile",
    lo: float | None = None,
    hi: float | None = None,
    pct: tuple[float, float] = (1.0, 99.0),
) -> np.ndarray:
    """Map a single-channel thermal image to float32 in [0, 1].

    mode="percentile": per-image robust stretch (loses absolute temperature, robust to outliers).
    mode="fixed":      global ``lo``/``hi`` (keeps cross-image temperature comparability;
                       pick them from dataset-wide stats during EDA).
    """
    if thermal.ndim == 3:
        thermal = thermal[..., 0]
    x = thermal.astype(np.float32)
    if mode == "fixed":
        if lo is None or hi is None:
            raise ValueError("mode='fixed' requires lo and hi")
    elif mode == "percentile":
        lo, hi = np.percentile(x, pct)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return np.clip((x - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)


def to_3ch(x01: np.ndarray) -> np.ndarray:
    """Plan §5 baseline option 1: replicate to 3 channels for an RGB-pretrained encoder."""
    return np.repeat(x01[..., None], 3, axis=-1)
