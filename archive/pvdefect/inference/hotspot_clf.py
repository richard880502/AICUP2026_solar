"""Panel-level hotspot classifier on scene-independent relative thermal features.

A hotspot label in this dataset is mostly a whole panel that is hotter than its neighbours. Features describe each
polygon relative to the OTHER polygons of the same IR image (z-score / rank of mean intensity, hot-pixel share against the
image's own percentiles, within-polygon contrast, relative area). No position features: they inflate in-scene scores but
are a scene shortcut (grouped CV AUC 0.885 -> 0.951 when added), which does not transfer to new scenes.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

FEATURES = ["mean", "std", "p90", "max", "frac>img95", "frac>img90", "rel_area", "z_vs_others", "rank_vs_others", "diff_vs_median", "n_polys"]


def load_gray01(path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lo, hi = np.percentile(g, [1, 99])
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)


def thermal_features(gray01: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    """(n_polys, len(FEATURES)) features of every polygon in one IR image, relative to the others in that image."""
    if not polys:
        return np.zeros((0, len(FEATURES)))
    p90, p95 = np.percentile(gray01, [90, 95])
    areas = np.array([Polygon(p).area for p in polys])
    med_area = max(float(np.median(areas)), 1.0)
    rows = []
    for p, a in zip(polys, areas):
        m = np.zeros(gray01.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        v = gray01[m.astype(bool)] if m.any() else np.array([0.0], np.float32)
        rows.append([v.mean(), v.std(), np.percentile(v, 90), v.max(), (v > p95).mean(), (v > p90).mean(), a / med_area])
    S = np.array(rows); means = S[:, 0]; out = []
    for i in range(len(polys)):
        o = np.delete(means, i)
        z = (means[i] - np.median(o)) / (o.std() + 1e-3) if len(o) else 0.0
        out.append([*S[i], z, (o < means[i]).mean() if len(o) else 0.5, means[i] - np.median(o) if len(o) else 0.0, len(polys)])
    return np.array(out)
