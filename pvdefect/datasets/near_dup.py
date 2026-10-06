"""Near-duplicate clustering for leakage-free splits (plan §27).

The dataset has no panel / site / session metadata, but ~45% of images have a >0.98
correlated neighbour scattered across random ids (same panel array, repeated frames).
A random split would leak those, so we cluster by thumbnail similarity (connected
components of the "similar enough" graph) and split by cluster.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def thumbnail_vec(path: str | Path, size: tuple[int, int] = (48, 27)) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    v = cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def cluster_by_similarity(vecs: np.ndarray, thr: float = 0.95) -> np.ndarray:
    """Cluster id per row; rows i, j are linked when their cosine similarity >= thr."""
    adj = csr_matrix((vecs @ vecs.T) >= thr)
    return connected_components(adj, directed=False)[1]


def cluster_images(paths: Sequence[str | Path], thr: float = 0.95) -> np.ndarray:
    return cluster_by_similarity(np.stack([thumbnail_vec(p) for p in paths]), thr)
