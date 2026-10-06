"""Group-aware train/val split (plan §27).

The group key (panel / site / session / device) has to come from the dataset's metadata
or file naming - decide it during EDA. Random image-level splits leak near-duplicate frames.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def group_split(
    groups: Sequence,
    labels: Sequence | None = None,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx) with no group on both sides.

    ``labels`` (e.g. each image's rarest defect class) makes the split approximately
    class-stratified; without it the split is group-only.
    """
    groups = np.asarray(groups)
    n_splits = max(2, int(round(1 / val_fraction)))
    y = np.zeros(len(groups), dtype=int) if labels is None else np.asarray(labels)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(groups)), y, groups))
    assert not set(groups[train_idx]) & set(groups[val_idx])
    return train_idx, val_idx
