"""Instance merging across tiles / models (plan §9, §35).

Instances carry a cropped bool mask plus its global offset, so tile predictions
never need to be pasted onto a full-resolution canvas.

Two actions on an overlapping pair:
  * ``suppress`` - classic NMS: the lower-scoring instance is dropped.
  * ``union``    - the masks are OR-ed. Use this for objects cut by a tile border
                   (a crack seen as two halves), where NMS would keep a fragment.
Overlap is measured by IoU, or by IoMin (intersection / smaller area), which is
what you want for the "fragment inside a larger instance" case.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np


@dataclass
class Instance:
    mask: np.ndarray  # bool, cropped to the instance's extent
    x0: int  # global x of mask[:, 0]
    y0: int  # global y of mask[0, :]
    score: float
    cls: int

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x0 + self.mask.shape[1], self.y0 + self.mask.shape[0]


def _intersection(a: Instance, b: Instance) -> int:
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0
    ma = a.mask[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0]
    mb = b.mask[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0]
    return int(np.logical_and(ma, mb).sum())


def overlap(a: Instance, b: Instance, metric: Literal["iou", "iomin"]) -> float:
    inter = _intersection(a, b)
    if inter == 0:
        return 0.0
    denom = a.area + b.area - inter if metric == "iou" else min(a.area, b.area)
    return inter / denom if denom else 0.0


def union(a: Instance, b: Instance) -> Instance:
    x0, y0 = min(a.x0, b.x0), min(a.y0, b.y0)
    x1, y1 = max(a.box[2], b.box[2]), max(a.box[3], b.box[3])
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for inst in (a, b):
        m[inst.y0 - y0 : inst.box[3] - y0, inst.x0 - x0 : inst.box[2] - x0] |= inst.mask
    hi = a if a.score >= b.score else b
    return Instance(m, x0, y0, hi.score, hi.cls)


def merge_instances(
    instances: list[Instance],
    thr: float = 0.5,
    metric: Literal["iou", "iomin"] = "iou",
    action: Literal["suppress", "union"] = "suppress",
    class_agnostic: bool = False,
) -> list[Instance]:
    """Greedy score-ordered merge. O(n^2) in the worst case, which is fine for the
    few hundred candidates per image this pipeline produces."""
    kept: list[Instance] = []
    for inst in sorted(instances, key=lambda i: -i.score):
        for k, other in enumerate(kept):
            if not class_agnostic and other.cls != inst.cls:
                continue
            if overlap(inst, other, metric) >= thr:
                if action == "union":
                    kept[k] = union(other, inst)
                break
        else:
            kept.append(replace(inst))
    return kept


def shift_to_global(inst: Instance, tile_x0: int, tile_y0: int) -> Instance:
    """Move a tile-local instance into global image coordinates."""
    return replace(inst, x0=inst.x0 + tile_x0, y0=inst.y0 + tile_y0)
