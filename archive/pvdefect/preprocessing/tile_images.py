"""Sliding-window tiling for high-resolution images (plan §9).

Tiles are axis-aligned windows in global pixel coordinates. The last tile along
each axis is shifted back so it ends exactly on the image edge, which means every
tile is full-size (unless the image itself is smaller than the tile) and the
whole image is always covered.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def grid_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return starts


def make_tiles(h: int, w: int, tile: int = 1024, overlap: float = 0.25) -> list[Tile]:
    """Row-major list of tiles covering an h x w image with the given overlap fraction."""
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    stride = max(1, int(round(tile * (1 - overlap))))
    return [
        Tile(x0, y0, min(x0 + tile, w), min(y0 + tile, h))
        for y0 in grid_starts(h, tile, stride)
        for x0 in grid_starts(w, tile, stride)
    ]


def crop(img: np.ndarray, t: Tile) -> np.ndarray:
    return img[t.y0 : t.y1, t.x0 : t.x1]


def clip_box_to_tile(box_xyxy: tuple[float, float, float, float], t: Tile) -> tuple[float, float, float, float] | None:
    """Global-coordinate box -> tile-local box, clipped; None if no overlap."""
    x0, y0, x1, y1 = box_xyxy
    cx0, cy0 = max(x0, t.x0), max(y0, t.y0)
    cx1, cy1 = min(x1, t.x1), min(y1, t.y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return cx0 - t.x0, cy0 - t.y0, cx1 - t.x0, cy1 - t.y0
