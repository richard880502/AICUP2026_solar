"""Polygon-level NMS for instance-segmentation outputs.

Ground truth almost never has overlapping panels (<=0.2% duplicate pairs), but YOLO box-NMS leaves mask-level
duplicates and fragments (test predictions: up to 7% duplicate pairs and 6% partial overlaps per IR panel). The official
metric penalises duplicate and extra detections, so overlapping same-class polygons are merged greedily by score.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon


def _poly(p) -> Polygon:
    q = Polygon(np.asarray(p, float))
    return q if q.is_valid else q.buffer(0)


def polygon_nms(polys: list, scores: list[float], iou_thr: float = 0.5, iomin_thr: float = 0.8) -> list[int]:
    """Indices to keep, highest score first. A polygon is dropped when it overlaps an already-kept one by
    IoU >= ``iou_thr`` (duplicate) or when >= ``iomin_thr`` of the SMALLER polygon lies inside it (fragment).
    Set a threshold above 1 to disable that rule."""
    shp = [_poly(p) for p in polys]
    bounds = np.array([s.bounds for s in shp]) if shp else np.zeros((0, 4))
    kept: list[int] = []
    for i in np.argsort(-np.asarray(scores, float), kind="stable"):
        drop = False
        for j in kept:
            a, b = bounds[i], bounds[j]
            if a[0] >= b[2] or b[0] >= a[2] or a[1] >= b[3] or b[1] >= a[3]:  # bbox disjoint
                continue
            inter = shp[i].intersection(shp[j]).area
            if inter <= 0:
                continue
            smaller = min(shp[i].area, shp[j].area)
            if inter / (shp[i].area + shp[j].area - inter) >= iou_thr or (smaller > 0 and inter / smaller >= iomin_thr):
                drop = True
                break
        if not drop:
            kept.append(int(i))
    return sorted(kept)
