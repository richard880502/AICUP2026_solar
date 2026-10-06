"""DEVELOPMENT PROXY - not the official score.

Built from what ``make_submission.py`` states: no confidence field, every submitted
object counts in the Precision denominator, 2-point polygons expand to a diagonal
rectangle. The IoU threshold, matching rule, and how Precision/Recall/text are combined
into the leaderboard score are NOT known yet, so this reports plain per-class
precision / recall / F1 at a fixed polygon-IoU threshold. Use it to compare models and
polygon settings against each other, and replace it with ``official_metric`` once the
real rules are known.

Predictions / ground truth are dicts ``{key: [{"label": str, "points": [[x, y], ...]}, ...]}``
(the submission format), so the same code scores a submission file and a prediction run.
"""
from __future__ import annotations

from collections import defaultdict

from shapely.geometry import Polygon, box


def to_polygon(points) -> Polygon:
    if len(points) == 2:  # diagonal rectangle, per the submission spec
        (x0, y0), (x1, y1) = points
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def _iou(a: Polygon, b: Polygon) -> float:
    if not a.intersects(b):
        return 0.0
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def match_count(preds: list[Polygon], gts: list[Polygon], iou_thr: float) -> int:
    """One-to-one greedy matching by descending IoU; returns the number of true positives."""
    pairs = sorted(
        ((_iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True
    )
    used_p, used_g, tp = set(), set(), 0
    for iou, i, j in pairs:
        if iou < iou_thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i), used_g.add(j)
        tp += 1
    return tp


def score(pred: dict, gt: dict, iou_thr: float = 0.5, classes: tuple[str, ...] | None = None) -> dict:
    """Per-class and macro precision/recall/F1 over the images present in ``gt``."""
    tp, n_pred, n_gt = defaultdict(int), defaultdict(int), defaultdict(int)
    for key, gt_objs in gt.items():
        by_cls_g, by_cls_p = defaultdict(list), defaultdict(list)
        for o in gt_objs:
            by_cls_g[o["label"]].append(to_polygon(o["points"]))
        for o in pred.get(key, []):
            by_cls_p[o["label"]].append(to_polygon(o["points"]))
        for c in set(by_cls_g) | set(by_cls_p):
            tp[c] += match_count(by_cls_p[c], by_cls_g[c], iou_thr)
            n_pred[c] += len(by_cls_p[c])
            n_gt[c] += len(by_cls_g[c])

    out: dict = {"iou_thr": iou_thr, "per_class": {}}
    cs = classes or tuple(sorted(set(n_gt) | set(n_pred)))
    for c in cs:
        p = tp[c] / n_pred[c] if n_pred[c] else 0.0
        r = tp[c] / n_gt[c] if n_gt[c] else 0.0
        out["per_class"][c] = {
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp[c], "n_pred": n_pred[c], "n_gt": n_gt[c],
        }
    out["macro_f1"] = sum(v["f1"] for v in out["per_class"].values()) / max(len(cs), 1)
    return out
