"""Combines hotspot detections while preserving submission structure.

Use :func:`union_hotspots` to supplement a trusted submission with spatially
new hotspot polygons.  Use :func:`replace_hotspots` for a controlled model
comparison that leaves panels, cracks, and their text unchanged.
"""

import copy
from typing import Any

from shapely import geometry  # type: ignore[import-untyped]


JsonObject = dict[str, Any]
Submission = dict[str, list[JsonObject]]


def _polygon(item: JsonObject) -> geometry.Polygon:
    """Builds a valid polygon from one submission object."""
    return geometry.Polygon(item["points"]).buffer(0)


def _iou(left: geometry.Polygon, right: geometry.Polygon) -> float:
    """Returns polygon intersection over union."""
    union_area = left.union(right).area
    if union_area == 0:
        return 0.0
    return float(left.intersection(right).area / union_area)


def _validate_keys(left: Submission, right: Submission) -> None:
    """Checks that two submissions describe the same image set."""
    if set(left) == set(right):
        return
    missing = sorted(set(left).symmetric_difference(right))
    raise ValueError(
        "Submission image keys differ; first mismatches: "
        f"{missing[:3]!r}"
    )


def union_hotspots(
    base: Submission,
    addition: Submission,
    iou_threshold: float,
) -> tuple[Submission, int]:
    """Adds hotspot polygons that do not duplicate a base prediction.

    Args:
        base: Submission whose objects and key order are preserved.
        addition: Submission supplying additional hotspot polygons.
        iou_threshold: IoU at which two hotspot polygons are duplicates.

    Returns:
        The merged submission and the number of added hotspots.

    Raises:
        ValueError: If the submissions contain different image keys.
    """
    _validate_keys(base, addition)
    merged = copy.deepcopy(base)
    added_count = 0
    for image_key, addition_objects in addition.items():
        base_hotspots = [
            _polygon(item)
            for item in merged[image_key]
            if item["label"] == "hotspot"
        ]
        for item in addition_objects:
            if item["label"] != "hotspot":
                continue
            candidate = _polygon(item)
            if any(
                _iou(candidate, existing) >= iou_threshold
                for existing in base_hotspots
            ):
                continue
            merged[image_key].append(copy.deepcopy(item))
            base_hotspots.append(candidate)
            added_count += 1
    return merged, added_count


def replace_hotspots(
    base: Submission,
    replacement: Submission,
) -> tuple[Submission, int]:
    """Replaces base hotspots while preserving every other base object.

    Args:
        base: Submission supplying all non-hotspot objects and key order.
        replacement: Submission supplying the new hotspot polygons.

    Returns:
        The merged submission and the number of replacement hotspots.

    Raises:
        ValueError: If the submissions contain different image keys.
    """
    _validate_keys(base, replacement)
    merged: Submission = {}
    replacement_count = 0
    for image_key, base_objects in base.items():
        non_hotspots = [
            copy.deepcopy(item)
            for item in base_objects
            if item["label"] != "hotspot"
        ]
        hotspots = [
            copy.deepcopy(item)
            for item in replacement[image_key]
            if item["label"] == "hotspot"
        ]
        merged[image_key] = non_hotspots + hotspots
        replacement_count += len(hotspots)
    return merged, replacement_count
