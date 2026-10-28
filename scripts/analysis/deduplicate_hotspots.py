"""Removes near-identical hotspot polygons without adding new predictions.

Usage:
    python scripts/analysis/deduplicate_hotspots.py --help

Greedy polygon IoU suppression applies only to IR hotspots. Surviving points,
normal panels, EO objects, and reasons remain unchanged. No count backfill is
performed, so output hotspot counts describe distinct polygon predictions.
"""

import argparse
import copy
import json
from typing import Any

from shapely import geometry

from pvdefect import cli


def hotspot_groups(
    objects: list[dict[str, Any]],
    threshold: float,
) -> dict[int, list[int]]:
    """Groups near-identical hotspots under their first representative."""
    if not 0 < threshold <= 1:
        raise ValueError(f"Invalid duplicate IoU threshold {threshold!r}")
    kept: dict[int, tuple[geometry.Polygon, Any]] = {}
    groups: dict[int, list[int]] = {}
    for index, obj in enumerate(objects):
        if obj["label"] != "hotspot":
            continue
        polygon = geometry.Polygon(obj["points"])
        # Repair only the overlap calculation, never the submitted points.
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        bounds = polygon.bounds
        if polygon.area <= 0:
            kept[index] = (polygon, bounds)
            groups[index] = [index]
            continue
        duplicate = False
        for representative, (existing, existing_bounds) in kept.items():
            if (
                bounds[0] >= existing_bounds[2]
                or bounds[2] <= existing_bounds[0]
                or bounds[1] >= existing_bounds[3]
                or bounds[3] <= existing_bounds[1]
            ):
                continue
            intersection = polygon.intersection(existing).area
            union = polygon.area + existing.area - intersection
            if union > 0 and intersection / union >= threshold:
                duplicate = True
                groups[representative].append(index)
                break
        if not duplicate:
            kept[index] = (polygon, bounds)
            groups[index] = [index]
    return groups


def keep_hotspots(objects: list[dict[str, Any]], threshold: float) -> set[int]:
    """Returns the first representative of each near-identical hotspot."""
    return set(hotspot_groups(objects, threshold))


def deduplicate(
    submission: dict[str, list[dict[str, Any]]],
    threshold: float = 0.9,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """Copies a submission and removes redundant IR hotspot objects.

    Args:
        submission: Prediction objects keyed by official image path.
        threshold: Minimum polygon IoU defining a duplicate, in (0, 1].

    Returns:
        Cleaned submission and per-image before, after, and removed counts.

    Raises:
        ValueError: The duplicate threshold is invalid.
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"Invalid duplicate IoU threshold {threshold!r}")
    result = copy.deepcopy(submission)
    report = {}
    for key, objects in submission.items():
        if "/IR/" not in key:
            continue
        kept = keep_hotspots(objects, threshold)
        cleaned = []
        before = 0
        for index, obj in enumerate(result[key]):
            if obj["label"] == "hotspot":
                before += 1
                if index not in kept:
                    continue
            cleaned.append(obj)
        result[key] = cleaned
        report[key] = {
            "before": before,
            "after": len(kept),
            "removed": before - len(kept),
        }
    return result, report


def main() -> None:
    """Reads a candidate and writes a separate deduplicated variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(
        parser,
        (
            "--source",
            "--output",
            "--report",
        ),
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.9,
    )
    arguments = parser.parse_args()
    if arguments.source.resolve() == arguments.output.resolve():
        raise ValueError("Source and output must differ to preserve the source")
    result, report = deduplicate(
        json.loads(arguments.source.read_text(encoding="utf-8")),
        arguments.iou,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, ensure_ascii=False),
        encoding="utf-8",
    )
    arguments.report.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(
        {
            "before": sum(row["before"] for row in report.values()),
            "after": sum(row["after"] for row in report.values()),
        },
    )


if __name__ == "__main__":
    main()
