"""Maps YOLO detection text exports onto fixed competition IR polygons.

Usage:
    python scripts/analysis/map_external_boxes.py --help

Inputs are normalized YOLO boxes with saved confidence. Output preserves the
submission's object indexes and reports per-class maximum confidence. It does
not use test annotations or change the panel geometry.
"""

import argparse
import json
import pathlib
from typing import Any


def contains(points: list[list[float]], x_coord: float, y_coord: float) -> bool:
    """Returns whether a point lies inside or on a polygon boundary."""
    inside = False
    previous = points[-1]
    for current in points:
        cross = (
            (x_coord - previous[0]) * (current[1] - previous[1])
            - (y_coord - previous[1]) * (current[0] - previous[0])
        )
        if abs(cross) < 1e-7:
            if (
                min(previous[0], current[0]) <= x_coord
                <= max(previous[0], current[0])
                and min(previous[1], current[1]) <= y_coord
                <= max(previous[1], current[1])
            ):
                return True
        if (current[1] > y_coord) != (previous[1] > y_coord):
            boundary = previous[0] + (
                (y_coord - previous[1])
                * (current[0] - previous[0])
                / (current[1] - previous[1])
            )
            if x_coord < boundary:
                inside = not inside
        previous = current
    return inside


def map_boxes(
    panels: dict[str, Any],
    detections: pathlib.Path,
    dimensions: tuple[int, int],
) -> list[dict[str, Any]]:
    """Returns per-panel class scores from detection centers.

    Args:
        panels: Competition submission used only for IR panel geometry.
        detections: YOLO save_txt export directory, with save_conf enabled.
        dimensions: Original image width and height in pixels.

    Returns:
        Panel records with key, object index, and class confidences.

    Raises:
        ValueError: Detection rows lack confidence or contain invalid values.
    """
    if min(dimensions) <= 0:
        raise ValueError(f"Invalid dimensions {dimensions!r}")
    records = []
    for key, objects in panels.items():
        if "/IR/" not in key:
            continue
        scores: list[dict[str, float]] = [{} for _ in objects]
        label = detections / (pathlib.Path(key).stem + ".txt")
        lines = label.read_text().splitlines() if label.is_file() else []
        for line in lines:
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f"Expected class, box, confidence: {line!r}")
            category = str(int(fields[0]))
            values = [float(value) for value in fields[1:]]
            if not all(0 <= value <= 1 for value in values):
                raise ValueError(f"Invalid normalized detection {line!r}")
            for index, panel in enumerate(objects):
                if panel["label"] not in ("solar_panel", "hotspot"):
                    continue
                if contains(
                    panel["points"],
                    values[0] * dimensions[0],
                    values[1] * dimensions[1],
                ):
                    scores[index][category] = max(
                        scores[index].get(category, 0),
                        values[4],
                    )
        for index, panel in enumerate(objects):
            if panel["label"] in ("solar_panel", "hotspot"):
                records.append(
                    {"key": key, "obj": index, "scores": scores[index]},
                )
    return records


def main() -> None:
    """Reads detections and saves panel scores without relabeling objects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=pathlib.Path, required=True)
    parser.add_argument("--detections", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=512)
    arguments = parser.parse_args()
    if not arguments.detections.is_dir():
        raise ValueError(
            f"Missing detections directory {arguments.detections!r}",
        )
    panels = json.loads(arguments.panels.read_text(encoding="utf-8"))
    records = map_boxes(
        panels,
        arguments.detections,
        (arguments.width, arguments.height),
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(records), encoding="utf-8")
    print(f"Saved {len(records)} panel scores to {arguments.out}")


if __name__ == "__main__":
    main()
