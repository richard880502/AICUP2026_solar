"""Audits submission contours and previews conservative geometry repairs.

Usage:
    python -m scripts.analysis.audit_submission_polygons --help

Only zero-area dangling lines are removed automatically. Multiple polygon
components remain unchanged and are flagged for image-based review.
"""

import argparse
import copy
import hashlib
import json
import pathlib
from typing import Any

import PIL.Image
import PIL.ImageDraw
import shapely
import shapely.geometry
import shapely.validation

from pvdefect.inference import geometry_rules


def write_json(path: pathlib.Path, value: Any) -> None:
    """Writes an inspectable local artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def single_polygon(geometry: Any) -> Any:
    """Returns a unique polygon, excluding zero-area line components."""
    return geometry_rules.single_polygon(geometry)


def preview(
    image_path: pathlib.Path,
    record: dict[str, Any],
    destination: pathlib.Path,
) -> None:
    """Draws the unchanged contour and a labelled repair proposal."""
    with PIL.Image.open(image_path) as opened:
        image = opened.convert("RGB")
    canvas = PIL.Image.new("RGB", (image.width * 2, image.height + 40))
    for column, name in enumerate(("original", "proposal")):
        canvas.paste(image, (column * image.width, 40))
        drawing = PIL.ImageDraw.Draw(canvas)
        drawing.text(
            (column * image.width + 5, 8),
            f"{image_path.stem} object {record['object']} | {name}",
            fill="white",
        )
        points = record["points"]
        if column and record["repair_points"] is not None:
            points = record["repair_points"]
        contour = []
        for horizontal, vertical in points:
            contour.append((horizontal + column * image.width, vertical + 40))
        drawing.line(contour + contour[:1], fill="red", width=2)
        if column and record["repair_points"] is None:
            drawing.text(
                (column * image.width + 5, 25),
                "UNRESOLVED: original retained",
                fill="yellow",
            )
    canvas.save(destination)


def audit(arguments: argparse.Namespace) -> None:
    """Exports a separate candidate without changing the scored source."""
    source_bytes = arguments.source.read_bytes()
    source = json.loads(source_bytes)
    candidate = copy.deepcopy(source)
    arguments.output.mkdir(parents=True, exist_ok=True)
    records = []
    counts: dict[str, int] = {}
    for image, objects in source.items():
        for index, item in enumerate(objects):
            polygon = shapely.geometry.Polygon(item["points"])
            if polygon.is_valid:
                continue
            category = image.split("/")[1] + "/" + item["label"]
            counts[category] = counts.get(category, 0) + 1
            if "/IR/" not in image or item["label"] != "hotspot":
                continue
            repaired = single_polygon(shapely.make_valid(polygon))
            points = None
            if repaired is not None and repaired.is_valid:
                # A single polygon may still contain holes; preserve those
                # cases for review because the submission has one contour.
                if not repaired.interiors:
                    points = list(repaired.exterior.coords)[:-1]
                    candidate[image][index]["points"] = points
            record = {
                "image": image,
                "object": index,
                "points": item["points"],
                "reason": shapely.validation.explain_validity(polygon),
                "repair_points": points,
                "status": "line_removed" if points else "unresolved",
            }
            records.append(record)
            preview(
                arguments.images / image,
                record,
                arguments.output / f"{pathlib.Path(image).stem}_{index}.png",
            )
    write_json(arguments.output / "candidate_partial_repair.json", candidate)
    write_json(arguments.output / "audit.json", {
        "source": str(arguments.source.resolve()),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "invalid_counts": counts,
        "records": records,
        "status": "partial_repair_for_review_not_promoted",
    })
    print(json.dumps(counts))
    print(f"Reviewed {len(records)} invalid hotspot contours")


def main() -> None:
    """Parses explicit source and image roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--images", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
