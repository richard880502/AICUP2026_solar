"""Re-draws test IR panel and hotspot outlines with a lighter simplification.

Usage:
    python -m scripts.analysis.ir_shape_redraw --base BASE.json \
        --output OUT.json [--epsilon 0.001] [--device 0]

The IR geometry of every submission since #25 comes from the #25 IR YOLO
(IR_f1_640_transplantv6a_flipud/weights/best.pt) on the palette-inverted
test images (data/processed/test_ir_gray), with panel confidence 0.5,
hotspot confidence 0.1, polygon NMS 0.5/0.8 and simplify epsilon 0.02.
Each IR polygon of the base is matched to the same detection re-simplified
at 0.02 (IoU > 0.999) and replaced by that detection's outline at the given
epsilon, capped at 100 vertices. Hotspot twins share their panel polygon,
so they change together. Unmatched polygons, EO objects, labels, reasons
and object order are copied unchanged.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import numpy as np

from scripts.analysis.eo_crack_cv import nms_contours, predict_one, to_polygon
from scripts.analysis.eo_shape_test import capped

WEIGHTS = pathlib.Path(
    "outputs/checkpoints/IR_f1_640_transplantv6a_flipud/weights/best.pt",
)
TEST_GRAY = pathlib.Path("data/processed/test_ir_gray")
THRESHOLDS = {"solar_panel": 0.5, "hotspot": 0.1}


def rounded_outline(points: np.ndarray, epsilon: float) -> list[Any]:
    """Outline capped at 100 vertices, rounded to one decimal."""
    rounded: list[Any] = np.round(
        capped(points, epsilon).astype(float), 1).tolist()
    return rounded


def raw_detections(result: Any, names: dict[int, str]) -> list[np.ndarray]:
    """Kept mask contours after the submission's cut and polygon NMS."""
    kept: list[np.ndarray] = []
    for polys in nms_contours(result, names, THRESHOLDS).values():
        kept.extend(polys)
    return kept


def redraw_map(objects: list[Any], raw: list[np.ndarray],
               epsilon: float) -> dict[str, list[Any]]:
    """Maps each base polygon to its detection's new outline."""
    # pylint: disable=import-outside-toplevel
    from pvdefect.inference.polygon import simplify
    references = [(to_polygon(np.round(simplify(points, 0.02), 1)), points)
                  for points in raw]
    mapping = {}
    for item in objects:
        key = json.dumps(item["points"])
        if key in mapping:
            continue
        shape = to_polygon(item["points"])
        best, source = 0.0, None
        for reference, points in references:
            if not shape.intersects(reference):
                continue
            iou = (shape.intersection(reference).area
                   / shape.union(reference).area)
            if iou > best:
                best, source = iou, points
        if best > 0.999 and source is not None:
            mapping[key] = rounded_outline(source, epsilon)
    return mapping


def main() -> None:
    """Writes the re-drawn submission and prints match statistics."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--epsilon", type=float, default=0.001)
    parser.add_argument("--device", default="0")
    options = parser.parse_args()
    if options.output.exists():
        raise SystemExit(f"refusing to overwrite {options.output}")
    base = json.loads(options.base.read_text(encoding="utf-8"))
    model = YOLO(str(WEIGHTS))
    output: dict[str, Any] = {}
    stats: collections.Counter[str] = collections.Counter()
    for key, objects in base.items():
        if "/IR/" not in key:
            output[key] = objects
            continue
        result = predict_one(model, str(TEST_GRAY / key), imgsz=640,
                             conf=0.01, retina_masks=True, verbose=False,
                             device=options.device)
        mapping = redraw_map(objects, raw_detections(result, model.names),
                             options.epsilon)
        unique = {json.dumps(item["points"]) for item in objects}
        stats["redrawn_polygons"] += len(mapping)
        stats["kept_polygons"] += len(unique) - len(mapping)
        output[key] = [
            {**item, "points": mapping.get(json.dumps(item["points"]),
                                           item["points"])}
            for item in objects
        ]
    options.output.write_text(json.dumps(output, ensure_ascii=False),
                              encoding="utf-8")
    print(json.dumps(dict(stats)))


if __name__ == "__main__":
    main()
