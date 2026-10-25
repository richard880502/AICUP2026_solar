"""Re-draws test EO panel and crack polygons with a lighter simplification.

Usage:
    python -m scripts.analysis.eo_shape_test --weights W --base BASE.json \
        --epsilon 0.002 --output OUT.json [--check]

The submitted EO polygons are YOLO mask contours simplified with epsilon
0.02. Out-of-fold scene-grouped checks show a lighter epsilon fits the
module outline better. Detection, confidence cuts (0.5) and polygon NMS
(0.5/0.8) are unchanged, so the same objects are kept; only their outlines
change. Polygons are capped at 100 vertices. Crack reasons are carried over
from the base crack with the largest overlap. IR objects are copied
unchanged. With --check (use --epsilon 0.02), each EO image must yield the
same multiset of labels and polygons as the base.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import numpy as np

from scripts.analysis.eo_crack_cv import nms_contours, predict_one

TEST = pathlib.Path("data/raw/9_30_test_set")


def capped(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Simplifies with epsilon, raising it until at most 100 vertices."""
    # pylint: disable=import-outside-toplevel
    from pvdefect.inference.polygon import simplify
    shape = simplify(points, epsilon)
    current = epsilon
    while len(shape) > 100:
        current *= 1.5
        shape = simplify(points, current)
    return np.asarray(shape)


def eo_objects(result: Any, names: dict[int, str], epsilon: float) -> list:
    """Submission post-processing with a configurable epsilon."""
    objects = []
    kept = nms_contours(result, names, {"solar_panel": 0.5, "crack": 0.5})
    for label, polys in kept.items():
        for points in polys:
            item = {"label": label, "points": np.round(
                capped(points, epsilon).astype(float), 1).tolist()}
            if label != "solar_panel":
                item["reason"] = ""
            objects.append(item)
    return objects


def carry_reasons(new: list[Any], old: list[Any], modal: str) -> None:
    """Gives each new crack the reason of its most overlapping base crack."""
    # pylint: disable=import-outside-toplevel
    from scripts.analysis.eo_crack_cv import to_polygon
    old_cracks = [(to_polygon(o["points"]), o["reason"])
                  for o in old if o["label"] == "crack"]
    for item in new:
        if item["label"] == "solar_panel":
            item.pop("reason", None)
            continue
        shape = to_polygon(item["points"])
        overlaps = [(shape.intersection(p).area, r) for p, r in old_cracks]
        best = max(overlaps, default=(0.0, modal))
        item["reason"] = best[1] if best[0] > 0 else modal


def canonical(objects: list[Any]) -> list[str]:
    """Order-free label/polygon identities of one image."""
    return sorted(json.dumps([o["label"], o["points"]]) for o in objects)


def main() -> None:
    """Writes the re-drawn submission or checks reproduction."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    base = json.loads(options.base.read_text(encoding="utf-8"))
    modal = collections.Counter(
        o["reason"] for k, v in base.items() if "/EO/" in k
        for o in v if o["label"] == "crack").most_common(1)[0][0]
    model = YOLO(options.weights)
    output: dict[str, Any] = {}
    stats: collections.Counter[str] = collections.Counter()
    for key, objects in base.items():
        if "/EO/" not in key:
            output[key] = objects
            continue
        result = predict_one(model, str(TEST / key), imgsz=960, conf=0.01,
                             retina_masks=True, verbose=False,
                             device=options.device)
        new = eo_objects(result, model.names, options.epsilon)
        carry_reasons(new, objects, modal)
        stats["base_objects"] += len(objects)
        stats["new_objects"] += len(new)
        if options.check and canonical(new) != canonical(objects):
            stats["mismatched_images"] += 1
        output[key] = new
    print(json.dumps(dict(stats)))
    if options.output is not None:
        if options.output.exists():
            raise SystemExit(f"refusing to overwrite {options.output}")
        options.output.write_text(json.dumps(output, ensure_ascii=False),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
