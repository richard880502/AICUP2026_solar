"""Repairs invalid hotspot contours from matched original segmentation masks.

Example:
    python -m scripts.analysis.repair_submission_from_masks --help

The scored source remains immutable. Multiple-component masks require at
least 0.8 reference raster IoU and 95% main-component area before replacing
a contour. Uncertain matches remain unchanged and are reported explicitly.
"""

import argparse
import copy
import hashlib
import json
import pathlib
from typing import Any

import cv2
import numpy as np
import shapely
import shapely.geometry
import torch
import ultralytics

from pvdefect.inference import geometry_rules
from scripts.analysis import audit_submission_polygons


def mask_match(result: Any, points: Any) -> tuple[int, float]:
    """Matches submitted geometry to raw masks using raster overlap."""
    masks = result.masks.data.cpu().numpy() > 0.5
    target = np.zeros(masks.shape[1:], dtype=np.uint8)
    cv2.fillPoly(target, [np.rint(points).astype(np.int32)], 1)
    intersection = (masks & target.astype(bool)).sum(axis=(1, 2))
    union = (masks | target.astype(bool)).sum(axis=(1, 2))
    overlaps = intersection / np.maximum(union, 1)
    selected = int(overlaps.argmax())
    return selected, float(overlaps[selected])


def mask_repair(
    model: Any,
    path: pathlib.Path,
    points: Any,
    rules: geometry_rules.GeometryRules,
) -> dict[str, Any]:
    """Proposes only a dominant raw mask component with a strong match."""
    result = model.predict(
        str(path),
        device="cpu",
        imgsz=640,
        conf=0.1,
        retina_masks=True,
        verbose=False,
    )[0]
    if result.masks is None:
        return {"repair_points": None, "status": "no_masks"}
    index, overlap = mask_match(result, points)
    mask = result.masks.data[index].cpu().numpy() > 0.5
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    areas = [float(cv2.contourArea(contour)) for contour in contours]
    fraction = areas[0] / max(sum(areas), 1)
    simplified = cv2.approxPolyDP(
        contours[0],
        cv2.arcLength(contours[0], True) * rules.simplify_ratio,
        True,
    ).reshape(-1, 2)
    polygon = shapely.geometry.Polygon(simplified)
    accepted = (
        overlap >= rules.reference_iou
        and fraction >= rules.main_component_fraction
        and polygon.is_valid
    )
    return {
        "repair_points": simplified.tolist() if accepted else None,
        "status": "dominant_mask_contour" if accepted else "uncertain_mask",
        "reference_raster_iou": overlap,
        "component_areas": areas,
        "main_component_fraction": fraction,
        "matched_class": model.names[int(result.boxes.cls[index])],
        "mask_confidence": float(result.boxes.conf[index]),
    }


def repair(arguments: argparse.Namespace) -> None:
    """Writes a separate geometry-only candidate with exact change records."""
    source_bytes = arguments.source.read_bytes()
    source = json.loads(source_bytes)
    candidate = copy.deepcopy(source)
    arguments.output.mkdir(parents=True, exist_ok=False)
    rules = geometry_rules.load_rules(arguments.rules)
    torch.set_num_threads(3)
    model = ultralytics.YOLO(str(arguments.weights))
    records = []
    for image, objects in source.items():
        if "/IR/" not in image:
            continue
        for index, item in enumerate(objects):
            polygon = shapely.geometry.Polygon(item["points"])
            if item["label"] != "hotspot" or polygon.is_valid:
                continue
            fixed = geometry_rules.remove_dangling_lines(polygon)
            if fixed is not None:
                proposal = {
                    "repair_points": list(fixed.exterior.coords)[:-1],
                    "status": "dangling_line_removed",
                }
            else:
                proposal = mask_repair(
                    model,
                    arguments.images / image,
                    item["points"],
                    rules,
                )
            if proposal["repair_points"] is not None:
                candidate[image][index]["points"] = proposal["repair_points"]
            record = {
                "image": image,
                "object": index,
                "points": item["points"],
                **proposal,
            }
            records.append(record)
            audit_submission_polygons.preview(
                arguments.images / image,
                record,
                arguments.output / f"{pathlib.Path(image).stem}_{index}.png",
            )
            print(image, index, proposal["status"], flush=True)
    audit_submission_polygons.write_json(
        arguments.output / "candidate.json",
        candidate,
    )
    audit_submission_polygons.write_json(arguments.output / "manifest.json", {
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "weights_sha256": hashlib.sha256(
            arguments.weights.read_bytes(),
        ).hexdigest(),
        "source_code_sha256": hashlib.sha256(
            pathlib.Path(__file__).read_bytes(),
        ).hexdigest(),
        "rules_sha256": hashlib.sha256(
            arguments.rules.read_bytes(),
        ).hexdigest(),
        "rules_version": rules.version,
        "records": records,
        "scope": "geometry only; no selection, reason or EO changes",
        "unresolved": sum(row["repair_points"] is None for row in records),
        "official_score": None,
    })


def main() -> None:
    """Requires explicit artifact roots and never overwrites a scored file."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "images", "output"):
        parser.add_argument("--" + name, type=pathlib.Path, required=True)
    parser.add_argument(
        "--rules",
        type=pathlib.Path,
        default=pathlib.Path("configs/geometry_rules_v1.json"),
    )
    repair(parser.parse_args())


if __name__ == "__main__":
    main()
