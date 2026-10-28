"""Compares field and crop detections over identical selected source panels.

Example:
    python -m scripts.analysis.compare_panel_crop_probe --help

Field boxes contribute only when centered inside the very same source quad.
Crop boxes use the predeclared inner rectangle. Calibration GT quads provide
geometry, so these diagnostic results are not production test accuracy.
"""

import argparse
import json
import pathlib
from typing import Any

import cv2
import numpy as np
import PIL.Image
import torch

from pvdefect import cli
from scripts.analysis import evaluate_panel_crop_probe
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


def read_lines(path: pathlib.Path) -> list[Any]:
    """Loads a complete per-view prediction cache."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def scaled_quad(record: Any) -> np.ndarray:
    """Keeps the exact source-canvas rounding used by both inference paths."""
    with PIL.Image.open(record["source_image_path"]) as opened:
        width, height = opened.size
    factor = record["source_scale"]
    size = np.array([max(1, round(width * factor)),
                     max(1, round(height * factor))])
    ratio = size / [width, height]
    offset = (np.array([width, height]) - size) // 2
    return (np.array(record["source_quad"]) * ratio + offset).astype(np.float32)


def restricted_field(cached: Any, record: Any) -> dict[str, Any]:
    """Removes field predictions outside the same selected panel."""
    for key, expected in (
        ("background_id", record["background_id"]),
        ("kind", record["kind"]),
        ("domain", record["source"]),
        ("scene", record["scene_group"]),
    ):
        if cached[key] != expected:
            raise ValueError(f"Field and crop source metadata differ: {key!r}")
    boxes = torch.tensor(cached["predicted_boxes"], dtype=torch.float32)
    boxes = boxes.reshape(-1, 4)
    scores = torch.tensor([pair[0] for pair in cached["hits"]])
    centers = ((boxes[:, :2] + boxes[:, 2:]) / 2).numpy()
    quad = scaled_quad(record)
    keep = torch.tensor([
        cv2.pointPolygonTest(quad, tuple(map(float, center)), False) >= 0
        for center in centers
    ], dtype=torch.bool)
    prediction = {"boxes": boxes[keep], "scores": scores[keep]}
    target = {
        "boxes": torch.tensor(
            cached["target_boxes"], dtype=torch.float32,
        ).reshape(-1, 4),
    }
    return {
        **cached,
        "predicted_boxes": prediction["boxes"].tolist(),
        "hits": train_anythermal_detector.match_boxes(prediction, target),
        "pixel_bin": (record.get("placement") or {}).get("pixel_bin"),
    }


def aligned_rows(options: Any) -> tuple[Any, Any]:
    """Requires exactly one field and crop result per prepared view."""
    protocol = hotspot_improvement_common.read(options.protocol)
    field = read_lines(options.field / "predictions.jsonl")
    crops = read_lines(options.crops / "predictions.jsonl")
    mapping = {
        (pathlib.Path(row["image"]).name, row["scale"]): row for row in field
    }
    crop_mapping = {pathlib.Path(row["image"]).name: row for row in crops}
    if len(mapping) != len(field) or len(crop_mapping) != len(crops):
        raise ValueError("Duplicate field or crop view identity")
    if len(field) != len(protocol["records"]) or len(crops) != len(field):
        raise ValueError("Incomplete paired field/crop coverage")
    restricted = []
    aligned = []
    for record in protocol["records"]:
        source = pathlib.Path(record["source_image_path"]).name
        key = (source, record["source_scale"])
        restricted.append(restricted_field(mapping.pop(key), record))
        aligned.append(crop_mapping.pop(pathlib.Path(
            record["identity_path"],
        ).name))
    if mapping or crop_mapping:
        raise ValueError("Unmatched cached field or crop views")
    return restricted, aligned


def run(options: Any) -> None:
    """Saves paired scene diagnostics without fitting a threshold."""
    read = hotspot_improvement_common.read
    field_configuration = read(options.field / "configuration.json")
    crop_configuration = read(options.crops / "configuration.json")
    if field_configuration["weights_sha256"] != (
        crop_configuration["weights_sha256"]
    ):
        raise ValueError("Field and crop detector weights differ")
    if field_configuration.get("min_size_override") or (
        field_configuration.get("max_size_override")
    ):
        raise ValueError("Reference must use native checkpoint geometry")
    field, crops = aligned_rows(options)
    report = {
        "field": evaluate_panel_crop_probe.summarize(field),
        "crops": evaluate_panel_crop_probe.summarize(crops),
        "weights_sha256": field_configuration["weights_sha256"],
        "views": len(field),
        "scope": "Same GT-selected panels; synthetic calibration, no fit",
        "configuration": {
            "field": field_configuration,
            "crops": crop_configuration,
        },
        "protocol_sha256": hotspot_improvement_common.digest(options.protocol),
        "field_predictions_sha256": hotspot_improvement_common.digest(
            options.field / "predictions.jsonl",
        ),
        "crop_predictions_sha256": hotspot_improvement_common.digest(
            options.crops / "predictions.jsonl",
        ),
    }
    if options.output.exists():
        raise FileExistsError(options.output)
    hotspot_improvement_common.write(options.output, report)
    print("PAIRED_CROP_COMPARISON_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Requires complete field and crop caches from the same checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(
        parser,
        ("--protocol", "--field", "--crops", "--output"),
    )
    torch.set_num_threads(1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
