"""Extracts every unique test panel using the same frozen crop geometry.

Example:
    python -m scripts.analysis.extract_test_panel_crops --help

Geometry comes from the existing prediction reference, never test labels.
All original unique panels are processed without score-based shortlisting.
Unknown labels stay null. This only extracts evidence, not submission text.
"""

import argparse
import collections
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import torch

from pvdefect import cli
from scripts.analysis import extract_official_panel_crops
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import prepare_panel_crop_probe
from scripts.pipeline import train_anythermal_detector


def initial_rows(source: Any) -> list[Any]:
    """Keeps original representatives and duplicate members with null labels."""
    return [{
        **extract_official_panel_crops.empty_row({**row, "label": None}),
        "members": row["members"],
    } for row in source["panel_scores"]]


def panel_scenes(rows: list[Any]) -> Any:
    """Loads each test scene once.

    Yields:
        Original image identity, panel cache indices and RGB pixels.
    """
    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["image"]].append(index)
    for image_id, indices in grouped.items():
        path = pathlib.Path("data/raw/9_30_test_set") / image_id
        with PIL.Image.open(path) as opened:
            pixels = np.asarray(opened.convert("RGB"))
        yield image_id, indices, pixels


def extract(options: Any, source: Any, baseline: Any) -> list[Any]:
    """Processes all panels while retaining invalid crop records."""
    rows = initial_rows(source)
    model, _ = train_anythermal_detector.load_detector(
        options.weights, options.device,
    )
    batch = []
    for image_id, indices, pixels in panel_scenes(rows):
        for index in indices:
            row = rows[index]
            obj = baseline[image_id][row["object"]]
            if obj["label"] not in ("solar_panel", "hotspot"):
                raise ValueError("Reference representative is not a panel")
            try:
                quad = prepare_panel_crop_probe.polygon_quad(
                    np.asarray(obj["points"], dtype=float),
                )
            except ValueError as error:
                row["crop_error"] = str(error)
                continue
            batch.append((index, prepare_panel_crop_probe.crop_view(
                pixels, quad, 1.0,
            )))
            if len(batch) == options.batch:
                extract_official_panel_crops.finish_batch(
                    model, batch, rows, options,
                )
                batch = []
        print("TEST_CROP_SCENE", image_id, max(indices) + 1, flush=True)
    if batch:
        extract_official_panel_crops.finish_batch(model, batch, rows, options)
    return rows


def run(options: Any) -> None:
    """Pins native detector/cache identity before processing test images."""
    read = hotspot_improvement_common.read
    source = read(options.audit)
    weights_sha256 = hotspot_improvement_common.digest(options.weights)
    if source["detector_sha256"] != weights_sha256:
        raise ValueError("Test field cache and crop detector weights differ")
    baseline = read(options.geometry)
    options.output.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(options.output / "protocol.json", {
        **extract_official_panel_crops.crop_protocol(
            options.weights, options.batch,
        ),
        "geometry_sha256": hotspot_improvement_common.digest(options.geometry),
        "audit_sha256": hotspot_improvement_common.digest(options.audit),
        "weights_sha256": weights_sha256,
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "test_labels_used": False,
        "score_shortlisting": False,
    })
    rows = extract(options, source, baseline)
    hotspot_improvement_common.write(options.output / "test_features.json", {
        "weights_sha256": weights_sha256,
        "rows": rows,
    })
    hotspot_improvement_common.write(options.output / "complete.json", {
        "panels": len(rows),
        "invalid_crop_panels": sum(not row["crop_valid"] for row in rows),
        "scope": "Test crop evidence only; no fitted model or cause text",
    })
    print("TEST_CROP_FEATURES_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Requires a frozen detector, geometry reference and native test audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, (
        "--weights", "--audit", "--geometry", "--output",
    ))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    if arguments.batch < 1:
        raise ValueError("Test crop batch must be positive")
    torch.set_num_threads(3)
    run(arguments)


if __name__ == "__main__":
    main()
