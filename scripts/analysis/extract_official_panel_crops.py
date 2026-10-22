"""Extracts fixed-scale panel evidence and fits the original nine-feature LR.

Example:
    python -m scripts.analysis.extract_official_panel_crops --help

Every official panel keeps its original image/object/label and scene fold.
The detector is frozen. Invalid crop geometry yields zero evidence plus an
explicit error record, rather than silently removing labels. Test is unused.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import torch

from pvdefect import cli
from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import evaluate_manual_local_hotspots
from scripts.analysis import evaluate_panel_crop_probe
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import prepare_panel_crop_probe
from scripts.pipeline import train_anythermal_detector


def crop_protocol(weights: pathlib.Path, batch: int) -> dict[str, Any]:
    """Shares exact geometry and checkpoint metadata across fit/test crops."""
    return {
        "checkpoint_args_sha256": hotspot_improvement_common.digest(
            weights.parent / "args.json",
        ),
        "batch": batch,
        "crop_size": prepare_panel_crop_probe.CROP_SIZE,
        "inner_bounds": prepare_panel_crop_probe.INNER_BOUNDS,
        "quad_policy": "convex4 or minimum-area rectangle; invalid zero",
        "geometry_source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(prepare_panel_crop_probe.__file__),
        ),
        "statistics_source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
    }


def empty_row(row: Any) -> dict[str, Any]:
    """Replaces all native detector statistics without removing panel labels."""
    return {
        "image": row["image"],
        "object": row["object"],
        "label": row["label"],
        **anythermal_official_transfer.summarize_detections(
            np.array([], dtype=float),
            np.array([], dtype=float),
            1.0,
        ),
        "crop_valid": False,
    }


def prediction_stats(prediction: Any) -> dict[str, float]:
    """Summarizes local boxes relative to the fixed inner panel rectangle."""
    left, top, right, bottom = prepare_panel_crop_probe.INNER_BOUNDS
    keep = evaluate_panel_crop_probe.inside_panel(
        prediction["boxes"], list(prepare_panel_crop_probe.INNER_BOUNDS),
    )
    boxes = prediction["boxes"][keep].cpu().numpy()
    scores = prediction["scores"][keep].cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return anythermal_official_transfer.summarize_detections(
        scores,
        areas,
        (right - left) * (bottom - top),
    )


def finish_batch(model: Any, batch: Any, rows: Any, options: Any) -> None:
    """Writes raw predictions and panel-relative statistics for a batch."""
    images = [torch.from_numpy(pixels.copy()).permute(
        2,
        0,
        1,
    ).float() / 255 for _, pixels in batch]
    with torch.inference_mode():
        predictions = model([image.to(options.device) for image in images])
    path = options.output / "predictions.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for (index, _), prediction in zip(batch, predictions):
            rows[index].update(prediction_stats(prediction))
            rows[index]["crop_valid"] = True
            handle.write(json.dumps({
                "row": index,
                "image": rows[index]["image"],
                "object": rows[index]["object"],
                "boxes": prediction["boxes"].cpu().tolist(),
                "scores": prediction["scores"].cpu().tolist(),
            }) + "\n")


def scene_inputs(source: Any) -> Any:
    """Loads one source scene at a time.

    Yields:
        Original annotation, cache row indices and RGB pixels for each scene.
    """
    samples = {sample.sample_id: sample for sample in labelme.load_train(
        "data/raw/9_16_train_set/train", "IR",
    )}
    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(source["rows"]):
        grouped[row["image"]].append(index)
    for image_id, indices in grouped.items():
        sample = samples[image_id]
        with PIL.Image.open(sample.image_path) as opened:
            pixels = np.asarray(opened.convert("RGB"))
        yield sample, indices, pixels


def extract(options: Any, source: Any) -> list[Any]:
    """Loads each scene once and batches identically sized panel crops."""
    rows = [empty_row(row) for row in source["rows"]]
    model, _ = train_anythermal_detector.load_detector(
        options.weights, options.device,
    )
    batch = []
    for sample, indices, pixels in scene_inputs(source):
        for index in indices:
            shape = sample.shapes[rows[index]["object"]]
            if int(shape.label == "hotspot") != rows[index]["label"]:
                raise ValueError("Original label differs from native cache")
            try:
                quad = prepare_panel_crop_probe.polygon_quad(shape.points)
            except ValueError as error:
                rows[index]["crop_error"] = str(error)
                continue
            batch.append((index, prepare_panel_crop_probe.crop_view(
                pixels, quad, 1.0,
            )))
            if len(batch) == options.batch:
                finish_batch(model, batch, rows, options)
                batch = []
        print("OFFICIAL_CROP_SCENE", sample.sample_id, max(indices) + 1,
              flush=True)
    if batch:
        finish_batch(model, batch, rows, options)
    return rows


def run(options: Any) -> None:
    """Pins native identities and fits the historical classifier recipe."""
    source = hotspot_improvement_common.read(options.native)
    if source["weights_sha256"] != hotspot_improvement_common.digest(
        options.weights,
    ):
        raise ValueError("Native reference and fixed crop weights differ")
    options.output.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(options.output / "protocol.json", {
        **crop_protocol(options.weights, options.batch),
        "native_sha256": hotspot_improvement_common.digest(options.native),
        "weights_sha256": source["weights_sha256"],
        "device": options.device,
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "test_used": False,
        "fit_detector": False,
    })
    rows = extract(options, source)
    path = options.output / "official_features.json"
    hotspot_improvement_common.write(path, {
        "weights": str(options.weights.resolve()),
        "weights_sha256": source["weights_sha256"],
        "panel_crops": True,
        "rows": rows,
    })
    _, report = evaluate_manual_local_hotspots.fit_judge(options.output, path)
    hotspot_improvement_common.write(options.output / "complete.json", {
        "panels": len(rows),
        "invalid_crop_panels": sum(not row["crop_valid"] for row in rows),
        "training_oof": report["training_oof"],
        "validation": report["validation"],
        "scope": "Historical development; frozen detector, classifier-only OOF",
    })
    print("OFFICIAL_CROP_JUDGE_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Requires an explicit frozen detector and its native official cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(
        parser,
        ("--weights", "--native", "--output"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    options = parser.parse_args()
    if options.batch < 1:
        raise ValueError("Crop inference batch must be positive")
    torch.set_num_threads(3)
    run(options)


if __name__ == "__main__":
    main()
