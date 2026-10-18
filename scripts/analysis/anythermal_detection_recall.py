"""Measures proposal and final-box recall on external hotspot validation.

Example:
    python -m scripts.analysis.anythermal_detection_recall --weights PATH

This diagnostic uses the same validation boxes as the thermal detector.
It separates proposal coverage from losses after RoI classification/regression.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import torch
import torchvision.ops

from scripts.pipeline import train_anythermal_detector


def detect_batch(
    model: Any,
    batch: Any,
    device: str,
) -> tuple[Any, ...]:
    """Returns transformed truths, proposals and final detections."""
    images, targets, sources = batch
    device_targets = []
    for target in targets:
        device_targets.append(
            {key: value.to(device) for key, value in target.items()},
        )
    transformed, truths = model.transform(
        [image.to(device) for image in images],
        device_targets,
    )
    features = model.backbone(transformed.tensors)
    proposals, _ = model.rpn(transformed, features)
    outputs, _ = model.roi_heads(
        features,
        proposals,
        transformed.image_sizes,
    )
    return (
        sources,
        truths,
        proposals,
        outputs,
    )


def collect_recall(
    model: Any,
    loader: Any,
    device: str,
) -> dict[str, Any]:
    """Counts ground truths covered by proposals and retained detections."""
    counts: dict[str, Any] = collections.defaultdict(collections.Counter)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            for source, truth, proposed, output in zip(
                *detect_batch(
                    model,
                    batch,
                    device,
                ),
            ):
                update_counts(
                    counts[source],
                    truth["boxes"],
                    proposed,
                    output,
                )
    report = {}
    for source, row in counts.items():
        report[source] = dict(row)
        for key, value in row.items():
            if key != "ground_truth":
                report[source][key + "_recall"] = value / row["ground_truth"]
    return report


def update_counts(
    counts: Any,
    truth: torch.Tensor,
    proposals: torch.Tensor,
    output: Any,
) -> None:
    """Counts recall at IoU .3 and .5 without one-to-one AP matching."""
    counts["ground_truth"] += len(truth)
    for name, boxes in (
        ("proposals", proposals),
        ("final", output["boxes"]),
        ("final_conf005", output["boxes"][output["scores"] >= 0.05]),
    ):
        if len(boxes):
            overlaps = torchvision.ops.box_iou(truth, boxes).max(dim=1).values
        else:
            overlaps = torch.zeros(len(truth), device=truth.device)
        counts[name + "_iou03"] += int((overlaps >= 0.3).sum())
        counts[name + "_iou05"] += int((overlaps >= 0.5).sum())


def main() -> None:
    """Loads a detector snapshot and saves proposal coverage diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--legacy-pool", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    loader = train_anythermal_detector.make_validation_loader(
        pathlib.Path("data/processed/yolo/solar_csd_local_hotspots"),
    )
    model, _ = train_anythermal_detector.load_detector(
        pathlib.Path(arguments.weights),
        arguments.device,
        legacy_pool=arguments.legacy_pool,
    )
    report = collect_recall(
        model,
        loader,
        arguments.device,
    )
    result = {"weights": arguments.weights, "recall": report}
    pathlib.Path(arguments.output).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
