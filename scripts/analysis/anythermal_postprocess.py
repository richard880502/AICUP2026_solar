"""Compares NMS settings on cached external-validation detections.

Example:
    python -m scripts.analysis.anythermal_postprocess --weights PATH \
        --output outputs/experiments/thermal_nms

Selection on this validation set is exploratory, not independent testing.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import torch
import torchvision.ops

from scripts.pipeline import train_anythermal_detector


def collect_predictions(
    arguments: argparse.Namespace,
) -> tuple[list[Any], dict[str, float]]:
    """Caches boxes before final NMS while preserving RPN proposals."""
    model, metrics = train_anythermal_detector.load_detector(
        pathlib.Path(arguments.weights),
        arguments.device,
    )
    model.roi_heads.nms_thresh = 1.0
    model.roi_heads.detections_per_img = 3000
    model.roi_heads.score_thresh = 0.01
    model.eval()
    loader = train_anythermal_detector.make_validation_loader(
        pathlib.Path("data/processed/yolo/solar_csd_local_hotspots"),
    )
    rows = []
    with torch.no_grad():
        for images, targets, sources in loader:
            outputs = model([image.to(arguments.device) for image in images])
            for output, target, source in zip(
                outputs,
                targets,
                sources,
            ):
                rows.append({
                    "output": {
                        "boxes": output["boxes"].cpu(),
                        "scores": output["scores"].cpu(),
                    },
                    "target": target,
                    "source": source,
                })
    return rows, metrics


def evaluate_setting(rows: list[Any], threshold: float) -> dict[str, float]:
    """Applies class-zero NMS and evaluates identical 101-point AP50."""
    hits: dict[str, list[Any]] = collections.defaultdict(list)
    positives: dict[str, int] = collections.defaultdict(int)
    for row in rows:
        output = row["output"]
        keep = torchvision.ops.nms(
            output["boxes"],
            output["scores"],
            threshold,
        )[:300]
        filtered = {key: value[keep] for key, value in output.items()}
        hits[row["source"]].extend(
            train_anythermal_detector.match_boxes(filtered, row["target"]),
        )
        positives[row["source"]] += len(row["target"]["boxes"])
    report = {}
    for source, count in positives.items():
        report[source] = train_anythermal_detector.average_precision(
            hits[source],
            count,
        )
    report["macro_ap50"] = sum(report.values()) / len(report)
    return report


def main() -> None:
    """Saves raw validation detections and the NMS comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--cache", type=pathlib.Path)
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    destination = pathlib.Path(arguments.output)
    destination.mkdir(parents=True, exist_ok=False)
    if arguments.cache is None:
        rows, checkpoint_metrics = collect_predictions(arguments)
    else:
        rows = torch.load(
            arguments.cache,
            map_location="cpu",
            weights_only=True,
        )
        checkpoint_metrics = torch.load(
            arguments.weights,
            map_location="cpu",
            weights_only=True,
        )["metrics"]
    torch.save(rows, destination / "raw_predictions.pt")
    report = {}
    for threshold in (
        0.1,
        0.2,
        0.3,
        0.5,
        0.7,
    ):
        report[str(threshold)] = evaluate_setting(rows, threshold)
        print(
            threshold,
            report[str(threshold)],
            flush=True,
        )
    baseline_error = abs(
        report["0.5"]["macro_ap50"] - checkpoint_metrics["macro_ap50"],
    )
    if baseline_error > 0.0001:
        raise ValueError(f"Cached baseline AP mismatch: {baseline_error!r}")
    serialized = {key: str(value) for key, value in vars(arguments).items()}
    result = {
        "arguments": serialized,
        "checkpoint_metrics": checkpoint_metrics,
        "baseline_error": baseline_error,
        "settings": report,
    }
    (destination / "report.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
