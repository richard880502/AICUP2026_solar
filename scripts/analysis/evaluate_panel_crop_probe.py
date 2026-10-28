"""Tests fixed local detectors on normalized panel crops and normal pairs.

Example:
    python -m scripts.analysis.evaluate_panel_crop_probe --help

No model or threshold is fitted. Only boxes centered in the predefined panel
interior contribute decisions; all raw boxes remain in the audit. Scores are
synthetic diagnostics, not official hotspot accuracy or a submission policy.
"""

import argparse
import collections
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import sklearn.metrics
import torch

from pvdefect import cli
from scripts.analysis import evaluate_position_scales
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import infer_anythermal_detector
from scripts.pipeline import train_anythermal_detector


def inside_panel(boxes: torch.Tensor, bounds: list[float]) -> torch.Tensor:
    """Uses the fixed central panel rectangle, independent of heat labels."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    lower = torch.tensor(bounds[:2], device=boxes.device)
    upper = torch.tensor(bounds[2:], device=boxes.device)
    return ((centers >= lower) & (centers <= upper)).all(dim=1)


def predict(
    model: Any,
    record: Any,
    bounds: Any,
    device: str,
) -> dict[str, Any]:
    """Preserves all raw output and scores only the selected panel interior."""
    with PIL.Image.open(record["image_path"]) as opened:
        pixels = np.asarray(opened.convert("RGB"))
    if hashlib.sha256(pixels.tobytes()).hexdigest() != record["pixel_sha256"]:
        raise ValueError("Prepared crop pixels differ from protocol")
    image = infer_anythermal_detector.image_tensor(
        pathlib.Path(record["image_path"]),
    )
    boxes = train_anythermal_detector.read_boxes(
        pathlib.Path(record["label_path"]),
        (image.shape[2], image.shape[1]),
    )
    if boxes.shape[0] != int(record["kind"] != "normal"):
        raise ValueError("Crop target count differs from source kind")
    with torch.inference_mode():
        raw = model([image.to(device)])[0]
    keep = inside_panel(raw["boxes"], bounds)
    filtered = {key: value[keep] for key, value in raw.items()}
    hits = train_anythermal_detector.match_boxes(filtered, {"boxes": boxes})
    return {
        "image": record.get("identity_path", record["image_path"]),
        "background_id": record["background_id"],
        "scene": record["scene_group"],
        "domain": record["source"],
        "kind": record["kind"],
        "placement": (record.get("placement") or {}).get("mode", "normal"),
        "pixel_bin": (record.get("placement") or {}).get("pixel_bin"),
        "scale": record["source_scale"],
        "positives": boxes.shape[0],
        "target_boxes": boxes.tolist(),
        "predicted_boxes": filtered["boxes"].cpu().tolist(),
        "hits": hits,
        "all_predicted_boxes": raw["boxes"].cpu().tolist(),
        "all_scores": raw["scores"].cpu().tolist(),
    }


def metrics(rows: list[Any]) -> dict[str, Any]:
    """Reports local IoU hits, panel evidence and normal false alarms."""
    result = evaluate_position_scales.metrics(rows)
    scores = np.array([
        max((pair[0] for pair in row["hits"]), default=0.0) for row in rows
    ])
    truth = np.array([row["positives"] for row in rows])
    result["panel_ap"] = float(sklearn.metrics.average_precision_score(
        truth, scores,
    )) if truth.any() else None
    result["panel_thresholds"] = {}
    for threshold in (0.01, 0.1, 0.3, 0.5):
        selected = scores >= threshold
        result["panel_thresholds"][str(threshold)] = {
            "tp_any_evidence": int(np.sum(selected & (truth == 1))),
            "normal_panels": int(np.sum(truth == 0)),
            "normal_panels_with_fp": int(np.sum(selected & (truth == 0))),
        }
    return result


def summarize(rows: list[Any]) -> dict[str, Any]:
    """Keeps both domains, scale variants, shape groups and normal controls."""
    grouped: dict[str, list[Any]] = collections.defaultdict(list)
    for row in rows:
        prefix = f"{row['domain']}/scale{row['scale']}"
        grouped[prefix + "/all"].append(row)
        grouped[prefix + "/" + row["kind"]].append(row)
        if row["kind"] in ("point", "normal"):
            grouped[prefix + "/points_and_normals"].append(row)
        if row["pixel_bin"]:
            grouped[prefix + f"/bin{row['pixel_bin']}"].append(row)
    return {key: metrics(value) for key, value in grouped.items()}


def run(options: Any) -> None:
    """Requires a pinned calibration protocol and immutable checkpoint."""
    protocol = hotspot_improvement_common.read(options.protocol)
    if protocol["partition"] != "calibration":
        raise ValueError("Frozen crop probe requires calibration scenes")
    configuration = {
        "weights_sha256": hotspot_improvement_common.digest(options.weights),
        "checkpoint_args_sha256": hotspot_improvement_common.digest(
            options.weights.parent / "args.json",
        ),
        "protocol_sha256": hotspot_improvement_common.digest(options.protocol),
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "inner_bounds": protocol["inner_bounds"],
        "batch_size": 1,
        "fit": False,
        "device": options.device,
    }
    options.output.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(
        options.output / "configuration.json", configuration,
    )
    model, _ = train_anythermal_detector.load_detector(
        options.weights,
        options.device,
    )
    rows = []
    destination = options.output / "predictions.jsonl"
    for record in protocol["records"]:
        row = predict(model, record, protocol["inner_bounds"], options.device)
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        rows.append(row)
        if len(rows) % 96 == 0:
            print("CROP_PROBE_PROGRESS", len(rows), flush=True)
    hotspot_improvement_common.write(
        options.output / "complete.json", summarize(rows),
    )
    print("CROP_PROBE_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Uses explicit weights and prepared crops without changing training."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--weights", "--protocol", "--output"))
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
