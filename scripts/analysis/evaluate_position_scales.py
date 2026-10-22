"""Measures local-detector sensitivity on paired calibration scale variants.

Example:
    python -m scripts.analysis.evaluate_position_scales --help

Images shrink on a fixed black canvas, while target boxes follow the exact
rounded resize transform. Batch size is always one. No thresholds are tuned,
and synthetic box metrics are not official panel classification accuracy.
"""

import argparse
import collections
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import torch

from pvdefect.inference import thermal_tiles
from scripts.pipeline import train_anythermal_detector


SCALES = (1.0, 0.75, 0.5)
CONFIDENCES = (0.01, 0.1, 0.3, 0.5)


def digest(path: pathlib.Path) -> str:
    """Identifies an immutable input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_key(row: dict[str, Any]) -> str:
    """Keeps original synthetic identity when physical paths are portable."""
    return row.get("identity_path", row["image_path"])


def scaled_view(
    image: PIL.Image.Image,
    boxes: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrinks image content without changing canvas or losing box extents."""
    if not 0 < scale <= 1:
        raise ValueError(f"Expected scale in (0, 1], got {scale!r}")
    size = (max(1, round(image.width * scale)),
            max(1, round(image.height * scale)))
    offset = ((image.width - size[0]) // 2,
              (image.height - size[1]) // 2)
    canvas = PIL.Image.new("RGB", image.size)
    canvas.paste(image.resize(size, PIL.Image.Resampling.BILINEAR), offset)
    transformed = boxes.clone()
    transformed[:, [0, 2]] *= size[0] / image.width
    transformed[:, [1, 3]] *= size[1] / image.height
    transformed[:, [0, 2]] += offset[0]
    transformed[:, [1, 3]] += offset[1]
    pixels = np.array(canvas)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
    return tensor, transformed


def predict(
    model: Any,
    row: dict[str, Any],
    scale: float,
    device: str,
) -> dict[str, Any]:
    """Caches raw predictions and fixed IoU0.5 matches for one variant."""
    with PIL.Image.open(row["image_path"]) as opened:
        image = opened.convert("RGB")
    if row.get("pixel_sha256") and (
        hashlib.sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]
    ):
        raise ValueError("Synthetic image pixels differ from the protocol")
    boxes = train_anythermal_detector.read_boxes(
        pathlib.Path(row["label_path"]),
        image.size,
    )
    pixels, transformed = scaled_view(image, boxes, scale)
    with torch.no_grad():
        prediction = model([pixels.to(device)])[0]
    hits = train_anythermal_detector.match_boxes(
        prediction,
        {"boxes": transformed},
    )
    placement = row.get("placement") or {}
    return {
        "image": prediction_key(row),
        "background_id": row["background_id"],
        "scene": row["scene_group"],
        "domain": row["source"],
        "kind": row["kind"],
        "placement": placement.get("mode", row["kind"]),
        "scale": scale,
        "positives": len(boxes),
        "target_boxes": transformed.tolist(),
        "predicted_boxes": prediction["boxes"].cpu().tolist(),
        "hits": hits,
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Reports fixed-threshold counts, AP50 and normal-source detections."""
    positives = sum(row["positives"] for row in rows)
    hits = []
    normal = [row for row in rows if not row["positives"]]
    for row in rows:
        hits.extend(row["hits"])
    thresholds = {}
    for confidence in CONFIDENCES:
        selected = [pair for pair in hits if pair[0] >= confidence]
        true_positives = sum(pair[1] for pair in selected)
        normal_detections = 0
        for row in normal:
            normal_detections += sum(
                pair[0] >= confidence for pair in row["hits"]
            )
        thresholds[str(confidence)] = {
            "tp": true_positives,
            "unmatched_detections": len(selected) - true_positives,
            "recall": true_positives / positives if positives else None,
            "normal_source_detections": normal_detections,
        }
    return {
        "views": len(rows),
        "scenes": len({row["scene"] for row in rows}),
        "positives": positives,
        "normal_views": len(normal),
        "ap50": (
            train_anythermal_detector.average_precision(hits, positives)
            if positives else None
        ),
        "thresholds": thresholds,
    }


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separates scale, morphology, domain and scene diagnostics."""
    grouped: dict[str, list[Any]] = collections.defaultdict(list)
    for row in rows:
        prefix = f"{row['domain']}/scale{row['scale']}"
        grouped[prefix + "/all"].append(row)
        grouped[prefix + "/" + row["placement"]].append(row)
        grouped[prefix + f"/scene{row['scene']}"].append(row)
    return {key: metrics(value) for key, value in grouped.items()}


def load_model(arguments: argparse.Namespace) -> Any:
    """Restores one frozen detector with optional fixed zoom views."""
    model, _ = train_anythermal_detector.load_detector(
        arguments.weights,
        arguments.device,
    )
    minimum = getattr(arguments, "min_size", None)
    maximum = getattr(arguments, "max_size", None)
    if minimum is not None:
        model.transform.min_size = (minimum,)
    if maximum is not None:
        model.transform.max_size = maximum
    if not 0 < model.transform.min_size[0] <= model.transform.max_size:
        raise ValueError("Resize override must satisfy 0 < min <= max")
    if arguments.tiles:
        return thermal_tiles.TiledDetector(model).eval()
    return model


def run(arguments: argparse.Namespace) -> None:
    """Resumes only an identical configuration and records every prediction."""
    protocol = json.loads(arguments.protocol.read_text(encoding="utf-8"))
    if protocol.get("partition", "fit") != arguments.partition:
        raise ValueError("Requested partition differs from synthetic protocol")
    rows = protocol["records"]["diverse"]
    if arguments.limit:
        rows = rows[:arguments.limit]
    configuration = {
        "weights": str(arguments.weights.resolve()),
        "weights_sha256": digest(arguments.weights),
        "protocol_sha256": digest(arguments.protocol),
        "source_sha256": digest(pathlib.Path(__file__)),
        "device": arguments.device,
        "limit": arguments.limit,
        "scales": list(SCALES),
        "batch_size": 1,
        "tiles": arguments.tiles,
        "partition": arguments.partition,
        "min_size_override": getattr(arguments, "min_size", None),
        "max_size_override": getattr(arguments, "max_size", None),
        "expected_views": len(rows) * len(SCALES),
    }
    arguments.output.mkdir(parents=True, exist_ok=True)
    manifest = arguments.output / "configuration.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != configuration:
            raise ValueError("Existing benchmark configuration differs")
    else:
        manifest.write_text(json.dumps(configuration, indent=2))
    destination = arguments.output / "predictions.jsonl"
    completed = []
    if destination.exists():
        completed = [
            json.loads(line) for line in destination.read_text().splitlines()
        ]
    seen = {(row["image"], row["scale"]) for row in completed}
    if len(seen) != len(completed):
        raise ValueError("Duplicate cached benchmark variants")
    torch.set_num_threads(3)
    model = load_model(arguments)
    for row in rows:
        for scale in SCALES:
            if (prediction_key(row), scale) in seen:
                continue
            result = predict(model, row, scale, arguments.device)
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")
            completed.append(result)
            print(
                f"SCALE_PROGRESS {len(completed)}/"
                f"{configuration['expected_views']}",
                flush=True,
            )
            if len(completed) % 24 == 0:
                (arguments.output / "progress.json").write_text(
                    json.dumps(report(completed), indent=2),
                )
    if len(completed) != configuration["expected_views"]:
        raise ValueError("Benchmark coverage does not match configuration")
    (arguments.output / "complete.json").write_text(
        json.dumps(report(completed), indent=2),
    )
    print("POSITION_SCALE_COMPLETE", flush=True)


def main() -> None:
    """Parses explicit inputs without changing models or submissions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--protocol", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--max-size", type=int)
    parser.add_argument(
        "--partition",
        choices=("calibration", "fit"),
        default="calibration",
    )
    arguments = parser.parse_args()
    if arguments.limit < 0:
        raise ValueError("Limit must be nonnegative")
    run(arguments)


if __name__ == "__main__":
    main()
