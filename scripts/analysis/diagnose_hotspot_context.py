"""Compares fixed context windows on paired abnormal and normal panels.

Example:
    python -m scripts.analysis.diagnose_hotspot_context --help

This is an oracle ROI diagnostic on synthetic calibration data. It does not
change detector weights or use test labels.
"""

import argparse
import collections
import hashlib
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import sklearn.metrics
import torch

from scripts.analysis import evaluate_position_scales
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


WINDOW_SIZES = (14, 28, 56)


def scaled_boxes(
    center: torch.Tensor,
    image_size: tuple[int, int],
    original_size: tuple[int, int],
    window: int,
) -> torch.Tensor:
    """Maps a fixed transformed-pixel square back to original coordinates."""
    scale_y = image_size[0] / original_size[0]
    scale_x = image_size[1] / original_size[1]
    width = window / scale_x
    height = window / scale_y
    half = torch.tensor([width, height], dtype=torch.float32) / 2
    return torch.cat((center - half, center + half)).reshape(1, 4)


def roi_scores(
    model: Any,
    pixels: torch.Tensor,
    boxes: torch.Tensor,
) -> list[float]:
    """Scores supplied candidate regions with the frozen ROI head."""
    image_list, targets = model.transform(
        [pixels],
        [{"boxes": boxes.to(pixels.device)}],
    )
    transformed = targets[0]["boxes"]
    features = model.backbone(image_list.tensors)
    pooled = model.roi_heads.box_roi_pool(
        features,
        [transformed],
        image_list.image_sizes,
    )
    logits, _ = model.roi_heads.box_predictor(
        model.roi_heads.box_head(pooled),
    )
    return logits.softmax(-1)[:, 1].detach().cpu().tolist()


def load_pixels(record: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Loads and verifies one immutable calibration image."""
    with PIL.Image.open(record["image_path"]) as opened:
        image = opened.convert("RGB")
    pixels_hash = hashlib.sha256(image.tobytes()).hexdigest()
    if pixels_hash != record["pixel_sha256"]:
        raise ValueError("Calibration image pixels differ from protocol")
    boxes = train_anythermal_detector.read_boxes(
        pathlib.Path(record["label_path"]), image.size,
    )
    pixels, transformed = evaluate_position_scales.scaled_view(
        image,
        boxes,
        1.0,
    )
    return pixels, transformed


def pair_records(protocol: Any) -> list[tuple[Any, Any]]:
    """Pairs each gray synthetic point with its same-location normal view."""
    records = [
        row for row in protocol["records"]["diverse"]
        if row["source"] == "manual_gray"
    ]
    normals = {
        int(pathlib.Path(row["image_path"]).stem.split("_")[1]): row
        for row in records if row["kind"] == "normal"
    }
    pairs = []
    for positive in records:
        if positive["kind"] != "point":
            continue
        index = int(pathlib.Path(positive["image_path"]).stem.split("_")[1])
        normal = normals.get(index + 144)
        if normal is None:
            raise ValueError("Missing paired normal calibration image")
        pairs.append((positive, normal))
    if len(pairs) != 48:
        raise ValueError(f"Expected 48 gray pairs, got {len(pairs)}")
    return pairs


def context_box(
    pixels: torch.Tensor,
    target: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Creates a square centered on a point at transformed image scale."""
    original = (int(pixels.shape[-2]), int(pixels.shape[-1]))
    ratio = min(448 / min(original), 640 / max(original))
    resized = (round(ratio * original[0]), round(ratio * original[1]))
    center = (target[:2] + target[2:]) / 2
    return scaled_boxes(center, resized, original, window)


def predict_pair(model: Any, pair: Any, device: str) -> list[Any]:
    """Scores fixed context windows on a matched abnormal/normal pair."""
    positive, normal = pair
    positive_pixels, target_boxes = load_pixels(positive)
    normal_pixels, _ = load_pixels(normal)
    target = target_boxes[0]
    rows = []
    windows = [("tight", target.reshape(1, 4))]
    windows.extend(
        (str(window), context_box(positive_pixels, target, window))
        for window in WINDOW_SIZES
    )
    for window_name, boxes in windows:
        positive_scores = roi_scores(
            model,
            positive_pixels.to(device),
            boxes,
        )
        normal_scores = roi_scores(
            model,
            normal_pixels.to(device),
            boxes,
        )
        rows.append({
            "image": positive["identity_path"],
            "background_id": positive["background_id"],
            "pixel_bin": positive["placement"]["pixel_bin"],
            "window_transformed_pixels": window_name,
            "positive_score": positive_scores[0],
            "normal_score": normal_scores[0],
        })
    return rows


def summarize(rows: list[Any]) -> dict[str, Any]:
    """Reports fixed paired separation and ranking for each window size."""
    grouped: dict[str, list[Any]] = collections.defaultdict(list)
    for row in rows:
        grouped[row["window_transformed_pixels"]].append(row)
    report = {}
    for window, group in grouped.items():
        positive = np.array([row["positive_score"] for row in group])
        normal = np.array([row["normal_score"] for row in group])
        labels = np.concatenate((np.ones(len(group)), np.zeros(len(group))))
        scores = np.concatenate((positive, normal))
        report[str(window)] = {
            "pairs": len(group),
            "positive_median": float(np.median(positive)),
            "normal_median": float(np.median(normal)),
            "paired_positive_higher": int((positive > normal).sum()),
            "auc": float(sklearn.metrics.roc_auc_score(labels, scores)),
            "positive_confidence_0_1": int((positive >= 0.1).sum()),
            "normal_false_confidence_0_1": int((normal >= 0.1).sum()),
        }
    return report


def run(options: Any) -> None:
    """Evaluates all fixed windows on paired gray calibration images."""
    protocol = hotspot_improvement_common.read(options.protocol)
    if protocol["partition"] != "calibration":
        raise ValueError("Context diagnostic requires calibration partition")
    pairs = pair_records(protocol)
    options.output.mkdir(parents=True, exist_ok=False)
    model, _ = train_anythermal_detector.load_detector(
        options.weights,
        options.device,
    )
    model.eval()
    rows = []
    for index, pair in enumerate(pairs, 1):
        rows.extend(predict_pair(model, pair, options.device))
        print("CONTEXT_PAIR_PROGRESS", index, flush=True)
    hotspot_improvement_common.write(
        options.output / "protocol.json",
        {
            "weights_sha256": hotspot_improvement_common.digest(
                options.weights,
            ),
            "calibration_protocol_sha256": hotspot_improvement_common.digest(
                options.protocol,
            ),
            "source_sha256": hotspot_improvement_common.digest(
                pathlib.Path(__file__),
            ),
            "pairs": len(pairs),
            "windows_transformed_pixels": WINDOW_SIZES,
            "test_used": False,
        },
    )
    hotspot_improvement_common.write(
        options.output / "predictions.json",
        {"rows": rows, "summary": summarize(rows)},
    )


def main() -> None:
    """Requires explicit frozen weights, calibration protocol and output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--protocol", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
