"""Evaluates external-only thermal models on official whole-panel labels.

Example:
    python -m scripts.analysis.anythermal_official_transfer --weights PATH \
        --output outputs/experiments/thermal_transfer

Uses the fixed 212-image strict validation subset. This is a transfer proxy
with ground-truth panel geometry, not the competition's hidden-test TIoU.
"""

import argparse
import json
import pathlib
from typing import Any

import joblib
import matplotlib
import numpy as np
import shapely.geometry
import shapely.predicates
import sklearn.metrics
import torch

from pvdefect import cli
from pvdefect.datasets import labelme
from scripts.analysis import fit_anythermal_panel_judge
from scripts.pipeline import infer_anythermal_detector
from scripts.pipeline import train_anythermal_detector


def official_samples(
    weights: pathlib.Path,
    split: str = "valid",
) -> list[Any]:
    """Requires an external-only training manifest before transfer testing."""
    configuration = json.loads((weights.parent / "args.json").read_text(
        encoding="utf-8",
    ))
    manifest = json.loads(
        (pathlib.Path(configuration["data"]) / "manifest.json").read_text(
            encoding="utf-8",
        ),
    )
    if any(
        row["source"] not in (
            "external",
            "csd",
            "india_color",
            "india_gray",
        ) for row in manifest["train"]
    ):
        raise ValueError("Transfer proxy requires external-only training")
    identifiers = set()
    for image in pathlib.Path(
        "data/processed/yolo/strict40_official/valid/images",
    ).iterdir():
        identifiers.add(image.stem.removeprefix("official_"))
    samples = labelme.load_train("data/raw/9_16_train_set/train", "IR")
    selected = samples
    if split == "valid":
        selected = [s for s in samples if s.sample_id in identifiers]
    expected = 212 if split == "valid" else 1046
    if len(selected) != expected:
        raise ValueError(f"Expected {expected} images, got {len(selected)!r}")
    return selected


def summarize_detections(
    confidence: np.ndarray,
    areas: np.ndarray,
    panel_area: float,
) -> dict[str, float]:
    """Summarizes local detections in units relative to the panel area."""
    fractions = np.minimum(areas / max(panel_area, 1), 1)
    return {
        "score": float(confidence.max()) if len(confidence) else 0.0,
        "detections": float(len(confidence)),
        "score_sum": float(confidence.sum()),
        "area_mass": float((confidence * fractions).sum()),
        "max_box_fraction": float(fractions.max()) if len(fractions) else 0.0,
        "mean_box_fraction": float(fractions.mean()) if len(fractions) else 0.0,
    }


def score_panels(
    sample: Any,
    image: torch.Tensor,
    output: Any,
) -> list[Any]:
    """Maps detection centers to every annotated panel without changing GT."""
    boxes = output["boxes"].cpu().numpy()
    confidence = output["scores"].cpu().numpy()
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    centers[:, 0] *= sample.width / image.shape[-1]
    centers[:, 1] *= sample.height / image.shape[-2]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    areas *= sample.width * sample.height / (image.shape[-1] * image.shape[-2])
    rows = []
    for index, shape in enumerate(sample.shapes):
        if shape.label not in ("solar_panel", "hotspot"):
            continue
        polygon = shapely.geometry.Polygon(shape.points)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        selected = shapely.predicates.contains_xy(
            polygon,
            centers[:, 0],
            centers[:, 1],
        )
        rows.append({
            "image": sample.sample_id,
            "object": index,
            "label": int(shape.label == "hotspot"),
            **summarize_detections(
                confidence[selected],
                areas[selected],
                polygon.area,
            ),
        })
    return rows


def false_colour_tensor(image: torch.Tensor) -> torch.Tensor:
    """Applies synthetic INFERNO colors while retaining black canvas pixels."""
    gray = image.mean(dim=0).numpy()
    colors = matplotlib.colormaps["inferno"](gray)[:, :, :3]
    colors = np.rint(colors * 255).astype(np.uint8)
    colors[gray == 0] = 0
    return torch.from_numpy(colors).permute(
        2,
        0,
        1,
    ).float() / 255


def infer_panels(
    model: Any,
    samples: list[Any],
    device: str,
    false_colour: bool = False,
) -> list[Any]:
    """Scores official images with an optional synthetic color stress."""
    rows = []
    with torch.no_grad():
        for start in range(
            0,
            len(samples),
            8,
        ):
            chunk = samples[start:start + 8]
            images = []
            for sample in chunk:
                image = infer_anythermal_detector.image_tensor(
                    sample.image_path,
                )
                if false_colour:
                    image = false_colour_tensor(image)
                images.append(image)
            outputs = model([image.to(device) for image in images])
            for sample, image, output in zip(
                chunk,
                images,
                outputs,
            ):
                rows.extend(score_panels(
                    sample,
                    image,
                    output,
                ))
            print(f"Official images {min(start + 8, len(samples))}", flush=True)
    return rows


def panel_metrics(rows: list[Any]) -> dict[str, Any]:
    """Reports classification ranking and fixed-threshold panel precision."""
    truth = np.array([row["label"] for row in rows])
    scores = np.array([row["score"] for row in rows])
    report: dict[str, Any] = {
        "panels": len(rows),
        "hotspots": int(truth.sum()),
        "average_precision": float(sklearn.metrics.average_precision_score(
            truth, scores,
        )),
        "auroc": float(sklearn.metrics.roc_auc_score(truth, scores)),
    }
    thresholds: dict[str, dict[str, float]] = {}
    for threshold in (
        0.01,
        0.05,
        0.1,
        0.2,
    ):
        values = sklearn.metrics.precision_recall_fscore_support(
            truth,
            scores >= threshold,
            average="binary",
            zero_division=0,
        )
        precision, recall, f1, _ = values
        thresholds[str(threshold)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    report["thresholds"] = thresholds
    return report


def evaluate_judge(
    rows: list[Any],
    judge: pathlib.Path,
    weights: pathlib.Path,
) -> dict[str, Any]:
    """Scores a frozen judge without fitting or changing its threshold."""
    configuration = json.loads((judge / "report.json").read_text(
        encoding="utf-8",
    ))
    expected_weights = pathlib.Path(configuration["detector_weights"]).resolve()
    if expected_weights != weights.resolve():
        raise ValueError("Judge and detector weights do not match")
    classifier = joblib.load(judge / "judge.joblib")
    features = fit_anythermal_panel_judge.feature_matrix(rows)
    probability = classifier.predict_proba(features)[:, 1]
    probability[features[:, 1] == 0] = 0
    truth = np.array([row["label"] for row in rows])
    return {
        "judge": str(judge),
        "judge_metrics": fit_anythermal_panel_judge.classification_metrics(
            truth,
            probability,
            configuration["training_oof"]["threshold"],
        ),
        "judge_probability": probability.tolist(),
    }


def main() -> None:
    """Restores an eligible model and saves all panel scores and metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--weights", "--output"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--split",
        choices=("valid", "all"),
        default="valid",
    )
    parser.add_argument("--false-colour", action="store_true")
    parser.add_argument("--judge", type=pathlib.Path)
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    samples = official_samples(arguments.weights, arguments.split)
    arguments.output.mkdir(parents=True, exist_ok=False)
    model, checkpoint_metrics = train_anythermal_detector.load_detector(
        arguments.weights,
        arguments.device,
    )
    rows = infer_panels(
        model,
        samples,
        arguments.device,
        false_colour=arguments.false_colour,
    )
    result = {
        "weights": str(arguments.weights),
        "checkpoint_metrics": checkpoint_metrics,
        "metrics": panel_metrics(rows),
        "rows": rows,
        "scope": f"GT panel classification; split={arguments.split}; not TIoU",
        "synthetic_false_colour": arguments.false_colour,
    }
    if arguments.judge is not None:
        result.update(evaluate_judge(
            rows,
            arguments.judge,
            arguments.weights,
        ))
    (arguments.output / "report.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
