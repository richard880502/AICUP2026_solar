"""Builds whole-panel candidates from frozen AnyThermal boxes and a judge.

Example:
    python -m scripts.pipeline.anythermal_panel_candidate --help

Test geometry is grouped before feature ranking. All selected duplicate
members are relabeled, then the existing hotspot deduplicator keeps one.
No test labels or submission-count targets are used.
"""

import argparse
import copy
import json
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from pvdefect import cli
from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import deduplicate_hotspots
from scripts.analysis import fit_anythermal_panel_judge

WIDTH = 640
HEIGHT = 512


def read_detections(path: pathlib.Path) -> dict[str, torch.Tensor]:
    """Restores normalized class-zero boxes in official IR coordinates."""
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values.append([float(value) for value in line.split()])
    array = np.asarray(values, dtype=np.float32).reshape(-1, 6)
    if not np.isfinite(array).all() or not ((array >= 0) & (array <= 1)).all():
        raise ValueError(f"Invalid detection values in {str(path)!r}")
    if np.any(array[:, 0] != 0):
        raise ValueError(f"Unexpected detection class in {str(path)!r}")
    boxes = array[:, 1:5].copy()
    boxes[:, :2] = array[:, 1:3] - array[:, 3:5] / 2
    boxes[:, 2:] = array[:, 1:3] + array[:, 3:5] / 2
    boxes *= np.array([
        WIDTH,
        HEIGHT,
        WIDTH,
        HEIGHT,
    ])
    return {
        "boxes": torch.from_numpy(boxes),
        "scores": torch.from_numpy(array[:, 5].copy()),
    }


def image_features(
    key: str,
    objects: list[Any],
    labels: pathlib.Path,
) -> list[Any]:
    """Scores unique panel geometry and remembers every original member."""
    indices = []
    for index, obj in enumerate(objects):
        if obj["label"] in ("solar_panel", "hotspot"):
            indices.append(index)
    panels = []
    for index in indices:
        panels.append({"label": "hotspot", "points": objects[index]["points"]})
    groups = deduplicate_hotspots.hotspot_groups(panels, 0.9)
    shapes = []
    for representative in groups:
        shapes.append(labelme.Shape(
            label="solar_panel",
            points=np.asarray(panels[representative]["points"], dtype=float),
        ))
    sample = labelme.Sample(
        sample_id=key,
        modality="IR",
        image_path=pathlib.Path(key),
        width=WIDTH,
        height=HEIGHT,
        shapes=shapes,
    )
    rows = anythermal_official_transfer.score_panels(
        sample,
        torch.empty((
            3,
            HEIGHT,
            WIDTH,
        )),
        read_detections(labels / (pathlib.Path(key).stem + ".txt")),
    )
    for row, members in zip(rows, groups.values()):
        row["object"] = indices[members[0]]
        row["members"] = [indices[index] for index in members]
        row.pop("label")
    return rows


def collect_features(
    baseline: dict[str, Any],
    predictions: pathlib.Path,
) -> list[Any]:
    """Collects every IR image's unique-panel features with progress."""
    rows = []
    images = 0
    for key, objects in baseline.items():
        if "/IR/" not in key:
            continue
        rows.extend(image_features(
            key,
            objects,
            predictions / "labels",
        ))
        images += 1
        if images % 50 == 0:
            print(f"Scored {images} IR images", flush=True)
    return rows


def reset_ir(baseline: dict[str, Any]) -> dict[str, Any]:
    """Copies predictions and clears only the IR abnormal decisions."""
    result = copy.deepcopy(baseline)
    for key, objects in result.items():
        if "/IR/" not in key:
            continue
        for obj in objects:
            if obj["label"] in ("solar_panel", "hotspot"):
                obj["label"] = "solar_panel"
                obj.pop("reason", None)
                obj.pop("root_cause", None)
    return result


def apply_judge(
    baseline: dict[str, Any],
    rows: list[Any],
    classifier: Any,
    threshold: float,
    reason: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Applies the training-OOF decision threshold without a top-N cap."""
    features = fit_anythermal_panel_judge.feature_matrix(rows)
    probability = classifier.predict_proba(features)[:, 1]
    probability[features[:, 1] == 0] = 0
    candidate = reset_ir(baseline)
    for row, score in zip(rows, probability):
        row["probability"] = float(score)
        if score < threshold:
            continue
        for index in row["members"]:
            candidate[row["image"]][index]["label"] = "hotspot"
            candidate[row["image"]][index]["reason"] = reason
    cleaned, duplicate_report = deduplicate_hotspots.deduplicate(candidate)
    return cleaned, {
        "threshold": threshold,
        "unique_panels": len(rows),
        "selected_panels": int((probability >= threshold).sum()),
        "duplicates": duplicate_report,
        "panel_scores": rows,
    }


def validate_inputs(arguments: argparse.Namespace) -> tuple[Any, Any]:
    """Requires the matching detector and complete 696-image inference."""
    baseline = json.loads(arguments.baseline.read_text(encoding="utf-8"))
    configuration = json.loads((arguments.judge / "report.json").read_text(
        encoding="utf-8",
    ))
    manifest = json.loads((arguments.predictions / "manifest.json").read_text(
        encoding="utf-8",
    ))
    expected = {pathlib.Path(key).name for key in baseline if "/IR/" in key}
    if set(manifest["counts"]) != expected or len(expected) != 696:
        raise ValueError(
            "Raw predictions must cover all 696 official IR images",
        )
    if pathlib.Path(manifest["arguments"]["weights"]).resolve() != pathlib.Path(
        configuration["detector_weights"],
    ).resolve():
        raise ValueError(
            "Detector differs from the panel judge's feature source",
        )
    if manifest["arguments"]["confidence"] != 0.01:
        raise ValueError("Panel judge requires detection confidence 0.01")
    if manifest["arguments"]["legacy_pool"]:
        raise ValueError("Panel judge requires corrected stride-14 pooling")
    if arguments.output.resolve() == arguments.baseline.resolve():
        raise ValueError("Candidate output must differ from the baseline")
    if arguments.output.exists() or arguments.report.exists():
        raise FileExistsError("Candidate or audit report already exists")
    return baseline, configuration


def main() -> None:
    """Writes a separate candidate and records every panel decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(
        parser,
        (
            "--baseline",
            "--predictions",
            "--judge",
            "--output",
            "--report",
        ),
    )
    arguments = parser.parse_args()
    baseline, configuration = validate_inputs(arguments)
    rows = collect_features(baseline, arguments.predictions)
    classifier = joblib.load(arguments.judge / "judge.joblib")
    reason = json.loads(pathlib.Path(
        "data/processed/reason_baseline.json",
    ).read_text(encoding="utf-8"))["hotspot"]
    threshold = configuration["training_oof"]["threshold"]
    result, audit = apply_judge(
        baseline,
        rows,
        classifier,
        threshold,
        reason,
    )
    audit["judge"] = str(arguments.judge)
    audit["baseline"] = str(arguments.baseline)
    audit["predictions"] = str(arguments.predictions)
    for target, value in (
        (arguments.output, result),
        (arguments.report, audit),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                ensure_ascii=False,
            )
    print(f"Selected {audit['selected_panels']} unique panels", flush=True)


if __name__ == "__main__":
    main()
