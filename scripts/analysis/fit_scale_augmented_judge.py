"""Fits matched native and scale-augmented nine-feature panel classifiers.

Example:
    python -m scripts.analysis.fit_scale_augmented_judge --root ARM

Detector weights are fixed. Each original training panel contributes total
weight one across its scale variants; variants share original scene folds.
Joint OOF chooses thresholds, never test counts. Historical212 is reused
development, and detector background ancestry prevents end-to-end OOF claims.
"""

import argparse
import dataclasses
import pathlib
from typing import Any

import joblib
import numpy as np
import sklearn.model_selection
import torch

from pvdefect import cli
from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import anythermal_panel_candidate
from scripts.pipeline import infer_anythermal_detector
from scripts.pipeline import scale_hotspot_training
from scripts.pipeline import train_anythermal_detector


def annotate(rows: list[Any], factor: float) -> list[Any]:
    """Assigns unique rank-pooling IDs while preserving source ancestry."""
    return [{
        **row,
        "base_image": row["image"],
        "image": f"{row['image']}@scale{factor}",
        "scale": factor,
    } for row in rows]


def scaled_sample(sample: Any, factor: float) -> tuple[Any, torch.Tensor]:
    """Transforms every annotated polygon together with the scene image."""
    image = infer_anythermal_detector.image_tensor(sample.image_path)
    if (image.shape[-1], image.shape[-2]) != (sample.width, sample.height):
        raise ValueError("Official native canvas must match annotation size")
    image, bounds = scale_hotspot_training.resize_content(
        image,
        torch.tensor([[0.0, 0.0, sample.width, sample.height]]),
        factor,
    )
    offset = bounds[0, :2].numpy()
    ratio = (bounds[0, 2:] - bounds[0, :2]).numpy()
    ratio /= np.array([sample.width, sample.height])
    shapes = [dataclasses.replace(
        shape,
        points=shape.points * ratio + offset,
    ) for shape in sample.shapes]
    return dataclasses.replace(sample, shapes=shapes), image


def extract_scale(
    model: Any,
    samples: list[Any],
    factor: float,
    device: str,
) -> list[Any]:
    """Uses the same batch8 geometry for each scaled official view."""
    rows = []
    for start in range(0, len(samples), 8):
        pairs = [
            scaled_sample(sample, factor)
            for sample in samples[start:start + 8]
        ]
        with torch.no_grad():
            predictions = model([image.to(device) for _, image in pairs])
        for (sample, image), prediction in zip(pairs, predictions):
            rows.extend(anythermal_official_transfer.score_panels(
                sample,
                image,
                prediction,
            ))
        print(
            f"SCALE_FEATURES {factor} {min(start + 8, len(samples))}",
            flush=True,
        )
    return rows


def extract(root: pathlib.Path, output: pathlib.Path, device: str) -> list[Any]:
    """Extracts two added scales with unchanged batch8 inference geometry."""
    source = hotspot_improvement_common.read(
        root / "evaluation/official_features.json",
    )
    weights = root / "detector/last.pt"
    if hotspot_improvement_common.digest(weights) != source["weights_sha256"]:
        raise ValueError("Native features and frozen detector differ")
    samples = labelme.load_train("data/raw/9_16_train_set/train", "IR")
    if {sample.sample_id for sample in samples} != {
        row["image"] for row in source["rows"]
    }:
        raise ValueError("Official sample identities differ from native cache")
    model, _ = train_anythermal_detector.load_detector(weights, device)
    records = annotate(source["rows"], 1.0)
    for factor in (0.75, 0.5):
        scaled_rows = extract_scale(
            model,
            samples,
            factor,
            device,
        )
        expected = [
            (row["image"], row["object"], row["label"])
            for row in source["rows"]
        ]
        actual = [
            (row["image"], row["object"], row["label"])
            for row in scaled_rows
        ]
        if expected != actual:
            raise ValueError("Scale transform changed panel identity or labels")
        records.extend(annotate(scaled_rows, factor))
    hotspot_improvement_common.write(output / "scale_features.json", {
        "weights_sha256": source["weights_sha256"],
        "rows": records,
    })
    return records


def context(native: list[Any]) -> dict[str, Any]:
    """Pins original scene folds before constructing augmented views."""
    split = fit_anythermal_panel_judge.strict_partition(native)
    groups = split["groups"][split["train"]]
    folds = []
    for training, held in sklearn.model_selection.GroupKFold(5).split(
        np.zeros(len(groups)),
        groups=groups,
    ):
        folds.append((np.unique(groups[training]), np.unique(groups[held])))
    return {
        "train_ids": {native[index]["image"] for index in split["train"]},
        "groups": {
            row["image"]: group for row, group in zip(native, split["groups"])
        },
        "folds": folds,
    }


def matrices(rows: list[Any], original: dict[str, Any]) -> dict[str, Any]:
    """Keeps every scale of each panel in the same partition and fold."""
    variants = len({row["scale"] for row in rows})
    return {
        "x": fit_anythermal_panel_judge.feature_matrix(rows),
        "y": np.array([row["label"] for row in rows]),
        "groups": np.array([
            original["groups"][row["base_image"]] for row in rows
        ]),
        "training": np.array([
            row["base_image"] in original["train_ids"] for row in rows
        ]),
        "weight": np.full(len(rows), 1.0 / variants),
        "scale": np.array([row["scale"] for row in rows]),
    }


def fit_classifier(data: dict[str, Any], selected: np.ndarray) -> Any:
    """Preserves the original C0.1 model and total sample-weight budget."""
    classifier = fit_anythermal_panel_judge.make_classifier()
    classifier.fit(
        data["x"][selected],
        data["y"][selected],
        scale__sample_weight=data["weight"][selected],
        classifier__sample_weight=data["weight"][selected],
    )
    return classifier


def fit_views(rows: list[Any], original: dict[str, Any]) -> tuple[Any, Any]:
    """Reports each scale using one joint-OOF threshold and fixed folds."""
    data = matrices(rows, original)
    scores = np.full(len(rows), np.nan)
    for training_groups, held_groups in original["folds"]:
        training = data["training"] & np.isin(data["groups"], training_groups)
        held = data["training"] & np.isin(data["groups"], held_groups)
        if set(data["groups"][training]) & set(data["groups"][held]):
            raise ValueError("Scale variants leaked across scene folds")
        classifier = fit_classifier(data, training)
        scores[held] = classifier.predict_proba(data["x"][held])[:, 1]
    classifier = fit_classifier(data, data["training"])
    held = ~data["training"]
    scores[held] = classifier.predict_proba(data["x"][held])[:, 1]
    scores[data["x"][:, 1] == 0] = 0
    if not np.isfinite(scores).all():
        raise ValueError("Missing fold predictions")
    threshold = fit_anythermal_panel_judge.choose_threshold(
        data["y"][data["training"]],
        scores[data["training"]],
        data["weight"][data["training"]],
    )
    report: dict[str, Any] = {"threshold": threshold, "scales": {}}
    for factor in np.unique(data["scale"]):
        report["scales"][str(factor)] = scale_metrics(
            data,
            scores,
            factor,
            threshold,
        )
    return classifier, report


def scale_metrics(
    data: dict[str, Any],
    scores: np.ndarray,
    factor: float,
    threshold: float,
) -> dict[str, Any]:
    """Reports native and scaled views without retuning their thresholds."""
    report = {}
    for name, membership in (
        ("oof", data["training"]),
        ("historical212", ~data["training"]),
    ):
        selected = membership & (data["scale"] == factor)
        report[name] = fit_anythermal_panel_judge.classification_metrics(
            data["y"][selected],
            scores[selected],
            threshold,
        )
    return report


def export(root: pathlib.Path, classifier: Any, report: Any) -> None:
    """Applies the classifier to unchanged native test detector evidence."""
    baseline = hotspot_improvement_common.read(
        evaluate_shared_update_ablation.BASELINE,
    )
    source = hotspot_improvement_common.read(
        root / "evaluation/candidate_audit.json",
    )
    candidate, audit = anythermal_panel_candidate.apply_judge(
        baseline,
        source["panel_scores"],
        classifier,
        report["threshold"],
        "研判為模組內部電性異常，導致局部發熱。",
    )
    destination = root / "scale_augmented_judge"
    evaluate_shared_update_ablation.save_candidate(
        baseline,
        candidate,
        audit,
        destination,
    )
    hotspot_improvement_common.write(
        destination / "candidate_audit.json",
        audit,
    )


def main() -> None:
    """Requires complete native evaluation and a fixed detector checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--root",))
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    completed = hotspot_improvement_common.read(
        arguments.root / "detector/complete.json",
    )
    if completed["epoch"] != 15 or not completed["encoder_unchanged"]:
        raise ValueError("Expected completed epoch15 with frozen encoder")
    destination = arguments.root / "scale_augmented_judge"
    destination.mkdir(exist_ok=False)
    hotspot_improvement_common.write(destination / "protocol.json", {
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "detector_sha256": hotspot_improvement_common.digest(
            arguments.root / "detector/last.pt",
        ),
        "native_features_sha256": hotspot_improvement_common.digest(
            arguments.root / "evaluation/official_features.json",
        ),
        "scales": [1.0, 0.75, 0.5],
        "classifier": "balanced LogisticRegression C0.1; nine statistics",
        "selection": "joint-scale scene OOF; no test count calibration",
    })
    native = hotspot_improvement_common.read(
        arguments.root / "evaluation/official_features.json",
    )["rows"]
    original = context(native)
    rows = extract(arguments.root, destination, arguments.device)
    _, control = fit_views(annotate(native, 1.0), original)
    reference = hotspot_improvement_common.read(
        arguments.root / "evaluation/judge_report.json",
    )
    reproduced = control["scales"]["1.0"]["oof"]["f1"]
    if abs(reproduced - reference["training_oof"]["f1"]) > 1e-8:
        raise ValueError("Native control failed to reproduce original OOF F1")
    classifier, report = fit_views(rows, original)
    hotspot_improvement_common.write(destination / "report.json", {
        "native_control": control,
        "augmented": report,
        "protocol": "834 training images; scene folds; total weight1 per panel",
        "threshold_policy": "pooled scale-OOF, no test-count tuning",
        "scope": "classifier-only OOF, historical212 reused development",
    })
    joblib.dump(classifier, destination / "judge.joblib")
    export(arguments.root, classifier, report)
    hotspot_improvement_common.write(destination / "complete.json", report)
    print("SCALE_JUDGE_COMPLETE", report, flush=True)


if __name__ == "__main__":
    main()
