"""Fits the original nine-feature judge after all-source joint training.

Usage:
    python -m scripts.analysis.fit_joint_panel_judge --device cuda:0

Only official fit scenes train the classifier. Separate unseen calibration
scenes choose the threshold; the final212 are evaluated once afterward.
No image-model in-sample predictions are presented as upstream-held OOF.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import sklearn.metrics
import torch

from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


def partition_indices(rows: list[Any], protocol: dict[str, Any]) -> Any:
    """Checks complete feature coverage and independent scene partitions."""
    partitions = protocol["official_partitions"]
    images = np.array([row["image"] for row in rows])
    expected: set[str] = set()
    seen_groups: set[int] = set()
    indices = {}
    for name, metadata in partitions.items():
        identifiers = set(metadata["ids"])
        groups = set(metadata["groups"])
        if expected & identifiers or seen_groups & groups:
            raise ValueError("Official judge scene partitions overlap")
        expected.update(identifiers)
        seen_groups.update(groups)
        indices[name] = np.flatnonzero(np.isin(images, list(identifiers)))
    if set(images) != expected or len(expected) != 1046:
        raise ValueError("Official feature coverage differs from fixed1046")
    return indices


def calibration_threshold(truth: np.ndarray, probability: np.ndarray) -> float:
    """Chooses calibration F1 while retaining the no-detection exclusion."""
    precision, recall, thresholds = sklearn.metrics.precision_recall_curve(
        truth,
        probability,
    )
    valid = np.flatnonzero(thresholds > 0)
    if valid.size == 0:
        raise ValueError("No positive detector evidence on calibration scenes")
    f1 = fit_anythermal_panel_judge.f1_values(
        precision[:-1],
        recall[:-1],
    )
    return float(thresholds[valid[int(f1[valid].argmax())]])


def partition_metrics(
    truth: np.ndarray,
    probability: np.ndarray,
    indices: Any,
    threshold: float,
) -> dict[str, Any]:
    """Reports identical frozen decisions for each official partition."""
    result = {}
    for name, selected in indices.items():
        result[name] = fit_anythermal_panel_judge.classification_metrics(
            truth[selected],
            probability[selected],
            threshold,
        )
    return result


def fit_judge(rows: list[Any], protocol: dict[str, Any]) -> tuple[Any, Any]:
    """Fits C=.1 logistic regression and freezes its held-scene threshold."""
    indices = partition_indices(rows, protocol)
    features = fit_anythermal_panel_judge.feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    classifier = fit_anythermal_panel_judge.make_classifier()
    classifier.fit(features[indices["fit"]], truth[indices["fit"]])
    probability = classifier.predict_proba(features)[:, 1]
    probability[features[:, 1] == 0] = 0
    calibration = indices["calibration"]
    threshold = calibration_threshold(
        truth[calibration],
        probability[calibration],
    )
    report = {
        "threshold_source": "official held calibration scenes",
        "threshold": threshold,
        "classifier": "original9 StandardScaler+LogisticRegression C=.1",
        "upstream_held_oof": False,
        "official_partitions": protocol["official_partitions"],
    }
    report.update(partition_metrics(
        truth,
        probability,
        indices,
        threshold,
    ))
    return classifier, report


def main() -> None:
    """Extracts checkpoint-specific official features and saves the judge."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path("outputs/experiments/all_sources_joint_20261020"),
    )
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    root = arguments.root
    weights = root / "detector/best.pt"
    protocol = hotspot_improvement_common.read(root / "protocol.json")
    model, _ = train_anythermal_detector.load_detector(
        weights,
        arguments.device,
    )
    samples = labelme.load_train("data/raw/9_16_train_set/train", "IR")
    rows = anythermal_official_transfer.infer_panels(
        model,
        samples,
        arguments.device,
    )
    features = root / "official_features/report.json"
    hotspot_improvement_common.write(features, {
        "weights": str(weights.resolve()),
        "weights_sha256": hotspot_improvement_common.digest(weights),
        "rows": rows,
    })
    classifier, report = fit_judge(rows, protocol)
    report["detector_weights"] = str(weights.resolve())
    report["detector_sha256"] = hotspot_improvement_common.digest(weights)
    report["features"] = str(features.resolve())
    destination = root / "judge"
    destination.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, destination / "judge.joblib")
    hotspot_improvement_common.write(destination / "report.json", report)
    print("JOINT_JUDGE_COMPLETE", report["final"], flush=True)


if __name__ == "__main__":
    main()
