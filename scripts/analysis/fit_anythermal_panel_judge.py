"""Fits a whole-panel decision layer over frozen thermal detections.

Example:
    python -m scripts.analysis.fit_anythermal_panel_judge --features REPORT \
        --output outputs/experiments/thermal_panel_judge

Training uses 834 official images. Thresholds use group-held-out predictions
within training only; the fixed 212-image development set is never fitted.
"""

import argparse
import json
import pathlib
from typing import Any

import joblib
import numpy as np
import scipy.stats
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

from pvdefect import cli

RAW_COLUMNS = (
    "score",
    "detections",
    "score_sum",
    "area_mass",
    "max_box_fraction",
    "mean_box_fraction",
)
FEATURE_COLUMNS = (
    "score",
    "log_count",
    "log_score_sum",
    "log_area_mass",
    "sqrt_max_fraction",
    "sqrt_mean_fraction",
    "score_rank",
    "sum_rank",
    "mass_rank",
)


def feature_matrix(rows: list[Any]) -> np.ndarray:
    """Combines local evidence with label-free ranks within each image."""
    values = []
    for row in rows:
        values.append([row[column] for column in RAW_COLUMNS])
    raw = np.asarray(values, dtype=float)
    images = np.array([row["image"] for row in rows])
    ranks = np.zeros((len(rows), 3))
    for image in np.unique(images):
        selected = np.flatnonzero(images == image)
        for column, raw_column in enumerate((
            0,
            2,
            3,
        )):
            ranks[selected, column] = (
                scipy.stats.rankdata(raw[selected, raw_column]) - 0.5
            ) / len(selected)
    transformed = raw.copy()
    transformed[:, 1:4] = np.log1p(raw[:, 1:4])
    transformed[:, 4:6] = np.sqrt(raw[:, 4:6])
    return np.concatenate([transformed, ranks], axis=1)


def strict_partition(rows: list[Any]) -> dict[str, np.ndarray]:
    """Rejects missing images or scene-group overlap between train and val."""
    identifiers: dict[str, set[str]] = {}
    for split in ("train", "valid"):
        identifiers[split] = set()
        for path in pathlib.Path(
            "data/processed/yolo/strict40_official",
            split,
            "images",
        ).iterdir():
            identifiers[split].add(path.stem.removeprefix("official_"))
    images = np.array([row["image"] for row in rows])
    if set(images) != identifiers["train"] | identifiers["valid"]:
        raise ValueError("Feature images differ from the fixed official split")
    path = pathlib.Path("data/processed/splits_strict.json")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    mapping = dict(zip(metadata["ids"], metadata["group"]))
    groups = np.array([mapping[image] for image in images])
    training = np.flatnonzero(np.isin(images, list(identifiers["train"])))
    validation = np.flatnonzero(np.isin(images, list(identifiers["valid"])))
    if set(groups[training]) & set(groups[validation]):
        raise ValueError("Official training and validation groups overlap")
    return {
        "train": training,
        "valid": validation,
        "groups": groups,
    }


def make_classifier() -> sklearn.pipeline.Pipeline:
    """Creates the fixed regularized decision layer without image IDs."""
    return sklearn.pipeline.Pipeline([
        ("scale", sklearn.preprocessing.StandardScaler()),
        ("classifier", sklearn.linear_model.LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
        )),
    ])


def choose_threshold(truth: np.ndarray, probability: np.ndarray) -> float:
    """Selects the best F1 threshold using training predictions only."""
    precision, recall, thresholds = sklearn.metrics.precision_recall_curve(
        truth, probability,
    )
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(f1.argmax())])


def classification_metrics(
    truth: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Scores frozen-threshold whole-panel decisions and ranking."""
    selected = probability >= threshold
    return {
        "average_precision": float(sklearn.metrics.average_precision_score(
            truth, probability,
        )),
        "auroc": float(sklearn.metrics.roc_auc_score(truth, probability)),
        "precision": float(sklearn.metrics.precision_score(
            truth,
            selected,
            zero_division=0,
        )),
        "recall": float(sklearn.metrics.recall_score(
            truth,
            selected,
            zero_division=0,
        )),
        "f1": float(sklearn.metrics.f1_score(
            truth,
            selected,
            zero_division=0,
        )),
        "threshold": threshold,
    }


def fit_model(
    features: np.ndarray,
    truth: np.ndarray,
    split: dict[str, np.ndarray],
) -> tuple[Any, dict[str, Any], np.ndarray]:
    """Fits on training groups and calibrates from five-fold OOF scores."""
    training = split["train"]
    validation = split["valid"]
    classifier = make_classifier()
    oof = sklearn.model_selection.cross_val_predict(
        classifier,
        features[training],
        truth[training],
        groups=split["groups"][training],
        cv=sklearn.model_selection.GroupKFold(n_splits=5),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    oof[features[training, 1] == 0] = 0
    threshold = choose_threshold(truth[training], oof)
    classifier.fit(features[training], truth[training])
    probability = classifier.predict_proba(features[validation])[:, 1]
    probability[features[validation, 1] == 0] = 0
    baseline_threshold = choose_threshold(
        truth[training], features[training, 0],
    )
    report = {
        "training_oof": classification_metrics(
            truth[training],
            oof,
            threshold,
        ),
        "validation": classification_metrics(
            truth[validation],
            probability,
            threshold,
        ),
        "baseline_validation": classification_metrics(
            truth[validation],
            features[validation, 0],
            baseline_threshold,
        ),
        "training_groups": sorted(set(split["groups"][training].tolist())),
        "validation_groups": sorted(set(split["groups"][validation].tolist())),
    }
    return (
        classifier,
        report,
        probability,
    )


def main() -> None:
    """Saves the decision layer, validation predictions and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--features", "--output"))
    arguments = parser.parse_args()
    source = json.loads(arguments.features.read_text(encoding="utf-8"))
    rows = source["rows"]
    features = feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    split = strict_partition(rows)
    classifier, report, probability = fit_model(
        features,
        truth,
        split,
    )
    arguments.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, arguments.output / "judge.joblib")
    report["detector_weights"] = source["weights"]
    report["feature_source"] = str(arguments.features)
    report["feature_columns"] = FEATURE_COLUMNS
    report["validation_predictions"] = []
    for index, score in zip(split["valid"], probability):
        report["validation_predictions"].append({
            "image": rows[index]["image"],
            "object": rows[index]["object"],
            "label": rows[index]["label"],
            "probability": float(score),
        })
    (arguments.output / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in (
        "training_oof",
        "validation",
        "baseline_validation",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
