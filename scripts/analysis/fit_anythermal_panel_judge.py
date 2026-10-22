"""Fits a whole-panel decision layer over frozen thermal detections.

Example:
    python -m scripts.analysis.fit_anythermal_panel_judge --features REPORT \
        --output outputs/experiments/thermal_panel_judge

The earlier development baseline fits 834 of the 1,046 labeled images.
Thresholds use group-held-out predictions within that subset; the remaining
212 images were reserved for historical development comparison.
"""

import argparse
import collections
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
    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["image"]].append(index)
    ranks = np.zeros((len(rows), 3))
    for indices in grouped.values():
        selected = np.array(indices)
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


def scene_weights(groups: np.ndarray) -> np.ndarray:
    """Gives each scene equal mass with sample weights averaging one."""
    weights = np.zeros(len(groups))
    for group in np.unique(groups):
        selected = groups == group
        weights[selected] = 1 / selected.sum()
    return weights * len(weights) / weights.sum()


def fit_scene_classifier(
    features: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
) -> Any:
    """Fits the scaler and decision layer with training-scene weights."""
    classifier = make_classifier()
    weights = scene_weights(groups)
    classifier.fit(
        features,
        truth,
        scale__sample_weight=weights,
        classifier__sample_weight=weights,
    )
    return classifier


def training_predictions(
    features: np.ndarray,
    truth: np.ndarray,
    groups: np.ndarray,
    scene_balanced: bool,
) -> tuple[Any, np.ndarray]:
    """Fits training-only OOF predictions, then the final classifier."""
    if not scene_balanced:
        classifier = make_classifier()
        probability = sklearn.model_selection.cross_val_predict(
            classifier,
            features,
            truth,
            groups=groups,
            cv=sklearn.model_selection.GroupKFold(n_splits=5),
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        classifier.fit(features, truth)
        return classifier, probability
    probability = np.zeros(len(truth))
    folds = sklearn.model_selection.GroupKFold(n_splits=4)
    for training, held in folds.split(
        features,
        truth,
        groups,
    ):
        classifier = fit_scene_classifier(
            features[training],
            truth[training],
            groups[training],
        )
        probability[held] = classifier.predict_proba(features[held])[:, 1]
    classifier = fit_scene_classifier(
        features,
        truth,
        groups,
    )
    return classifier, probability


def f1_values(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    """Computes F1 while preserving zero-denominator decisions."""
    denominator = precision + recall
    return np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )


def choose_threshold(
    truth: np.ndarray,
    probability: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Selects the best F1 threshold using training predictions only."""
    precision, recall, thresholds = sklearn.metrics.precision_recall_curve(
        truth,
        probability,
        sample_weight=weights,
    )
    f1 = f1_values(precision[:-1], recall[:-1])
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
    scene_balanced: bool = False,
) -> tuple[Any, dict[str, Any], np.ndarray]:
    """Fits on training groups and calibrates from group-held-out scores."""
    training = split["train"]
    validation = split["valid"]
    classifier, oof = training_predictions(
        features[training],
        truth[training],
        split["groups"][training],
        scene_balanced,
    )
    oof[features[training, 1] == 0] = 0
    weights = None
    if scene_balanced:
        weights = scene_weights(split["groups"][training])
    threshold = choose_threshold(
        truth[training],
        oof,
        weights,
    )
    probability = classifier.predict_proba(features[validation])[:, 1]
    probability[features[validation, 1] == 0] = 0
    baseline_threshold = choose_threshold(
        truth[training],
        features[training, 0],
        weights,
    )
    report = {
        "scene_balanced": scene_balanced,
        "oof_folds": 4 if scene_balanced else 5,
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
    parser.add_argument(
        "--scene-balanced",
        action="store_true",
        help="Weights scenes equally in fitting and OOF F1 calibration",
    )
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
        scene_balanced=arguments.scene_balanced,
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
