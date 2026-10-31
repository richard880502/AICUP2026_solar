"""Shared scene-group evaluation helpers for the peer-feature studies.

The functions reproduce the corrected-scene-group nested cross-validation,
the pooled metrics and the paired scene bootstrap used by the 2026-10-22..24
panel-judge studies, so the peer, robust and whole-panel warmth experiments
run without those older, never-committed helper modules.

Example:
    groups, count = corrected_groups()
    summary, probability, decision = evaluate(
        features, labels, group_array, available)
"""

import json
import pathlib
from typing import Any

import numpy as np
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

from scripts.analysis import fit_anythermal_panel_judge

CLASSIFIER_C = 0.01
OFFICIAL_MANIFEST = pathlib.Path(
    "data/processed/yolo/strict40_official/manifest.json"
)
NEAR_DUPLICATE_AUDIT = pathlib.Path(
    "outputs/experiments/near_duplicate_split_audit_20261023/summary.json"
)


def find_group_root(parent: dict[int, int], group: int) -> int:
    """Returns a merged scene-group root with path compression."""
    while parent[group] != group:
        parent[group] = parent[parent[group]]
        group = parent[group]
    return group


def corrected_groups() -> tuple[dict[str, int], int]:
    """Merges official groups connected by audited near-duplicate links."""
    manifest = json.loads(OFFICIAL_MANIFEST.read_text(encoding="utf-8"))
    image_group = {}
    for split_name in ("train", "valid"):
        for item in manifest[split_name]:
            if item["source"] == "official":
                image_group[pathlib.Path(item["image"]).stem] = int(
                    item["group"]
                )
    parent = {group: group for group in image_group.values()}
    audit = json.loads(NEAR_DUPLICATE_AUDIT.read_text(encoding="utf-8"))
    for edge in audit["edges"]:
        first = pathlib.Path(edge["first"]).stem
        second = pathlib.Path(edge["second"]).stem
        first_root = find_group_root(parent, image_group[first])
        second_root = find_group_root(parent, image_group[second])
        parent[first_root] = second_root
    groups_by_image = {
        image: find_group_root(parent, group)
        for image, group in image_group.items()
    }
    return groups_by_image, len(set(groups_by_image.values()))


def make_classifier() -> sklearn.pipeline.Pipeline:
    """Creates the regularized balanced logistic regression (C=.01)."""
    return sklearn.pipeline.Pipeline([
        ("scale", sklearn.preprocessing.StandardScaler()),
        ("classifier", sklearn.linear_model.LogisticRegression(
            C=CLASSIFIER_C,
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
        )),
    ])


def f1(labels: Any, decision: Any) -> float:
    """Computes positive-class F1 including the no-positive convention."""
    true_positive = int(((labels == 1) & decision).sum())
    denominator = int((labels == 1).sum()) + int(decision.sum())
    return 2 * true_positive / denominator if denominator else 0.0


def bootstrap_delta(
    labels: Any,
    groups: Any,
    baseline: Any,
    candidate: Any,
    repetitions: int,
) -> dict[str, Any]:
    """Resamples whole corrected scenes with paired model decisions."""
    generator = np.random.default_rng(20261024)
    identifiers = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in identifiers]
    differences = []
    for _ in range(repetitions):
        chosen = generator.integers(len(members), size=len(members))
        indices = np.concatenate([members[index] for index in chosen])
        differences.append(
            f1(labels[indices], candidate[indices])
            - f1(labels[indices], baseline[indices]),
        )
    values = np.asarray(differences)
    return {
        "repetitions": repetitions,
        "unit": "corrected scene group, paired decisions",
        "f1_delta": f1(labels, candidate) - f1(labels, baseline),
        "f1_delta_95pct": np.quantile(values, [0.025, 0.975]).tolist(),
        "positive_fraction": float((values > 0).mean()),
    }


def summarize_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    decisions: np.ndarray,
    fold_results: list[Any],
) -> dict[str, Any]:
    """Summarizes pooled outer-fold results for one inference policy."""
    return {
        "panels": int(len(labels)),
        "hotspots": int(labels.sum()),
        "average_precision": float(
            sklearn.metrics.average_precision_score(labels, probabilities)
        ),
        "auroc": float(sklearn.metrics.roc_auc_score(labels, probabilities)),
        "pooled_f1": float(sklearn.metrics.f1_score(
            labels, decisions, zero_division=0)),
        "precision": float(sklearn.metrics.precision_score(
            labels, decisions, zero_division=0)),
        "recall": float(sklearn.metrics.recall_score(
            labels, decisions, zero_division=0)),
        "folds": fold_results,
    }


def training_fit(
    features: Any,
    labels: Any,
    groups: Any,
    available: Any,
) -> tuple[Any, Any]:
    """Calibrates only on outer-training scenes with explicit availability."""
    probability = np.zeros(len(labels))
    folds = sklearn.model_selection.GroupKFold(n_splits=4)
    for training, held in folds.split(features, labels, groups):
        classifier = make_classifier()
        classifier.fit(features[training], labels[training])
        probability[held] = classifier.predict_proba(features[held])[:, 1]
    probability[~available] = 0
    classifier = make_classifier()
    classifier.fit(features, labels)
    return classifier, probability


def evaluate(
    features: Any,
    labels: Any,
    groups: Any,
    available: Any,
) -> tuple[Any, Any, Any]:
    """Measures one fixed design on five fully held classifier scenes."""
    probability = np.zeros(len(labels))
    decision = np.zeros(len(labels), dtype=bool)
    metadata = []
    folds = sklearn.model_selection.GroupKFold(n_splits=5)
    for training, held in folds.split(features, labels, groups):
        classifier, inner = training_fit(
            features[training],
            labels[training],
            groups[training],
            available[training],
        )
        threshold = fit_anythermal_panel_judge.choose_threshold(
            labels[training],
            inner,
        )
        probability[held] = classifier.predict_proba(features[held])[:, 1]
        probability[held[~available[held]]] = 0
        decision[held] = probability[held] >= threshold
        metadata.append({
            "threshold": threshold,
            "groups": int(len(np.unique(groups[held]))),
            "panels": int(len(held)),
            "f1": f1(labels[held], decision[held]),
        })
    return (
        summarize_metrics(labels, probability, decision, metadata),
        probability,
        decision,
    )
