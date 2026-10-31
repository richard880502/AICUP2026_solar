"""Tests peer and robust features inside the hybrid3 cross-fit gray judge.

Usage:
    python -m scripts.analysis.evaluate_crossfit_peer --roots A B C D \
        --protocol PROTOCOL.json --features official_features.json \
        --peer-cache peer_cache.npz --robust-cache robust_cache.npz \
        --output DIR

Every official training panel keeps the nine detector features of the
cross-fit model that never saw its image, exactly as build_crossfit_hybrid
does. Peer and robust features come from image pixels only, so they need no
cross-fitting. The same fixed judge (build_crossfit_hybrid's C=0.1 balanced
logistic regression, panels without detections forced to zero) is scored with
corrected scene-group nested CV, thresholds chosen on inner folds only. Each
seed set is scored alone, and all four are combined by averaging logits as
the submission builder does. No test image or label is used.
"""

import argparse
import json
import pathlib
from typing import Any

import numpy as np
import sklearn.metrics
import sklearn.model_selection

from pvdefect import cli
from scripts.analysis import fit_anythermal_panel_judge as judge
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import peer_study_common

FOLDS = 5


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1 / (1 + np.exp(-logits))


def logit(probability: np.ndarray) -> np.ndarray:
    """Clipped log-odds, as used for every average in the builder."""
    clipped = np.clip(probability, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def clean_native(root: pathlib.Path, fold_of: dict[str, int],
                 keys: list[tuple[str, int]]) -> np.ndarray:
    """Native nine features from the fold model blind to each image."""
    clean = np.zeros((len(keys), len(judge.FEATURE_COLUMNS)))
    for fold in range(FOLDS):
        rows = {
            (row["image"], row["object"]): row
            for row in hotspot_improvement_common.read(
                root / f"fold{fold}/evaluation/official_features.json",
            )["rows"]
        }
        held = [i for i, key in enumerate(keys) if fold_of[key[0]] == fold]
        clean[held] = judge.feature_matrix([rows[keys[i]] for i in held])
    return clean


def nested(  # pylint: disable=too-many-locals
        matrices: list[np.ndarray], labels: np.ndarray,
           groups: np.ndarray, available: np.ndarray) -> tuple[Any, Any]:
    """Outer scene-group CV; inner folds choose the threshold.

    Several matrices (one per seed set) are fitted separately and combined
    by averaging logits, both for the threshold and for the held scenes.
    """
    probability = np.zeros(len(labels))
    decision = np.zeros(len(labels), dtype=bool)
    outer = sklearn.model_selection.GroupKFold(n_splits=FOLDS)
    for training, held in outer.split(matrices[0], labels, groups):
        inner_logits, held_logits = [], []
        for matrix in matrices:
            inner = np.zeros(len(training))
            folds = sklearn.model_selection.GroupKFold(n_splits=4)
            for fit, check in folds.split(training, groups=groups[training]):
                classifier = judge.make_classifier()
                classifier.fit(matrix[training][fit], labels[training][fit])
                inner[check] = classifier.predict_proba(
                    matrix[training][check])[:, 1]
            inner[~available[training]] = 0
            classifier = judge.make_classifier()
            classifier.fit(matrix[training], labels[training])
            scores = classifier.predict_proba(matrix[held])[:, 1]
            scores[~available[held]] = 0
            inner_logits.append(logit(inner))
            held_logits.append(logit(scores))
        threshold = judge.choose_threshold(
            labels[training], sigmoid(np.mean(inner_logits, axis=0)))
        probability[held] = sigmoid(np.mean(held_logits, axis=0))
        decision[held] = probability[held] >= threshold
    return probability, decision


def f1(labels: np.ndarray, decision: np.ndarray) -> float:
    """Positive-class F1."""
    return peer_study_common.f1(labels, decision)


def run(options: Any) -> None:
    # pylint: disable=too-many-locals
    """Scores every design per seed set and for the four-set ensemble."""
    fold_of = hotspot_improvement_common.read(options.protocol)["fold_of"]
    source = hotspot_improvement_common.read(options.features)["rows"]
    index = {(row["image"], row["object"]): i for i, row in enumerate(source)}
    keys = sorted(key for key in index if key[0] in fold_of)
    order = [index[key] for key in keys]
    labels = np.array([source[i]["label"] for i in order])
    peer = np.load(options.peer_cache)["peer"][order]
    robust = np.load(options.robust_cache)["robust"][order]
    mapping, count = peer_study_common.corrected_groups()
    groups = np.array([mapping[key[0]] for key in keys])
    natives = [clean_native(root, fold_of, keys) for root in options.roots]
    available = natives[0][:, 1] != 0
    designs = {
        "native9": list(natives),
        "native_peer12": [np.concatenate([n, peer], axis=1) for n in natives],
        "native_robust13": [np.concatenate([n, robust], axis=1)
                            for n in natives],
        "native_peer_robust25": [np.concatenate([n, peer, robust], axis=1)
                                 for n in natives],
    }
    options.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "panels": len(keys), "hotspots": int(labels.sum()),
        "groups": count, "per_seed_f1": {}, "ensemble": {}, "bootstrap": {}}
    decisions: dict[str, Any] = {}
    for name, matrices in designs.items():
        report["per_seed_f1"][name] = []
        for matrix in matrices:
            probability, decision = nested([matrix], labels, groups, available)
            report["per_seed_f1"][name].append(round(f1(labels, decision), 4))
        probability, decision = nested(matrices, labels, groups, available)
        decisions[name] = decision
        precision = (float((labels[decision] == 1).mean())
                     if decision.any() else 0.0)
        report["ensemble"][name] = {
            "pooled_f1": round(f1(labels, decision), 4),
            "precision": round(precision, 4),
            "recall": round(float(decision[labels == 1].mean()), 4),
            "selected": int(decision.sum()),
            "average_precision": round(float(
                sklearn.metrics.average_precision_score(
                    labels, probability)), 4),
            "auroc": round(float(
                sklearn.metrics.roc_auc_score(labels, probability)), 4),
        }
        np.savez_compressed(options.output / f"oof_{name}.npz",
                            probability=probability, decision=decision)
        print("CROSSFIT_PEER", name, report["per_seed_f1"][name],
              report["ensemble"][name], flush=True)
    for name in designs:
        if name != "native9":
            report["bootstrap"][f"{name}_vs_native9"] = (
                peer_study_common.bootstrap_delta(
                    labels, groups, decisions["native9"], decisions[name],
                    1999))
    (options.output / "complete.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")


def main() -> None:
    """Parses seed roots, protocol and cached features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=pathlib.Path, nargs="+", required=True)
    cli.add_required_paths(parser, ("--protocol", "--features", "--peer-cache",
                                    "--robust-cache", "--output"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
