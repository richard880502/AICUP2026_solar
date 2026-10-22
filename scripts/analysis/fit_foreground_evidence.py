"""Tests paired full-canvas and foreground evidence with fixed scene folds.

Example:
    python -m scripts.analysis.fit_foreground_evidence --root EXPERIMENT

Fits the existing C0.1 logistic model on concatenated nine-feature views.
Only training scene OOF selects the threshold. Historical212 is reused
development, and classifier OOF does not remove detector background ancestry.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np

from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common


def paired_features(root: pathlib.Path) -> tuple[list[Any], np.ndarray]:
    """Rejects inconsistent annotations before joining the two views."""
    branches = []
    for arm in ("multiscale", "multiscale_foreground"):
        branches.append(hotspot_improvement_common.read(
            root / arm / "evaluation/official_features.json",
        ))
    if branches[0]["weights_sha256"] != branches[1]["weights_sha256"]:
        raise ValueError("Paired views must share detector weights")
    if branches[0].get("foreground", False) or not branches[1].get(
        "foreground",
        False,
    ):
        raise ValueError("Expected native and foreground preprocessing")
    native, cropped = [branch["rows"] for branch in branches]
    if len(native) != len(cropped):
        raise ValueError("Paired views have different panel counts")
    for first, second in zip(native, cropped):
        for field in ("image", "object", "label"):
            if first[field] != second[field]:
                raise ValueError(f"Paired panel mismatch: {field!r}")
    matrix = np.concatenate([
        fit_anythermal_panel_judge.feature_matrix(native),
        fit_anythermal_panel_judge.feature_matrix(cropped),
    ], axis=1)
    return native, matrix


def fit(root: pathlib.Path) -> None:
    """Saves the frozen paired-view classifier and held-scene metrics."""
    rows, matrix = paired_features(root)
    split = fit_anythermal_panel_judge.strict_partition(rows)
    truth = np.array([row["label"] for row in rows])
    training = split["train"]
    held = split["valid"]
    classifier, oof = fit_anythermal_panel_judge.training_predictions(
        matrix[training],
        truth[training],
        split["groups"][training],
        False,
    )
    absent = (matrix[:, 1] == 0) & (matrix[:, 10] == 0)
    oof[absent[training]] = 0
    threshold = fit_anythermal_panel_judge.choose_threshold(
        truth[training],
        oof,
    )
    scores = classifier.predict_proba(matrix)[:, 1]
    scores[absent] = 0
    report = {
        "scope": "Classifier-only OOF; historical212 development",
        "features": "native9 + foreground9; C0.1 balanced logistic",
        "zero_evidence": "zero probability only if both views have no box",
        "training_oof": fit_anythermal_panel_judge.classification_metrics(
            truth[training],
            oof,
            threshold,
        ),
        "validation": fit_anythermal_panel_judge.classification_metrics(
            truth[held],
            scores[held],
            threshold,
        ),
    }
    destination = root / "paired_foreground_judge"
    destination.mkdir(exist_ok=False)
    joblib.dump(classifier, destination / "judge.joblib")
    hotspot_improvement_common.write(destination / "report.json", report)
    print(report, flush=True)


def main() -> None:
    """Requires both completed official feature caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    fit(parser.parse_args().root)


if __name__ == "__main__":
    main()
