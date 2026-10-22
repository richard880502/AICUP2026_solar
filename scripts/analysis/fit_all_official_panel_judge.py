"""Fits the proven nine-feature judge on all 1,046 labeled train images.

Usage:
    python -m scripts.analysis.fit_all_official_panel_judge \
        --features FEATURES --output JUDGE

Scene-group five-fold out-of-fold predictions set the threshold. Every
labeled image participates in fitting the final Logistic Regression.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np

from pvdefect import cli
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common


def fit(features_path: pathlib.Path) -> tuple[Any, dict[str, Any]]:
    """Fits on all official labels after full-set scene-group OOF scoring."""
    source = hotspot_improvement_common.read(features_path)
    rows = source["rows"]
    split = fit_anythermal_panel_judge.strict_partition(rows)
    if len(set(row["image"] for row in rows)) != 1046:
        raise ValueError("Expected all 1,046 official labeled train images")
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    classifier, oof = fit_anythermal_panel_judge.training_predictions(
        matrix,
        truth,
        split["groups"],
        False,
    )
    oof[matrix[:, 1] == 0] = 0
    threshold = fit_anythermal_panel_judge.choose_threshold(truth, oof)
    report = {
        "weights_sha256": source["weights_sha256"],
        "threshold": threshold,
        "official_images": 1046,
        "official_panels": len(rows),
        "positive_panels": int(truth.sum()),
        "oof_folds": 5,
        "oof_groups": len(np.unique(split["groups"])),
        "oof": fit_anythermal_panel_judge.classification_metrics(
            truth,
            oof,
            threshold,
        ),
        "fit_scope": "All official labeled images; grouped five-fold OOF",
        "features": list(fit_anythermal_panel_judge.FEATURE_COLUMNS),
        "source_features_sha256": hotspot_improvement_common.digest(
            features_path,
        ),
        "detector_scope": (
            "Frozen local hotspot detector; official panel labels train judge"
        ),
    }
    return classifier, report


def main() -> None:
    """Saves a full-set model and its OOF-only decision threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--features", "--output"))
    options = parser.parse_args()
    classifier, report = fit(options.features)
    options.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, options.output / "judge.joblib")
    hotspot_improvement_common.write(
        options.output / "complete.json",
        report,
    )
    print("ALL_OFFICIAL_JUDGE_COMPLETE", report["oof"], flush=True)


if __name__ == "__main__":
    main()
