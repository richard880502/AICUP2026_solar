"""Evaluates manual-local training using the old nine-feature judge recipe.

Usage:
    python -m scripts.analysis.evaluate_manual_local_hotspots --root ARM

Uses fixed last.pt, official834 grouped5-fold classifier OOF, and historical
final212. Detector fit backgrounds overlap classifier fit ancestry, so OOF
does not certify end-to-end independence. No test-count threshold tuning.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common


def fit_judge(root: pathlib.Path, features: pathlib.Path) -> tuple[Any, Any]:
    """Uses the original834/212 partitions and fixed logistic C0.1."""
    source = hotspot_improvement_common.read(features)
    rows = source["rows"]
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    split = fit_anythermal_panel_judge.strict_partition(rows)
    classifier, report, _ = fit_anythermal_panel_judge.fit_model(
        matrix,
        np.array([row["label"] for row in rows]),
        split,
    )
    probability = classifier.predict_proba(matrix)[:, 1]
    probability[matrix[:, 1] == 0] = 0
    report.update({
        "detector_weights": source["weights"],
        "detector_sha256": source["weights_sha256"],
        "feature_columns": fit_anythermal_panel_judge.FEATURE_COLUMNS,
        "scenes": evaluate_shared_update_ablation.scene_report(
            rows,
            probability,
            report["training_oof"]["threshold"],
        ),
        "scope": (
            "Historical final212, never used as synthetic backgrounds. "
            "Classifier-only OOF: fit636 background ancestry seen by detector."
        ),
    })
    joblib.dump(classifier, root / "judge.joblib")
    hotspot_improvement_common.write(root / "judge_report.json", report)
    return classifier, report


def export(root: pathlib.Path, options: Any) -> None:
    """Writes whole-panel predictions from exact frozen model evidence."""
    destination = root / "evaluation"
    destination.mkdir(exist_ok=False)
    evaluate_shared_update_ablation.official_rows(options, destination)
    classifier, report = fit_judge(
        destination,
        destination / "official_features.json",
    )
    predictions = evaluate_shared_update_ablation.raw_predictions(
        options,
        destination,
    )
    baseline = hotspot_improvement_common.read(pathlib.Path(
        "outputs/experiments/india_full_20261020/"
        "original_geometry_best_known_text.json",
    ))
    candidate, audit = evaluate_shared_update_ablation.classify_panels(
        baseline,
        predictions,
        classifier,
        report["training_oof"]["threshold"],
    )
    path = evaluate_shared_update_ablation.save_candidate(
        baseline,
        candidate,
        audit,
        destination,
    )
    audit.update({
        "official_format_exit": 0,
        "fresh_vlm_used": False,
        "detector_sha256": report["detector_sha256"],
        "scope": "Research model candidate; placeholder hotspot text",
    })
    hotspot_improvement_common.write(
        destination / "candidate_audit.json",
        audit,
    )
    hotspot_improvement_common.write(destination / "complete.json", {
        "candidate": str(path.resolve()),
        "hotspots": audit["selected_panels"],
        "validation": report["validation"],
        "fresh_vlm_used": False,
    })
    print("MANUAL_LOCAL_EVALUATION_COMPLETE", str(path), flush=True)


def main() -> None:
    """Requires terminal training and the fixed final checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--tiles", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(3)
    complete = hotspot_improvement_common.read(
        options.root / "detector/complete.json",
    )
    if complete["epoch"] != 15 or not complete["encoder_unchanged"]:
        raise ValueError("Expected15 complete epochs and unchanged encoder")
    options.weights = options.root / "detector/last.pt"
    options.features = None
    options.predictions = None
    export(options.root, options)


if __name__ == "__main__":
    main()
