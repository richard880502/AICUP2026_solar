"""Adds an independent-calibration judge to completed manual-local arms.

Usage:
    python -m scripts.analysis.evaluate_manual_held_judge --root ARM

Keeps the original834-image OOF primary evaluation intact. This secondary
judge fits636 official images and calibrates on198 separate scene images.
Reuses the same frozen detector features, test geometry and native boxes.
"""

import argparse
import pathlib
from typing import Any

import joblib

from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_joint_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import anythermal_panel_candidate


PROTOCOL = evaluate_shared_update_ablation.PROTOCOL
BASELINE = evaluate_shared_update_ablation.BASELINE


def context(root: pathlib.Path) -> dict[str, Any]:
    """Requires completed primary evaluation and exact checkpoint identity."""
    primary = root / "evaluation"
    read = hotspot_improvement_common.read
    read(primary / "complete.json")
    features = read(primary / "official_features.json")
    audit = read(primary / "candidate_audit.json")
    digest = hotspot_improvement_common.digest(
        pathlib.Path(features["weights"]),
    )
    if not (
        digest == features["weights_sha256"] == audit["detector_sha256"]
    ):
        raise ValueError("Held classifier and primary detector identity differ")
    return {"features": features, "audit": audit, "digest": digest}


def export(root: pathlib.Path) -> dict[str, Any]:
    """Exports a separately calibrated candidate without any new inference."""
    source = context(root)
    destination = root / "held_judge_evaluation"
    destination.mkdir(exist_ok=False)
    classifier, report = fit_joint_panel_judge.fit_judge(
        source["features"]["rows"],
        hotspot_improvement_common.read(PROTOCOL),
    )
    matrix = fit_anythermal_panel_judge.feature_matrix(
        source["features"]["rows"],
    )
    probability = classifier.predict_proba(matrix)[:, 1]
    probability[matrix[:, 1] == 0] = 0
    report.update({
        "detector_weights": source["features"]["weights"],
        "detector_sha256": source["digest"],
        "features_reused_from_primary": True,
        "scenes": evaluate_shared_update_ablation.scene_report(
            source["features"]["rows"],
            probability,
            report["threshold"],
        ),
        "scope": (
            "Secondary predeclared calibration198, fixed last.pt. "
            "Encoder/head training excludes these source scenes; synthetic "
            "diagnostic views use them without gradients or checkpoint "
            "selection. Historical final212 is not a fresh holdout."
        ),
    })
    joblib.dump(classifier, destination / "judge.joblib")
    baseline = hotspot_improvement_common.read(BASELINE)
    submission, audit = anythermal_panel_candidate.apply_judge(
        baseline,
        source["audit"]["panel_scores"],
        classifier,
        report["threshold"],
        "研判為模組內部電性異常，導致局部發熱。",
    )
    path = evaluate_shared_update_ablation.save_candidate(
        baseline,
        submission,
        audit,
        destination,
    )
    write = hotspot_improvement_common.write
    audit.update({
        "official_format_exit": 0,
        "detector_sha256": source["digest"],
        "fresh_vlm_used": False,
        "test_predictions_reused_from_primary": True,
        "scope": "Secondary held-calibration judge; placeholder hotspot text",
    })
    write(destination / "candidate_audit.json", audit)
    write(destination / "judge_report.json", report)
    write(destination / "complete.json", {
        "candidate": str(path.resolve()),
        "hotspots": audit["selected_panels"],
        "threshold": report["threshold"],
        "final_development": report["final"],
        "fresh_vlm_used": False,
    })
    return {
        "threshold": report["threshold"],
        "hotspots": audit["selected_panels"],
    }


def main() -> None:
    """Writes the secondary model candidate in a distinct directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    options = parser.parse_args()
    print("HELD_JUDGE_COMPLETE", export(options.root), flush=True)


if __name__ == "__main__":
    main()
