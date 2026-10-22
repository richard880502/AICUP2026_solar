"""Exports whole-panel fusion decisions without changing geometry or EO.

Example:
    python -m scripts.analysis.export_field_crop_fusion --help

Test crop labels must be null. Native and crop representatives/members align
before feature concatenation. The training-OOF threshold remains fixed.
Cause text is a placeholder pending the separate frozen VLM-text pipeline.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np

from pvdefect import cli
from scripts.analysis import deduplicate_hotspots
from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import export_synthetic_panel_judge
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import anythermal_panel_candidate


def probabilities(
    rows: Any,
    crops: Any,
    report: Any,
    judge: pathlib.Path,
) -> Any:
    """Checks test alignment and applies the exact two-block evidence gate."""
    if crops["weights_sha256"] != report["weights_sha256"]:
        raise ValueError("Test crop features and fusion detector differ")
    if any(row.get("label") is not None for row in crops["rows"]):
        raise ValueError("Test crop labels must remain unknown")
    identity = export_synthetic_panel_judge.panel_identity
    if list(map(identity, rows)) != list(map(identity, crops["rows"])):
        raise ValueError("Field and crop test panel membership differs")
    field_x = fit_anythermal_panel_judge.feature_matrix(rows)
    crop_x = fit_anythermal_panel_judge.feature_matrix(crops["rows"])
    classifier = joblib.load(judge)
    scores = classifier.predict_proba(np.concatenate((field_x, crop_x), axis=1))
    scores = scores[:, 1]
    scores[(field_x[:, 1] == 0) & (crop_x[:, 1] == 0)] = 0
    if not np.isfinite(scores).all():
        raise ValueError("Fusion test probabilities are nonfinite")
    return scores


def selected_panels(
    baseline: Any,
    rows: Any,
    scores: Any,
    threshold: float,
) -> Any:
    """Uses whole original panel polygons, then the existing .9 deduplicator."""
    candidate = anythermal_panel_candidate.reset_ir(baseline)
    for row, score in zip(rows, scores):
        row["probability"] = float(score)
        if score < threshold:
            continue
        for member in row["members"]:
            obj = candidate[row["image"]][member]
            obj["label"] = "hotspot"
            obj["reason"] = "研判為模組內部電性異常，導致局部發熱。"
    return deduplicate_hotspots.deduplicate(candidate)


def hotspot_count(candidate: Any) -> int:
    """Counts final serialized hotspot objects after duplicate removal."""
    count = 0
    for objects in candidate.values():
        count += sum(obj["label"] == "hotspot" for obj in objects)
    return count


def run(options: Any) -> None:
    """Audits and writes one research candidate without replacing best."""
    baseline, rows, report = export_synthetic_panel_judge.frozen_inputs(options)
    protocol = hotspot_improvement_common.read(options.crops / "protocol.json")
    if protocol["geometry_sha256"] != hotspot_improvement_common.digest(
        options.geometry,
    ):
        raise ValueError("Crop geometry differs from export reference")
    crops = hotspot_improvement_common.read(
        options.crops / "test_features.json",
    )
    scores = probabilities(rows, crops, report, options.judge / "judge.joblib")
    candidate, duplicates = selected_panels(
        baseline, rows, scores, report["threshold"],
    )
    evaluate_shared_update_ablation.audit_geometry(
        baseline, candidate, duplicates,
    )
    options.output.mkdir(parents=True, exist_ok=False)
    path = options.output / "candidate_model.json"
    hotspot_improvement_common.write(path, candidate)
    evaluate_shared_update_ablation.check_format(path, options.output)
    hotspot_improvement_common.write(options.output / "candidate_audit.json", {
        "threshold": report["threshold"],
        "selected_unique_panels": int((scores >= report["threshold"]).sum()),
        "hotspots": hotspot_count(candidate),
        "duplicates": duplicates,
        "panel_scores": rows,
        "candidate_sha256": hotspot_improvement_common.digest(path),
        "judge_sha256": hotspot_improvement_common.digest(
            options.judge / "judge.joblib",
        ),
        "test_crop_sha256": hotspot_improvement_common.digest(
            options.crops / "test_features.json",
        ),
        "geometry_sha256": hotspot_improvement_common.digest(options.geometry),
        "scored_sha256": hotspot_improvement_common.digest(options.scored),
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "fresh_vlm_used": False,
        "official_format_exit": 0,
        "scope": "Research whole-panel fusion; placeholder hotspot text",
    })
    print("FIELD_CROP_EXPORT_COMPLETE", str(path), flush=True)


def main() -> None:
    """Requires complete frozen field/crop evidence and scored EO reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, (
        "--root", "--judge", "--geometry", "--scored", "--crops", "--output",
    ))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
