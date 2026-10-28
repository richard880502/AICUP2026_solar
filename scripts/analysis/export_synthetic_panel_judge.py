"""Exports research panel decisions from a frozen synthetic-augmented judge.

Example:
    python -m scripts.analysis.export_synthetic_panel_judge --help

Recomputes every test feature from cached local boxes and checks it against
the original detector audit. Preserves scored EO and crack content. Reasons
are placeholders: this output requires a separate frozen VLM-text pass before
being offered for upload. No test-specific threshold or polygon edits occur.
"""

import argparse
import copy
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from pvdefect import cli
from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import anythermal_panel_candidate


def panel_identity(row: Any) -> tuple[Any, Any, Any]:
    """Returns the stable unique panel and every original member index."""
    return row["image"], row["object"], row["members"]


def frozen_inputs(options: Any) -> tuple[Any, Any, Any]:
    """Requires the original audit, raw features and detector to agree."""
    read = hotspot_improvement_common.read
    report = read(options.judge / "complete.json")
    old = read(options.root / "evaluation/candidate_audit.json")
    weights = options.root / "detector/last.pt"
    if report["weights_sha256"] != hotspot_improvement_common.digest(weights):
        raise ValueError("Judge and actual detector weights differ")
    if old["detector_sha256"] != report["weights_sha256"]:
        raise ValueError("Original test audit and judge weights differ")
    baseline = read(options.geometry)
    scored = read(options.scored)
    if set(baseline) != set(scored):
        raise ValueError("Geometry and scored image identities differ")
    for key in baseline:
        if "/EO/" in key:
            baseline[key] = copy.deepcopy(scored[key])
        elif [obj for obj in baseline[key] if obj["label"] == "crack"] != [
            obj for obj in scored[key] if obj["label"] == "crack"
        ]:
            raise ValueError(f"Reference crack predictions differ for {key!r}")
    rows = anythermal_panel_candidate.collect_features(
        baseline,
        options.root / "evaluation/raw_detector",
    )
    if list(map(panel_identity, rows)) != list(map(
        panel_identity, old["panel_scores"],
    )):
        raise ValueError("Unique test panel identities or membership differ")
    if not np.array_equal(
        fit_anythermal_panel_judge.feature_matrix(rows),
        fit_anythermal_panel_judge.feature_matrix(old["panel_scores"]),
    ):
        raise ValueError("Recomputed test features differ from detector audit")
    return baseline, rows, report


def run(options: Any) -> None:
    """Writes model decisions and validates the exact serialized artifact."""
    baseline, rows, report = frozen_inputs(options)
    classifier = joblib.load(options.judge / "judge.joblib")
    candidate, audit = anythermal_panel_candidate.apply_judge(
        baseline,
        rows,
        classifier,
        report["threshold"],
        "研判為模組內部電性異常，導致局部發熱。",
    )
    evaluate_shared_update_ablation.audit_geometry(
        baseline,
        candidate,
        audit["duplicates"],
    )
    options.output.mkdir(parents=True, exist_ok=False)
    destination = options.output / "candidate_model.json"
    hotspot_improvement_common.write(destination, candidate)
    evaluate_shared_update_ablation.check_format(destination, options.output)
    audit.update({
        "detector_sha256": report["weights_sha256"],
        "candidate_sha256": hotspot_improvement_common.digest(destination),
        "judge_sha256": hotspot_improvement_common.digest(
            options.judge / "judge.joblib",
        ),
        "geometry_sha256": hotspot_improvement_common.digest(options.geometry),
        "scored_sha256": hotspot_improvement_common.digest(options.scored),
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "official_format_exit": 0,
        "fresh_vlm_used": False,
        "scope": "Research model decisions; placeholder hotspot reasons",
    })
    hotspot_improvement_common.write(
        options.output / "candidate_audit.json",
        audit,
    )
    print("SYNTHETIC_JUDGE_EXPORT_COMPLETE", str(destination), flush=True)


def main() -> None:
    """Requires explicit frozen model, geometry and scored references."""
    parser = argparse.ArgumentParser(description=__doc__)
    torch.set_num_threads(1)
    cli.add_required_paths(
        parser,
        ("--root", "--judge", "--geometry", "--scored", "--output"),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
