"""Combines fixed old and new local-detector evidence in18 features.

Usage:
    python -m scripts.analysis.fit_manual_paired_judge --root ARM

Preserves the scored parent's nine statistics and adds nine from a completed
new detector. Fits fixed C0.05 judges under both predeclared splits. Halving C
keeps duplicated-parent18 comparable with the original parent's C0.1 recipe.
No image IDs enter the classifier and no box union or test-count tuning runs.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import sklearn.model_selection

from scripts.analysis import evaluate_shared_update_ablation
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_joint_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import deduplicate_hotspots
from scripts.pipeline import anythermal_panel_candidate


PARENT = pathlib.Path(
    "outputs/experiments/shared_update_ablation_20261021/"
    "A0/fixed_last_evaluation",
)
PROTOCOL = evaluate_shared_update_ablation.PROTOCOL
BASELINE = evaluate_shared_update_ablation.BASELINE
PAIRED_C = 0.05


def make_classifier() -> Any:
    """Balances the doubled feature count without tuning on test images."""
    classifier = fit_anythermal_panel_judge.make_classifier()
    classifier.set_params(classifier__C=PAIRED_C)
    return classifier


def paired_features(parent: list[Any], child: list[Any]) -> dict[str, Any]:
    """Aligns actual panel identities before computing two sets of ranks."""
    mapping = {(row["image"], row["object"]): row for row in parent}
    if len(mapping) != len(parent) or len(parent) != len(child):
        raise ValueError("Parent/child panel coverage or identity differs")
    aligned = []
    seen = set()
    for row in child:
        identity = (row["image"], row["object"])
        if identity in seen or identity not in mapping:
            raise ValueError(f"Duplicate or unknown panel {identity!r}")
        seen.add(identity)
        previous = mapping[identity]
        if previous.get("label") != row.get("label"):
            raise ValueError(f"Parent/child labels differ for {identity!r}")
        if previous.get("members") != row.get("members"):
            raise ValueError(f"Panel geometry groups differ for {identity!r}")
        aligned.append(previous)
    matrix = np.concatenate([
        fit_anythermal_panel_judge.feature_matrix(aligned),
        fit_anythermal_panel_judge.feature_matrix(child),
    ], axis=1)
    if not np.isfinite(matrix).all():
        raise ValueError("Paired feature matrix contains nonfinite values")
    return {
        "matrix": matrix,
        "present": (matrix[:, 1] > 0) | (matrix[:, 10] > 0),
        "rows": child,
    }


def masked_probability(
    classifier: Any,
    pair: dict[str, Any],
) -> np.ndarray:
    """Allows new-only detections and rejects panels with neither signal."""
    probability = classifier.predict_proba(pair["matrix"])[:, 1]
    probability[~pair["present"]] = 0
    return probability


def fit_oof(pair: Any) -> tuple[Any, Any]:
    """Uses the original834 grouped5-fold threshold with18 fixed features."""
    split = fit_anythermal_panel_judge.strict_partition(pair["rows"])
    truth = np.array([row["label"] for row in pair["rows"]])
    training = split["train"]
    classifier = make_classifier()
    oof = sklearn.model_selection.cross_val_predict(
        classifier,
        pair["matrix"][training],
        truth[training],
        groups=split["groups"][training],
        cv=sklearn.model_selection.GroupKFold(n_splits=5),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    classifier.fit(pair["matrix"][training], truth[training])
    oof[~pair["present"][training]] = 0
    threshold = fit_anythermal_panel_judge.choose_threshold(
        truth[training],
        oof,
    )
    probability = masked_probability(classifier, pair)
    metrics = fit_anythermal_panel_judge.classification_metrics
    validation = split["valid"]
    return classifier, {
        "threshold": threshold,
        "threshold_source": "training834 grouped5-fold classifier OOF",
        "training_oof": metrics(truth[training], oof, threshold),
        "validation": metrics(
            truth[validation],
            probability[validation],
            threshold,
        ),
    }


def fit_held(pair: Any) -> tuple[Any, Any]:
    """Uses fit636 and separate calibration198 without upstream OOF claims."""
    indices = fit_joint_panel_judge.partition_indices(
        pair["rows"],
        hotspot_improvement_common.read(PROTOCOL),
    )
    labels = np.array([row["label"] for row in pair["rows"]])
    classifier = make_classifier()
    classifier.fit(pair["matrix"][indices["fit"]], labels[indices["fit"]])
    probability = masked_probability(classifier, pair)
    threshold = fit_joint_panel_judge.calibration_threshold(
        labels[indices["calibration"]],
        probability[indices["calibration"]],
    )
    report = {
        "threshold": threshold,
        "threshold_source": "separate calibration198 scene images",
    }
    report.update(fit_joint_panel_judge.partition_metrics(
        labels,
        probability,
        indices,
        threshold,
    ))
    return classifier, report


def context(root: pathlib.Path) -> dict[str, Any]:
    """Pins both model identities and reuses only completed primary features."""
    read = hotspot_improvement_common.read
    primary = root / "evaluation"
    read(primary / "complete.json")
    parent = read(PARENT / "official_features.json")
    child = read(primary / "official_features.json")
    parent_test = read(PARENT / "candidate_audit.json")
    child_test = read(primary / "candidate_audit.json")
    for source, audit in ((parent, parent_test), (child, child_test)):
        digest = hotspot_improvement_common.digest(
            pathlib.Path(source["weights"]),
        )
        if (
            digest != source["weights_sha256"]
            or digest != audit["detector_sha256"]
        ):
            raise ValueError("Paired judge detector digest differs from source")
    return {
        "official": paired_features(parent["rows"], child["rows"]),
        "test": paired_features(
            parent_test["panel_scores"],
            child_test["panel_scores"],
        ),
        "parent_sha256": parent["weights_sha256"],
        "child_sha256": child["weights_sha256"],
    }


def apply_probability(
    baseline: Any,
    pair: Any,
    probability: np.ndarray,
    threshold: float,
) -> tuple[Any, Any]:
    """Relabels existing panel polygons from paired detector evidence."""
    if not 0 < threshold <= 1:
        raise ValueError(
            f"No positive supported decision threshold {threshold!r}",
        )
    if probability.shape != (len(pair["rows"]),):
        raise ValueError("Panel probabilities differ from the feature coverage")
    if not np.isfinite(probability).all():
        raise ValueError("Panel probabilities contain nonfinite values")
    result = anythermal_panel_candidate.reset_ir(baseline)
    selected = 0
    for row, score, present in zip(pair["rows"], probability, pair["present"]):
        row["probability"] = float(score)
        if score < threshold or not present:
            continue
        selected += 1
        for index in row["members"]:
            result[row["image"]][index]["label"] = "hotspot"
            result[row["image"]][index]["reason"] = (
                "研判為模組內部電性異常，導致局部發熱。"
            )
    cleaned, duplicates = deduplicate_hotspots.deduplicate(result)
    return cleaned, {
        "threshold": threshold,
        "selected_panels": selected,
        "duplicates": duplicates,
        "panel_scores": pair["rows"],
    }


def export(root: pathlib.Path, source: Any, mode: str) -> None:
    """Writes separate primary and held-calibration paired-judge candidates."""
    destination = root / f"paired_judge_{mode}"
    destination.mkdir(exist_ok=False)
    classifier, report = (
        fit_oof(source["official"]) if mode == "oof"
        else fit_held(source["official"])
    )
    report.update({
        "parent_sha256": source["parent_sha256"],
        "child_sha256": source["child_sha256"],
        "features": "parent9 then child9; C0.05 balanced logistic",
        "scope": (
            "Historical development, no test tuning. Child fit background "
            "ancestry means classifier OOF is not end-to-end OOF."
        ),
        "scenes": evaluate_shared_update_ablation.scene_report(
            source["official"]["rows"],
            masked_probability(classifier, source["official"]),
            report["threshold"],
        ),
    })
    baseline = hotspot_improvement_common.read(BASELINE)
    candidate, panel_audit = apply_probability(
        baseline,
        source["test"],
        masked_probability(classifier, source["test"]),
        report["threshold"],
    )
    path = evaluate_shared_update_ablation.save_candidate(
        baseline,
        candidate,
        panel_audit,
        destination,
    )
    write = hotspot_improvement_common.write
    joblib.dump(classifier, destination / "judge.joblib")
    write(destination / "judge_report.json", report)
    write(destination / "candidate_audit.json", {
        **panel_audit,
        "official_format_exit": 0,
        "fresh_vlm_used": False,
        "test_predictions_reused": True,
    })
    write(destination / "complete.json", {
        "candidate": str(path.resolve()),
        "threshold": report["threshold"],
        "hotspots": panel_audit["selected_panels"],
        "development": report.get("validation", report.get("final")),
    })
    print(
        "PAIRED_JUDGE_COMPLETE",
        mode,
        panel_audit["selected_panels"],
        flush=True,
    )


def main() -> None:
    """Uses exact frozen features; no new detector training or inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    options = parser.parse_args()
    source = context(options.root)
    for mode in ("oof", "held"):
        export(options.root, source, mode)


if __name__ == "__main__":
    main()
