"""Compares fixed best and crop-fusion decisions on aligned development rows.

Usage:
    python -m scripts.analysis.compare_best_crop_union --root EXP --best BEST

Individual thresholds come from original training OOF predictions. Neither
historical212 labels nor test counts select a new operating point.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import sklearn.metrics

from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_field_crop_fusion
from scripts.analysis import hotspot_improvement_common


def decision_metrics(truth: Any, selected: Any) -> dict[str, Any]:
    """Reports whole-panel counts and binary decision metrics."""
    return {
        "selected": int(selected.sum()),
        "tp": int((truth & selected).sum()),
        "fp": int((~truth & selected).sum()),
        "fn": int((truth & ~selected).sum()),
        "precision": float(sklearn.metrics.precision_score(
            truth, selected, zero_division=0,
        )),
        "recall": float(sklearn.metrics.recall_score(
            truth, selected, zero_division=0,
        )),
        "f1": float(sklearn.metrics.f1_score(
            truth, selected, zero_division=0,
        )),
    }


def load_models(root: pathlib.Path, best: pathlib.Path) -> dict[str, Any]:
    """Rejects changed panel identities and loads frozen evidence blocks."""
    read = hotspot_improvement_common.read
    paths = {
        "old": best / "official_features.json",
        "field": root / "multiscale/evaluation/official_features.json",
        "crop": root / "panel_crop_official/multiscale/official_features.json",
    }
    sources = {name: read(path) for name, path in paths.items()}
    old = sources["old"]
    identities = list(map(fit_field_crop_fusion.identity, old["rows"]))
    for source in (sources["field"], sources["crop"]):
        if identities != list(map(
            fit_field_crop_fusion.identity, source["rows"],
        )):
            raise ValueError("Official panel identities differ")
    old_x = fit_anythermal_panel_judge.feature_matrix(old["rows"])
    field_x = fit_anythermal_panel_judge.feature_matrix(
        sources["field"]["rows"],
    )
    crop_x = fit_anythermal_panel_judge.feature_matrix(sources["crop"]["rows"])
    fusion_root = root / "panel_crop_official/fusion"
    models = {
        "best": {
            "x": old_x,
            "evidence": old_x[:, 1] > 0,
            "path": best / "fit_anythermal_panel_judge.joblib",
            "threshold": read(best / "judge_report.json")[
                "training_oof"
            ]["threshold"],
        },
        "fusion18": {
            "x": np.concatenate((field_x, crop_x), axis=1),
            "evidence": (field_x[:, 1] > 0) | (crop_x[:, 1] > 0),
            "path": fusion_root / "fit_anythermal_panel_judge.joblib",
            "threshold": read(fusion_root / "complete.json")["threshold"],
        },
    }
    split = fit_anythermal_panel_judge.strict_partition(old["rows"])
    truth = np.array([row["label"] for row in old["rows"]])
    return {
        "models": models,
        "split": split,
        "truth": truth,
        "paths": tuple(paths.values()),
    }


def predict(data: dict[str, Any]) -> dict[str, Any]:
    """Reproduces saved thresholds before comparing held decisions."""
    split = data["split"]
    truth = data["truth"]
    selections: dict[str, dict[str, Any]] = {
        "scene5_oof": {},
        "historical212": {},
    }
    for name, model in data["models"].items():
        features = model["x"]
        evidence = model["evidence"]
        classifier = joblib.load(model["path"])
        valid = split["valid"]
        probability = classifier.predict_proba(features[valid])[:, 1]
        probability[~evidence[valid]] = 0
        selections["historical212"][name] = (
            probability >= model["threshold"]
        )
        train = split["train"]
        _, oof = fit_anythermal_panel_judge.training_predictions(
            features[train],
            truth[train],
            split["groups"][train],
            False,
        )
        oof[~evidence[train]] = 0
        reproduced = fit_anythermal_panel_judge.choose_threshold(
            truth[train], oof,
        )
        if not np.isclose(reproduced, model["threshold"]):
            raise ValueError(f"{name} OOF threshold does not reproduce")
        selections["scene5_oof"][name] = oof >= model["threshold"]
    return selections


def compare(root: pathlib.Path, best: pathlib.Path) -> dict[str, Any]:
    """Reports fixed unions without choosing an operating point on test."""
    data = load_models(root, best)
    split = data["split"]
    report: dict[str, Any] = {
        "scope": "Reused development; fixed thresholds; no test fitting",
        "results": {},
        "sources": {},
    }
    for partition, selected in predict(data).items():
        indices = split["train" if partition == "scene5_oof" else "valid"]
        actual = data["truth"][indices].astype(bool)
        selected["union"] = selected["best"] | selected["fusion18"]
        selected["intersection"] = selected["best"] & selected["fusion18"]
        metrics = {}
        for name, mask in selected.items():
            metrics[name] = decision_metrics(actual, mask)
        added = selected["fusion18"] & ~selected["best"]
        metrics["fusion_additions"] = decision_metrics(actual, added)
        report["results"][partition] = metrics
    for path in data["paths"]:
        report["sources"][str(path)] = hotspot_improvement_common.digest(path)
    for name, model in data["models"].items():
        report["sources"][name] = {
            "judge_sha256": hotspot_improvement_common.digest(model["path"]),
            "threshold": model["threshold"],
        }
    return report


def main() -> None:
    """Writes a private comparison without exporting any new test decisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--best", type=pathlib.Path, required=True)
    options = parser.parse_args()
    report = compare(options.root, options.best)
    destination = (
        options.root / "panel_crop_official/fusion/best_union_validation.json"
    )
    hotspot_improvement_common.write(destination, report)
    print(report["results"], flush=True)


if __name__ == "__main__":
    main()
