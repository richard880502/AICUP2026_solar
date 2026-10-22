"""Fits nine-feature judges using official and synthetic panel labels.

Example:
    python -m scripts.analysis.fit_synthetic_panel_judge --help

The frozen detector supplies all evidence. Synthetic fit backgrounds share
official scene folds. Calibration scenes never contribute synthetic fit rows
or threshold selection. The native class prior is preserved within each
source; an explicit synthetic mass controls its contribution.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from pvdefect import cli
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import synthetic_panel_stress


def source_weights(
    truth: np.ndarray,
    source: np.ndarray,
    synthetic_mass: float = 0.5,
) -> np.ndarray:
    """Preserves native class mass with an explicit synthetic contribution."""
    if not 0 < synthetic_mass < 1:
        raise ValueError("Synthetic mass must be strictly between zero and one")
    weights = np.zeros(len(truth), dtype=float)
    for label in (0, 1):
        native_count = int(np.sum((truth == label) & (source == 0)))
        if native_count == 0:
            raise ValueError("Native fold must contain both classes")
        for origin in (0, 1):
            selected = (truth == label) & (source == origin)
            if not selected.any():
                raise ValueError("Each source must contain both classes")
            fraction = synthetic_mass if origin else 1 - synthetic_mass
            weights[selected] = fraction * native_count / selected.sum()
    return weights


def fit_classifier(data: dict[str, Any], selected: np.ndarray) -> Any:
    """Keeps effective C0.1 and balanced class loss within each source."""
    truth = data["y"][selected]
    source = data["source"][selected]
    weights = source_weights(truth, source, data["synthetic_mass"])
    native = truth[source == 0]
    loss = weights.copy()
    for label in (0, 1):
        loss[truth == label] *= len(native) / (2 * np.sum(native == label))
    classifier = fit_anythermal_panel_judge.make_classifier()
    classifier.set_params(classifier__class_weight=None)
    classifier.fit(
        data["x"][selected],
        truth,
        scale__sample_weight=weights,
        classifier__sample_weight=loss,
    )
    return classifier


def matrices(
    native: list[Any],
    augmented: list[Any],
    calibration: list[Any],
) -> dict[str, Any]:
    """Requires disjoint synthetic scenes and native-training ancestry."""
    fit_data = synthetic_panel_stress.fold_context(native, augmented)
    cal_data = synthetic_panel_stress.fold_context(native, calibration)
    if set(fit_data["groups"]) & set(cal_data["groups"]):
        raise ValueError("Synthetic fit and calibration scenes overlap")
    indices = fit_data["split"]["train"]
    native_groups = fit_data["split"]["groups"][indices]
    return {
        "x": np.concatenate((
            fit_data["native_x"][indices],
            fit_data["stress_x"],
        )),
        "y": np.concatenate((
            fit_data["y"][indices],
            np.array([row["label"] for row in augmented]),
        )),
        "groups": np.concatenate((native_groups, fit_data["groups"])),
        "source": np.concatenate((
            np.zeros(len(indices), dtype=int),
            np.ones(len(augmented), dtype=int),
        )),
        "folds": fit_data["context"]["folds"],
        "native": fit_data,
        "calibration": cal_data,
    }


def fit_folds(data: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Predicts OOF training and source-excluded calibration panels."""
    oof = np.full(len(data["y"]), np.nan)
    calibration = data["calibration"]
    scores = np.full(len(calibration["stress_x"]), np.nan)
    for training_groups, held_groups in data["folds"]:
        training = np.isin(data["groups"], training_groups)
        held = np.isin(data["groups"], held_groups)
        classifier = fit_classifier(data, training)
        oof[held] = classifier.predict_proba(data["x"][held])[:, 1]
        selected = np.isin(calibration["groups"], held_groups)
        if selected.any():
            scores[selected] = classifier.predict_proba(
                calibration["stress_x"][selected],
            )[:, 1]
        print("AUGMENTED_FOLD", int(held.sum()), flush=True)
    oof[data["x"][:, 1] == 0] = 0
    scores[calibration["stress_x"][:, 1] == 0] = 0
    if not np.isfinite(oof).all() or not np.isfinite(scores).all():
        raise ValueError("Scene folds did not cover all panel rows")
    classifier = fit_classifier(data, np.ones(len(oof), dtype=bool))
    return classifier, oof, scores


def held_report(classifier: Any, data: dict[str, Any], threshold: float) -> Any:
    """Uses the unchanged historical212 only for development reporting."""
    native = data["native"]
    selected = native["split"]["valid"]
    features = native["native_x"][selected]
    scores = classifier.predict_proba(features)[:, 1]
    scores[features[:, 1] == 0] = 0
    return fit_anythermal_panel_judge.classification_metrics(
        native["y"][selected],
        scores,
        threshold,
    )


def load_rows(options: Any) -> tuple[Any, Any, Any, Any]:
    """Pins detector identity and reconstructs heat-mask panel labels."""
    read = hotspot_improvement_common.read
    native = read(options.root / "evaluation/official_features.json")
    rows = []
    for predictions, protocol, partition in (
        (options.fit_predictions, options.fit_protocol, "fit"),
        (options.cal_predictions, options.cal_protocol, "calibration"),
    ):
        configuration = read(predictions / "configuration.json")
        if configuration["weights_sha256"] != native["weights_sha256"]:
            raise ValueError("Synthetic and official detector weights differ")
        truth = synthetic_panel_stress.contexts(protocol, partition)
        rows.append(synthetic_panel_stress.pooled_cache(
            predictions / "predictions.jsonl",
            truth,
        ))
    return native, native["rows"], rows[0], rows[1]


def result_report(inputs: Any, data: Any, fitted: Any) -> dict[str, Any]:
    """Separates calibration reporting from training threshold selection."""
    native, calibration = inputs[0], inputs[3]
    classifier, oof, scores = fitted
    control_scores, control = synthetic_panel_stress.fold_scores(
        inputs[1], calibration,
    )
    threshold = fit_anythermal_panel_judge.choose_threshold(
        data["y"],
        oof,
        source_weights(data["y"], data["source"], data["synthetic_mass"]),
    )
    report: dict[str, Any] = {
        "threshold": threshold,
        "weights_sha256": native["weights_sha256"],
        "native_control": control,
        "native_control_stress": synthetic_panel_stress.summarize(
            calibration,
            control_scores,
            control["threshold"],
        ),
        "augmented_stress": synthetic_panel_stress.summarize(
            calibration,
            scores,
            threshold,
        ),
        "historical212": held_report(classifier, data, threshold),
        "training_oof": {},
        "synthetic_fit_panels": len(inputs[2]),
        "synthetic_calibration_panels": len(calibration),
        "weight_policy": "explicit source mass; native prior; balanced loss",
        "synthetic_mass": data["synthetic_mass"],
        "geometry_policy": "generator vertex order; original coordinates",
        "scope": "Research; classifier OOF, detector ancestry is shared",
        "inputs": {},
    }
    for origin, name in ((0, "native"), (1, "synthetic")):
        selected = data["source"] == origin
        report["training_oof"][name] = (
            fit_anythermal_panel_judge.classification_metrics(
                data["y"][selected],
                oof[selected],
                threshold,
            )
        )
    return report


def provenance(options: Any) -> dict[str, str]:
    """Pins every feature and protocol input used in this fit."""
    result = {}
    for key, path in vars(options).items():
        if key == "output" or not isinstance(path, pathlib.Path):
            continue
        if path.is_dir():
            path /= (
                "evaluation/official_features.json" if key == "root"
                else "predictions.jsonl"
            )
        result[key] = hotspot_improvement_common.digest(path)
    return result


def run(options: Any) -> None:
    """Saves a research classifier without modifying scored submissions."""
    inputs = load_rows(options)
    data = matrices(*inputs[1:])
    data["synthetic_mass"] = options.synthetic_mass
    fitted = fit_folds(data)
    report = result_report(inputs, data, fitted)
    expected = hotspot_improvement_common.read(
        options.root / "evaluation/judge_report.json",
    )["training_oof"]
    for name in ("threshold", "f1"):
        if abs(report["native_control"][name] - expected[name]) > 1e-5:
            raise ValueError(f"Native control failed to reproduce {name!r}")
    report["inputs"] = provenance(options)
    report["source_sha256"] = hotspot_improvement_common.digest(
        pathlib.Path(__file__),
    )
    options.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(fitted[0], options.output / "judge.joblib")
    hotspot_improvement_common.write(options.output / "complete.json", report)
    hotspot_improvement_common.write(options.output / "cal_scores.json", {
        "rows": inputs[3],
        "probability": fitted[2].tolist(),
    })
    print("SYNTHETIC_JUDGE_COMPLETE", str(options.output), flush=True)


def main() -> None:
    """Requires explicit independent fit/calibration inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    torch.set_num_threads(1)
    parser.add_argument("--synthetic-mass", type=float, default=0.5)
    cli.add_required_paths(
        parser,
        (
            "--root",
            "--fit-predictions",
            "--cal-predictions",
            "--fit-protocol",
            "--cal-protocol",
            "--output",
        ),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
