"""Checks frozen manual-local judges under paired synthetic colour shifts.

Usage:
    python -m scripts.analysis.analyse_manual_colour_stress --root EXPERIMENT

Re-infers historical212, or calibration198 with --calibration, in identical
native/INFERNO batches using each split's previously fitted judge.
Reuses fixed classifiers and thresholds without fitting or exporting a new
submission. This diagnostic does not establish real colour-test accuracy.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_joint_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


def score(rows: list[Any], classifier: Any, threshold: float) -> dict[str, Any]:
    """Applies an existing nine-feature judge without adapting its threshold."""
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    probability = classifier.predict_proba(matrix)[:, 1]
    probability[matrix[:, 1] == 0] = 0
    truth = np.array([row["label"] for row in rows])
    return {
        "metrics": fit_anythermal_panel_judge.classification_metrics(
            truth,
            probability,
            threshold,
        ),
        "probability": probability.tolist(),
        "selected": int(np.sum(probability >= threshold)),
    }


def selection(
    source: pathlib.Path,
    rows: list[Any],
    calibration: bool,
) -> dict[str, Any]:
    """Selects calibration with its fit636 judge or the original final212."""
    read = hotspot_improvement_common.read
    if calibration:
        protocol = read(pathlib.Path(
            "outputs/experiments/all_sources_joint_20261020/protocol.json",
        ))
        indices = fit_joint_panel_judge.partition_indices(rows, protocol)
        directory = source.parent / "held_judge_evaluation"
        report = read(directory / "judge_report.json")
        return {
            "indices": indices["calibration"],
            "judge_directory": directory,
            "threshold": report["threshold"],
        }
    report = read(source / "judge_report.json")
    return {
        "indices": fit_anythermal_panel_judge.strict_partition(rows)["valid"],
        "judge_directory": source,
        "threshold": report["training_oof"]["threshold"],
    }


def prepare(source: pathlib.Path, calibration: bool) -> dict[str, Any]:
    """Pins weights, historical image identities, and a previously fit judge."""
    read = hotspot_improvement_common.read
    cached = read(source / "official_features.json")
    weights = pathlib.Path(cached["weights"])
    if hotspot_improvement_common.digest(weights) != cached["weights_sha256"]:
        raise ValueError(f"Detector digest changed: {weights!r}")
    rows = cached["rows"]
    configuration = selection(source, rows, calibration)
    selected_rows = [rows[index] for index in configuration["indices"]]
    identifiers = {row["image"] for row in selected_rows}
    samples = labelme.load_train("data/raw/9_16_train_set/train", "IR")
    samples = [sample for sample in samples if sample.sample_id in identifiers]
    expected = 198 if calibration else 212
    if len(samples) != expected:
        raise ValueError(f"Expected {expected} images, got {len(samples)!r}")
    classifier = joblib.load(
        configuration["judge_directory"] / "judge.joblib",
    )
    return {
        "weights": weights,
        "classifier": classifier,
        "rows": selected_rows,
        "samples": samples,
        "weights_sha256": cached["weights_sha256"],
        "threshold": configuration["threshold"],
    }


def evaluate(
    source: pathlib.Path,
    destination: pathlib.Path,
    device: str,
    calibration: bool,
) -> dict[str, Any]:
    """Compares matched native and recoloured batches from fixed weights."""
    context = prepare(source, calibration)
    write = hotspot_improvement_common.write
    model, _ = train_anythermal_detector.load_detector(
        context["weights"],
        device,
    )
    result = {
        "weights_sha256": context["weights_sha256"],
        "threshold": context["threshold"],
        "images": [sample.sample_id for sample in context["samples"]],
        "cached_native": score(
            context["rows"],
            context["classifier"],
            context["threshold"],
        ),
    }
    expected = [(row["image"], row["object"]) for row in context["rows"]]
    for mode in ("native", "inferno"):
        inferred = anythermal_official_transfer.infer_panels(
            model,
            context["samples"],
            device,
            false_colour=mode == "inferno",
        )
        identity = [(row["image"], row["object"]) for row in inferred]
        if identity != expected:
            raise ValueError("Paired panel order differs from validation")
        result[mode] = score(
            inferred,
            context["classifier"],
            context["threshold"],
        )
        write(destination / f"{mode}_features.json", {
            "weights_sha256": context["weights_sha256"],
            "rows": inferred,
        })
    del model
    torch.cuda.empty_cache()
    write(destination / "complete.json", result)
    return result


def main() -> None:
    """Runs two fixed models without changing training or submission files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--calibration", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(3)
    destination = options.root / (
        "paired_colour_stress_calibration" if options.calibration
        else "paired_colour_stress"
    )
    destination.mkdir(exist_ok=False)
    summary: dict[str, Any] = {
        "scope": (
            "Posthoc paired synthetic colour diagnostic; fixed "
            "thresholds, no fitting, no real colour-test accuracy claim. "
            "Native is re-inferred to preserve matching batch composition."
        ),
        "split": "calibration198" if options.calibration else "historical212",
        "classifier_fit": 636 if options.calibration else 834,
    }
    for arm in ("parent", "augmented"):
        source = (
            options.root / "reference_old_pipeline_smoke/evaluation"
            if arm == "parent" else options.root / "augmented/evaluation"
        )
        output = destination / arm
        output.mkdir()
        summary[arm] = evaluate(
            source,
            output,
            options.device,
            options.calibration,
        )
    hotspot_improvement_common.write(destination / "complete.json", summary)
    print("PAIRED_COLOUR_STRESS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
