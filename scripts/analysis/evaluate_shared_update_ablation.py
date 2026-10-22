"""Evaluates fixed-update AnyThermal arms using one classifier protocol.

Usage:
    python -m scripts.analysis.evaluate_shared_update_ablation --help

Evaluates historical development scenes, exports a geometry-audited candidate,
and plots actual submission polygons. Counts never determine the threshold.
The optional reference mode reuses existing parent caches without training.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot
import numpy as np
import PIL.Image
import sklearn.metrics
import torch

from pvdefect.datasets import labelme
from pvdefect.inference import thermal_foreground
from pvdefect.inference import thermal_tiles
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_joint_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import review_india_mil_submission
from scripts.pipeline import anythermal_panel_candidate
from scripts.pipeline import infer_anythermal_detector
from scripts.pipeline import train_anythermal_detector


matplotlib.use("Agg")
PROTOCOL = pathlib.Path(
    "outputs/experiments/all_sources_joint_20261020/protocol.json",
)
BASELINE = pathlib.Path(
    "outputs/experiments/india_full_20261020/"
    "original_geometry_best_known_text.json",
)



def write(path: pathlib.Path, value: Any) -> None:
    """Writes an experiment artifact without creating missing evidence."""
    hotspot_improvement_common.write(path, value)


def official_rows(options: Any, destination: pathlib.Path) -> list[Any]:
    """Restores matching cached features or extracts checkpoint features."""
    if options.features:
        cached = hotspot_improvement_common.read(options.features)
        cached_weights = pathlib.Path(cached["weights"]).resolve()
        if cached_weights != options.weights.resolve():
            raise ValueError("Cached feature checkpoint differs from arm")
        if cached.get("foreground", False) != getattr(
            options,
            "foreground",
            False,
        ):
            raise ValueError("Cached feature preprocessing differs from arm")
        if cached.get("tiles", False) != getattr(options, "tiles", False):
            raise ValueError("Cached feature tiling differs from arm")
        rows = cached["rows"]
    else:
        model, _ = train_anythermal_detector.load_detector(
            options.weights,
            options.device,
        )
        if getattr(options, "foreground", False):
            model = thermal_foreground.ForegroundDetector(model).eval()
        if getattr(options, "tiles", False):
            model = thermal_tiles.TiledDetector(model).eval()
        rows = anythermal_official_transfer.infer_panels(
            model,
            labelme.load_train("data/raw/9_16_train_set/train", "IR"),
            options.device,
        )
        del model
        torch.cuda.empty_cache()
    write(destination / "official_features.json", {
        "weights": str(options.weights.resolve()),
        "weights_sha256": hotspot_improvement_common.digest(options.weights),
        "source_cache": str(options.features) if options.features else None,
        "foreground": getattr(options, "foreground", False),
        "tiles": getattr(options, "tiles", False),
        "rows": rows,
    })
    return rows


def scene_report(
    rows: list[Any],
    probability: Any,
    threshold: float,
) -> dict[str, Any]:
    """Reports every scene, retaining scenes with no positive panels."""
    manifest = hotspot_improvement_common.read(pathlib.Path(
        "outputs/experiments/anythermal_segmentation_20261020/"
        "official_manifest.json",
    ))
    mapping = {row["id"]: row["scene_group"] for row in manifest}
    grouped: dict[int, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        grouped[mapping[row["image"]]].append(index)
    result = {}
    for group, indices in grouped.items():
        truth = np.array([rows[index]["label"] for index in indices])
        scores = probability[indices]
        selected = scores >= threshold
        result[str(group)] = {
            "panels": len(indices),
            "positives": int(truth.sum()),
            "selected": int(selected.sum()),
            "false_positives": int(np.sum(selected & (truth == 0))),
            "false_negatives": int(np.sum(~selected & (truth == 1))),
            "f1": float(sklearn.metrics.f1_score(
                truth,
                selected,
                zero_division=0,
            )),
            "ap": float(sklearn.metrics.average_precision_score(
                truth,
                scores,
            )) if truth.any() else None,
        }
    return result


def fit_classifier(options: Any, destination: pathlib.Path) -> tuple[Any, Any]:
    """Fits the same nine-feature classifier and held-scene threshold."""
    rows = official_rows(options, destination)
    protocol = hotspot_improvement_common.read(options.protocol)
    classifier, report = fit_joint_panel_judge.fit_judge(rows, protocol)
    report["scope"] = "Historical development; not independent end-to-end OOF"
    report["detector_weights"] = str(options.weights.resolve())
    report["detector_sha256"] = hotspot_improvement_common.digest(
        options.weights,
    )
    features = fit_anythermal_panel_judge.feature_matrix(rows)
    probability = classifier.predict_proba(features)[:, 1]
    probability[features[:, 1] == 0] = 0
    report["scenes"] = scene_report(rows, probability, report["threshold"])
    report["raw_detector"] = {}
    partitions = fit_joint_panel_judge.partition_indices(rows, protocol)
    for name, indices in partitions.items():
        report["raw_detector"][name] = (
            anythermal_official_transfer.panel_metrics(
                [rows[index] for index in indices],
            )
        )
    joblib.dump(classifier, destination / "judge.joblib")
    write(destination / "judge_report.json", report)
    return classifier, report


def raw_predictions(options: Any, destination: pathlib.Path) -> pathlib.Path:
    """Requires all696 native-threshold detections for the exact checkpoint."""
    predictions = options.predictions or destination / "raw_detector"
    if not options.predictions:
        infer_anythermal_detector.predict(argparse.Namespace(
            weights=str(options.weights),
            source="data/raw/9_30_test_set/test/IR/image",
            output=str(predictions),
            device=options.device,
            legacy_pool=False,
            confidence=0.01,
            foreground=getattr(options, "foreground", False),
            tiles=getattr(options, "tiles", False),
        ))
    manifest = hotspot_improvement_common.read(predictions / "manifest.json")
    arguments = manifest["arguments"]
    predicted_weights = pathlib.Path(arguments["weights"]).resolve()
    if predicted_weights != options.weights.resolve():
        raise ValueError("Raw detector checkpoint differs from arm")
    if arguments["legacy_pool"] or arguments["confidence"] != 0.01:
        raise ValueError("Raw detector geometry or native threshold differs")
    if arguments.get("foreground", False) != getattr(
        options,
        "foreground",
        False,
    ):
        raise ValueError("Raw detector preprocessing differs from arm")
    if arguments.get("tiles", False) != getattr(options, "tiles", False):
        raise ValueError("Raw detector tiling differs from arm")
    if len(manifest["counts"]) != 696:
        raise ValueError("Raw detector must cover all696 test images")
    return predictions


def audit_geometry(before: Any, after: Any, duplicates: Any) -> None:
    """Allows only duplicate removal and IR panel relabeling."""
    if list(before) != list(after):
        raise ValueError("Image order differs from geometry reference")
    for key, objects in after.items():
        original = before[key]
        if "/EO/" in key and original != objects:
            raise ValueError(f"EO changed: {key!r}")
        removed = duplicates.get(key, {}).get("removed", 0)
        if len(original) - len(objects) != removed:
            raise ValueError(f"Unexpected object removal: {key!r}")
        allowed = {json.dumps(item["points"]) for item in original}
        for item in objects:
            if json.dumps(item["points"]) not in allowed:
                raise ValueError(f"New polygon: {key!r}")
        cracks = [item for item in original if item["label"] == "crack"]
        if cracks != [item for item in objects if item["label"] == "crack"]:
            raise ValueError(f"Crack objects changed: {key!r}")


def check_format(path: pathlib.Path, destination: pathlib.Path) -> None:
    """Runs the supplied official checker against the actual candidate."""
    review_india_mil_submission.format_check(
        path.resolve(),
        destination / "format.log",
    )


def save_candidate(
    baseline: Any,
    candidate: Any,
    audit: Any,
    destination: pathlib.Path,
) -> pathlib.Path:
    """Audits and saves the exact whole-panel model candidate and previews."""
    audit_geometry(baseline, candidate, audit["duplicates"])
    path = destination / "candidate_model.json"
    write(path, candidate)
    check_format(path, destination)
    plot_samples(baseline, hotspot_improvement_common.read(path), destination)
    return path


def plot_samples(before: Any, after: Any, destination: pathlib.Path) -> None:
    """Plots six fixed examples from the actual exported candidate."""
    names = ("309", "252", "255", "049", "097", "184")
    for name in names:
        key = f"test/IR/image/test_{name}.jpg"
        image_path = pathlib.Path("data/raw/9_30_test_set") / key
        with PIL.Image.open(image_path) as img:
            pixels = np.asarray(img.convert("RGB"))
        figure, axes = matplotlib.pyplot.subplots(1, 2, figsize=(13, 5))
        for axis, data, label in zip(
            axes,
            (before, after),
            ("Scored reference", "Matched arm"),
        ):
            count = review_india_mil_submission.draw(axis, pixels, data[key])
            axis.set_title(f"test_{name} {label}: {count}")
        figure.tight_layout()
        figure.savefig(destination / f"test_{name}.png", dpi=120)
        matplotlib.pyplot.close(figure)


def classify_panels(
    baseline: Any,
    predictions: pathlib.Path,
    classifier: Any,
    threshold: float,
) -> tuple[Any, Any]:
    """Applies the frozen judge to every unique predicted whole panel."""
    rows = anythermal_panel_candidate.collect_features(baseline, predictions)
    return anythermal_panel_candidate.apply_judge(
        baseline,
        rows,
        classifier,
        threshold,
        "研判為模組內部電性異常，導致局部發熱。",
    )


def export_candidate(options: Any, destination: pathlib.Path) -> None:
    """Exports fixed-protocol decisions and validates the submitted polygons."""
    classifier, report = fit_classifier(options, destination)
    predictions = raw_predictions(options, destination)
    baseline = hotspot_improvement_common.read(options.baseline)
    expected = {pathlib.Path(key).name for key in baseline if "/IR/" in key}
    manifest = hotspot_improvement_common.read(predictions / "manifest.json")
    if set(manifest["counts"]) != expected:
        raise ValueError("Test image identities differ from baseline")
    candidate, audit = classify_panels(
        baseline,
        predictions,
        classifier,
        report["threshold"],
    )
    audit_geometry(baseline, candidate, audit["duplicates"])
    path = (destination / "candidate.json").resolve()
    write(path, candidate)
    check_format(path, destination)
    plot_samples(baseline, hotspot_improvement_common.read(path), destination)
    audit["geometry_labels_only"] = True
    audit["fresh_vlm_used"] = False
    audit["official_format_exit"] = 0
    audit["scope"] = "Model comparison candidate; placeholder hotspot reasons"
    audit["detector_sha256"] = report["detector_sha256"]
    write(destination / "candidate_audit.json", audit)
    print("ARM_EVALUATION_COMPLETE", str(path), flush=True)


def main() -> None:
    """Requires fixed-update training completion or explicit reference mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--features", type=pathlib.Path)
    parser.add_argument("--predictions", type=pathlib.Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--protocol",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/all_sources_joint_20261020/protocol.json",
        ),
    )
    parser.add_argument(
        "--baseline",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/india_full_20261020/"
            "original_geometry_best_known_text.json",
        ),
    )
    options = parser.parse_args()
    if not options.reference:
        completed = hotspot_improvement_common.read(
            options.root / "detector/complete.json",
        )
        if completed["epoch"] != 15 or options.weights.name != "last.pt":
            raise ValueError(
                "Primary comparison requires fixed epoch15 last.pt",
            )
    destination = options.root / "fixed_last_evaluation"
    destination.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    export_candidate(options, destination)


if __name__ == "__main__":
    main()
