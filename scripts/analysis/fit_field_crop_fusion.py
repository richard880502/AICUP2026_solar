"""Fits one prespecified LR on native plus normalized-crop evidence.

Example:
    python -m scripts.analysis.fit_field_crop_fusion --help

Both nine-feature blocks keep image-local ranks. All labels, source images
and scene folds must align exactly. Empty evidence requires both blocks to
be empty, allowing crop evidence to supplement missing field detections.
Historical212 is reused development, not an independent final test.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np

from pvdefect import cli
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common


def identity(row: Any) -> tuple[Any, Any, Any]:
    """Preserves every original panel label and object index."""
    return row["image"], row["object"], row["label"]


def load_matrices(options: Any) -> dict[str, Any]:
    """Rejects mismatched detector weights or omitted official panel rows."""
    read = hotspot_improvement_common.read
    native = read(options.native)
    cropped = read(options.crops / "official_features.json")
    if native["weights_sha256"] != cropped["weights_sha256"]:
        raise ValueError("Field and crop detector weights differ")
    if list(map(identity, native["rows"])) != list(map(
        identity, cropped["rows"],
    )):
        raise ValueError("Field and crop official identities or labels differ")
    field_x = fit_anythermal_panel_judge.feature_matrix(native["rows"])
    crop_x = fit_anythermal_panel_judge.feature_matrix(cropped["rows"])
    return {
        "x": np.concatenate((field_x, crop_x), axis=1),
        "evidence": (field_x[:, 1] > 0) | (crop_x[:, 1] > 0),
        "y": np.array([row["label"] for row in native["rows"]]),
        "split": fit_anythermal_panel_judge.strict_partition(native["rows"]),
        "weights_sha256": native["weights_sha256"],
    }


def fit(data: dict[str, Any]) -> tuple[Any, Any]:
    """Fits fixed C0.1 with native scene5OOF and a training-only threshold."""
    training = data["split"]["train"]
    validation = data["split"]["valid"]
    classifier, oof = fit_anythermal_panel_judge.training_predictions(
        data["x"][training],
        data["y"][training],
        data["split"]["groups"][training],
        False,
    )
    oof[~data["evidence"][training]] = 0
    threshold = fit_anythermal_panel_judge.choose_threshold(
        data["y"][training], oof,
    )
    probability = classifier.predict_proba(data["x"][validation])[:, 1]
    probability[~data["evidence"][validation]] = 0
    report = {
        "threshold": threshold,
        "weights_sha256": data["weights_sha256"],
        "training_oof": fit_anythermal_panel_judge.classification_metrics(
            data["y"][training], oof, threshold,
        ),
        "validation": fit_anythermal_panel_judge.classification_metrics(
            data["y"][validation], probability, threshold,
        ),
        "scope": "Historical212 development; classifier-only scene5OOF",
        "features": "field9 then crop9; neither image ID nor source label",
        "empty_gate": "both detector evidence blocks empty",
    }
    return classifier, report


def main() -> None:
    """Saves a separate judge without editing scored submissions."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--native", "--crops", "--output"))
    options = parser.parse_args()
    data = load_matrices(options)
    classifier, report = fit(data)
    report["native_sha256"] = hotspot_improvement_common.digest(options.native)
    report["crop_sha256"] = hotspot_improvement_common.digest(
        options.crops / "official_features.json",
    )
    report["source_sha256"] = hotspot_improvement_common.digest(
        pathlib.Path(__file__),
    )
    options.output.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier, options.output / "judge.joblib")
    hotspot_improvement_common.write(options.output / "complete.json", report)
    print("FIELD_CROP_FUSION_COMPLETE", str(options.output), flush=True)


if __name__ == "__main__":
    main()
