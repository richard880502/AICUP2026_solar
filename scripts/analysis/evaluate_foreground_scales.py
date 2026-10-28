"""Tests fixed foreground cropping on historical212 with frozen models.

Example:
    python -m scripts.analysis.evaluate_foreground_scales --root ARM

Both full-canvas and cropped predictions use batch1 and the original native
classifier/threshold. No fitting, test images, or count calibration occurs.
The historical set is reused development, not a fresh independent test.
"""

import argparse
import pathlib
from typing import Any

import joblib
import numpy as np
import torch

from pvdefect.datasets import labelme
from pvdefect.inference import thermal_foreground
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_scale_augmented_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


def infer_sample(
    model: Any,
    sample: Any,
    factor: float,
    device: str,
) -> list[Any]:
    """Pools original GT panels after restoring every crop box offset."""
    transformed, image = fit_scale_augmented_judge.scaled_sample(sample, factor)
    cropped, bounds = thermal_foreground.crop_foreground(image)
    rows = []
    for condition, view in (("full", image), ("crop", cropped)):
        with torch.no_grad():
            prediction = model([view.to(device)])[0]
        if condition == "crop":
            prediction = thermal_foreground.restore_prediction(
                prediction,
                bounds,
            )
        pooled = anythermal_official_transfer.score_panels(
            transformed,
            image,
            prediction,
        )
        for row in pooled:
            row["base_image"] = sample.sample_id
            row["image"] = f"{sample.sample_id}@{condition}@{factor}"
            row["condition"] = condition
            row["scale"] = factor
            row["crop_bounds"] = bounds
        rows.extend(pooled)
    return rows


def summarize(rows: list[Any], root: pathlib.Path) -> dict[str, Any]:
    """Reports fixed-threshold decisions and upstream evidence coverage."""
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    classifier = joblib.load(root / "evaluation/judge.joblib")
    threshold = hotspot_improvement_common.read(
        root / "evaluation/judge_report.json",
    )["training_oof"]["threshold"]
    scores = classifier.predict_proba(matrix)[:, 1]
    scores[matrix[:, 1] == 0] = 0
    reports = {}
    for condition in ("full", "crop"):
        for factor in (1.0, 0.75, 0.5):
            selected = np.array([
                row["condition"] == condition and row["scale"] == factor
                for row in rows
            ])
            report = fit_anythermal_panel_judge.classification_metrics(
                truth[selected],
                scores[selected],
                threshold,
            )
            report["positive_with_evidence"] = int(np.sum(
                selected & (truth == 1) & (matrix[:, 1] > 0),
            ))
            reports[f"{condition}/{factor}"] = report
    return reports


def main() -> None:
    """Pins weights, source code and uniform crop rules before inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    root = arguments.root
    destination = root / "foreground_scale_pilot"
    destination.mkdir(exist_ok=False)
    native = hotspot_improvement_common.read(
        root / "evaluation/official_features.json",
    )
    weights = root / "detector/last.pt"
    if native["weights_sha256"] != hotspot_improvement_common.digest(weights):
        raise ValueError("Native classifier and frozen checkpoint differ")
    original = fit_scale_augmented_judge.context(native["rows"])
    samples = [
        sample for sample in labelme.load_train(
            "data/raw/9_16_train_set/train",
            "IR",
        ) if sample.sample_id not in original["train_ids"]
    ]
    if len(samples) != 212:
        raise ValueError("Expected historical212 images")
    hotspot_improvement_common.write(destination / "protocol.json", {
        "weights_sha256": native["weights_sha256"],
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "crop_source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(thermal_foreground.__file__),
        ),
        "samples": [sample.sample_id for sample in samples],
        "rules": "RGBmax>4/255; component area>=64; margin=max(2,1%extent)",
        "batch": 1,
        "fit": False,
        "test_images_used": False,
    })
    model, _ = train_anythermal_detector.load_detector(
        weights,
        arguments.device,
    )
    rows = []
    for index, sample in enumerate(samples, 1):
        for factor in (1.0, 0.75, 0.5):
            rows.extend(infer_sample(
                model,
                sample,
                factor,
                arguments.device,
            ))
        if index % 10 == 0:
            print(f"FOREGROUND_PROGRESS {index}/212", flush=True)
    hotspot_improvement_common.write(
        destination / "features.json",
        {"rows": rows},
    )
    reports = summarize(rows, root)
    hotspot_improvement_common.write(destination / "complete.json", reports)
    print("FOREGROUND_SCALE_COMPLETE", reports, flush=True)


if __name__ == "__main__":
    main()
