"""Measures fixed whole-panel decisions under size and colour shifts.

Example:
    python -m scripts.analysis.evaluate_panel_views --root ARM --device cuda:0

Uses historical212 at native/half scale and gray/INFERNO views. Neither
classifier weights nor the training-OOF threshold changes. These are reused
development diagnostics, not official test scores or independent end-to-end
validation. All detector calls use batch one.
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
from scripts.analysis import fit_scale_augmented_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_detector


def sample_views(model: Any, sample: Any, device: str) -> list[Any]:
    """Preserves polygon labels while transforming image content and size."""
    rows = []
    for factor in (1.0, 0.5):
        transformed, gray = fit_scale_augmented_judge.scaled_sample(
            sample,
            factor,
        )
        colour = anythermal_official_transfer.false_colour_tensor(gray)
        for domain, image in (("gray", gray), ("inferno", colour)):
            with torch.no_grad():
                prediction = model([image.to(device)])[0]
            pooled = anythermal_official_transfer.score_panels(
                transformed,
                image,
                prediction,
            )
            for row in pooled:
                row["base_image"] = sample.sample_id
                row["image"] = f"{sample.sample_id}@{domain}@{factor}"
                row["condition"] = f"{domain}/{factor}"
            rows.extend(pooled)
    return rows


def summarize(rows: list[Any], root: pathlib.Path) -> dict[str, Any]:
    """Reports unchanged-threshold precision, recall and evidence coverage."""
    matrix = fit_anythermal_panel_judge.feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    classifier = joblib.load(root / "evaluation/judge.joblib")
    threshold = hotspot_improvement_common.read(
        root / "evaluation/judge_report.json",
    )["training_oof"]["threshold"]
    scores = classifier.predict_proba(matrix)[:, 1]
    scores[matrix[:, 1] == 0] = 0
    reports = {}
    for condition in sorted({row["condition"] for row in rows}):
        selected = np.array([row["condition"] == condition for row in rows])
        metrics = fit_anythermal_panel_judge.classification_metrics(
            truth[selected],
            scores[selected],
            threshold,
        )
        positive = selected & (truth == 1)
        predicted = scores >= threshold
        metrics.update({
            "positive_panels": int(positive.sum()),
            "positive_with_evidence": int(np.sum(
                positive & (matrix[:, 1] > 0),
            )),
            "tp": int(np.sum(positive & predicted)),
            "fp": int(np.sum(selected & (truth == 0) & predicted)),
            "fn": int(np.sum(positive & ~predicted)),
        })
        reports[condition] = metrics
    return reports


def evaluate(
    root: pathlib.Path,
    device: str,
    output: pathlib.Path | None = None,
) -> None:
    """Pins detector and judge identities before extracting paired views."""
    native = hotspot_improvement_common.read(
        root / "evaluation/official_features.json",
    )
    original = fit_scale_augmented_judge.context(native["rows"])
    samples = [
        sample for sample in labelme.load_train(
            "data/raw/9_16_train_set/train",
            "IR",
        ) if sample.sample_id not in original["train_ids"]
    ]
    if len(samples) != 212:
        raise ValueError("Expected exactly212 historical development images")
    weights = root / "detector/last.pt"
    if hotspot_improvement_common.digest(weights) != native["weights_sha256"]:
        raise ValueError("Detector differs from the native classifier source")
    destination = output or root / "held_view_evaluation"
    destination.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(destination / "protocol.json", {
        "weights_sha256": native["weights_sha256"],
        "judge_sha256": hotspot_improvement_common.digest(
            root / "evaluation/judge.joblib",
        ),
        "sources_sha256": {
            name: hotspot_improvement_common.digest(pathlib.Path(module))
            for name, module in (
                ("evaluation", __file__),
                ("scale", fit_scale_augmented_judge.__file__),
                ("colour", anythermal_official_transfer.__file__),
            )
        },
        "samples": [sample.sample_id for sample in samples],
        "conditions": ["gray/1.0", "gray/0.5", "inferno/1.0", "inferno/0.5"],
        "batch_size": 1,
        "fit": False,
        "test_images_used": False,
    })
    model, _ = train_anythermal_detector.load_detector(weights, device)
    rows = []
    for index, sample in enumerate(samples, 1):
        rows.extend(sample_views(model, sample, device))
        if index % 10 == 0:
            print(f"PANEL_VIEW_PROGRESS {index}/212", flush=True)
    hotspot_improvement_common.write(destination / "features.json", {
        "rows": rows,
    })
    report = summarize(rows, root)
    hotspot_improvement_common.write(destination / "complete.json", report)
    print("PANEL_VIEW_EVALUATION_COMPLETE", report, flush=True)


def main() -> None:
    """Parses a completed native arm without choosing a new checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=pathlib.Path)
    arguments = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(
        arguments.root,
        arguments.device,
        arguments.output,
    )


if __name__ == "__main__":
    main()
