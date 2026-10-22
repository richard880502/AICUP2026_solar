"""Tests frozen field/crop judges on four historical development conditions.

Example:
    python -m scripts.analysis.evaluate_field_crop_views --help

No classifier or threshold changes. Full-scene scale and INFERNO follow the
existing field diagnostic before rectification. Native crop evidence reuses
the complete official cache; the three extra conditions run only212 images.
"""

import argparse
import pathlib
from typing import Any

import cv2
import joblib
import numpy as np
import torch

from pvdefect import cli
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import extract_official_panel_crops
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_scale_augmented_judge
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import prepare_panel_crop_probe
from scripts.pipeline import train_anythermal_detector


def scene_view(sample: Any, condition: str) -> tuple[Any, np.ndarray]:
    """Matches field scale/palette order, then prepares RGB crop pixels."""
    domain, factor = condition.split("/")
    transformed, image = fit_scale_augmented_judge.scaled_sample(
        sample, float(factor),
    )
    if domain == "inferno":
        image = anythermal_official_transfer.false_colour_tensor(image)
    pixels = np.rint(image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return transformed, pixels


def extract_view(model: Any, source: Any, condition: str, options: Any) -> Any:
    """Preserves every panel label while changing only the source view."""
    rows = [extract_official_panel_crops.empty_row(row) for row in source]
    batch = []
    for sample, indices, _ in extract_official_panel_crops.scene_inputs({
        "rows": source,
    }):
        transformed, pixels = scene_view(sample, condition)
        for index in indices:
            try:
                quad = prepare_panel_crop_probe.polygon_quad(
                    transformed.shapes[rows[index]["object"]].points,
                )
            except ValueError as error:
                rows[index]["crop_error"] = str(error)
                continue
            cropped = cv2.warpPerspective(
                pixels,
                prepare_panel_crop_probe.perspective(quad),
                prepare_panel_crop_probe.CROP_SIZE,
                flags=cv2.INTER_LINEAR,
            )
            batch.append((index, cropped))
            if len(batch) == options.batch:
                extract_official_panel_crops.finish_batch(
                    model, batch, rows, options,
                )
                batch = []
        print("CROP_VIEW_SCENE", condition, sample.sample_id, flush=True)
    if batch:
        extract_official_panel_crops.finish_batch(model, batch, rows, options)
    hotspot_improvement_common.write(
        options.output / "features.json", {"rows": rows},
    )
    return rows


def field_rows(cached: Any, condition: str, reference: Any) -> list[Any]:
    """Aligns original field rows with exactly the same GT panel labels."""
    mapping = {
        (row["base_image"], row["object"], row["label"]): row
        for row in cached if row["condition"] == condition
    }
    if len(mapping) != len(reference):
        raise ValueError("Field-view panel count differs from crop reference")
    return [{
        **mapping[(row["image"], row["object"], row["label"])],
        "image": row["image"],
    } for row in reference]


def scores_report(rows: Any, native: Any, judges: Any) -> dict[str, Any]:
    """Applies frozen gates and training thresholds for all three judges."""
    field_x = fit_anythermal_panel_judge.feature_matrix(native)
    crop_x = fit_anythermal_panel_judge.feature_matrix(rows)
    truth = np.array([row["label"] for row in rows])
    result = {}
    for name, features, empty in (
        ("field9", field_x, field_x[:, 1] == 0),
        ("crop9", crop_x, crop_x[:, 1] == 0),
        ("fusion18", np.concatenate((field_x, crop_x), axis=1),
         (field_x[:, 1] == 0) & (crop_x[:, 1] == 0)),
    ):
        classifier, threshold = judges[name]
        probability = classifier.predict_proba(features)[:, 1]
        probability[empty] = 0
        result[name] = fit_anythermal_panel_judge.classification_metrics(
            truth, probability, threshold,
        )
    return result


def load_judges(options: Any) -> dict[str, Any]:
    """Loads the three fixed classifiers and their training-only OOF gates."""
    read = hotspot_improvement_common.read
    field = read(options.field_root / "evaluation/judge_report.json")
    crops = read(options.crops / "judge_report.json")
    fusion = read(options.fusion / "complete.json")
    if not field["detector_sha256"] == crops["detector_sha256"] == (
        fusion["weights_sha256"]
    ):
        raise ValueError("Frozen field/crop classifier detector weights differ")
    return {
        "field9": (joblib.load(options.field_root / "evaluation/judge.joblib"),
                   field["training_oof"]["threshold"]),
        "crop9": (joblib.load(options.crops / "judge.joblib"),
                  crops["training_oof"]["threshold"]),
        "fusion18": (joblib.load(options.fusion / "judge.joblib"),
                     fusion["threshold"]),
    }


def run(options: Any) -> None:
    """Extracts held views and saves a research-only frozen comparison."""
    read = hotspot_improvement_common.read
    original = read(options.crops / "official_features.json")["rows"]
    held = fit_anythermal_panel_judge.strict_partition(original)["valid"]
    reference = [original[index] for index in held]
    cached = read(options.field_views)["rows"]
    judges = load_judges(options)
    options.output.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(options.output / "protocol.json", {
        "weights_sha256": hotspot_improvement_common.digest(
            options.field_root / "detector/last.pt",
        ),
        "field_views_sha256": hotspot_improvement_common.digest(
            options.field_views,
        ),
        "crop_features_sha256": hotspot_improvement_common.digest(
            options.crops / "official_features.json",
        ),
        "judge_sha256": {
            "field": hotspot_improvement_common.digest(
                options.field_root / "evaluation/judge.joblib",
            ),
            "crops": hotspot_improvement_common.digest(
                options.crops / "judge.joblib",
            ),
            "fusion": hotspot_improvement_common.digest(
                options.fusion / "judge.joblib",
            ),
        },
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "batch": options.batch,
        "fit": False,
        "pixel_policy": "field resize/palette before uint8 rectification",
    })
    model, _ = train_anythermal_detector.load_detector(
        options.field_root / "detector/last.pt", options.device,
    )
    report = {}
    for condition in ("gray/1.0", "gray/0.5", "inferno/1.0", "inferno/0.5"):
        native = field_rows(cached, condition, reference)
        if condition == "gray/1.0":
            rows = reference
        else:
            child = argparse.Namespace(**vars(options))
            child.output = options.output / condition.replace("/", "_")
            child.output.mkdir()
            rows = extract_view(model, reference, condition, child)
        report[condition] = scores_report(rows, native, judges)
        hotspot_improvement_common.write(
            options.output / "progress.json", report,
        )
    hotspot_improvement_common.write(options.output / "complete.json", report)
    print("FIELD_CROP_VIEW_EVALUATION_COMPLETE", flush=True)


def main() -> None:
    """Requires complete caches and explicitly saved classifier heads."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, (
        "--field-root", "--field-views", "--crops", "--fusion", "--output",
    ))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.batch < 1:
        raise ValueError("Crop inference batch must be positive")
    torch.set_num_threads(3)
    run(arguments)


if __name__ == "__main__":
    main()
