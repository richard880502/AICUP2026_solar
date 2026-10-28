"""Scores cached local detections as scene-excluded whole-panel decisions.

Example:
    python -m scripts.analysis.synthetic_panel_stress --help

Reconstructs the known altered panel from each synthetic heat mask. Classifier
folds exclude the source background's scene; thresholds remain the original
official-training OOF thresholds. Synthetic labels never fit the classifier.
This diagnostic is not official test accuracy or proof of physical-scene
independence of correlation-derived groups.
"""

import argparse
import collections
import dataclasses
import json
import pathlib
from typing import Any

import cv2
import numpy as np
import PIL.Image
import sklearn.metrics
import torch

from pvdefect import cli
from pvdefect.datasets import labelme
from scripts.analysis import anythermal_official_transfer
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import fit_scale_augmented_judge
from scripts.analysis import hotspot_improvement_common


def ordered_vertices(points: np.ndarray) -> np.ndarray:
    """Matches the generator's deterministic ordering of four vertices."""
    single = points.astype(np.float32)
    angles = np.arctan2(*(single - single.mean(axis=0))[:, ::-1].T)
    indices = np.argsort(angles)
    start = int(np.argmin(single[indices].sum(axis=1)))
    return points[np.roll(indices, -start)]


def canonical_sample(sample: Any) -> Any:
    """Uses the rendered quad boundary without modifying source annotations."""
    shapes = []
    for shape in sample.shapes:
        if shape.label == "solar_panel" and shape.points.shape == (4, 2):
            shapes.append(dataclasses.replace(
                shape,
                points=ordered_vertices(shape.points),
            ))
        else:
            shapes.append(shape)
    return dataclasses.replace(sample, shapes=shapes)


def altered_panel(mask: np.ndarray, sample: Any) -> int | None:
    """Requires a unique eligible source panel covering the added heat."""
    if any(shape.label == "hotspot" for shape in sample.shapes):
        raise ValueError("Synthetic background already contains a hotspot")
    if mask.shape != (sample.height, sample.width):
        raise ValueError("Heat mask and source annotation dimensions differ")
    if not mask.any():
        return None
    candidates = []
    for index, shape in enumerate(sample.shapes):
        points = shape.points.astype(np.float32)
        if shape.label != "solar_panel" or points.shape != (4, 2):
            continue
        if abs(cv2.contourArea(points)) < 500:
            continue
        raster = np.zeros(mask.shape, dtype=np.uint8)
        cv2.fillConvexPoly(
            raster,
            np.rint(ordered_vertices(points)).astype(np.int32),
            1,
        )
        if np.all(raster[mask]):
            candidates.append(index)
    if len(candidates) != 1:
        raise ValueError(
            f"Ambiguous altered panel for {sample.sample_id!r}: {candidates!r}",
        )
    return candidates[0]


def mask_box(mask: np.ndarray) -> np.ndarray:
    """Returns the tight observable heat box, or an empty box array."""
    coordinates = np.argwhere(mask)
    if not coordinates.size:
        return np.empty((0, 4), dtype=float)
    top, left = coordinates.min(axis=0)
    bottom, right = coordinates.max(axis=0) + 1
    return np.array([[
        left,
        top,
        right,
        bottom,
    ]], dtype=float)


def contexts(
    protocol: pathlib.Path,
    partition: str = "calibration",
) -> dict[str, Any]:
    """Pins native source geometry and masks before reading predictions."""
    metadata = hotspot_improvement_common.read(protocol)
    if partition not in ("calibration", "fit"):
        raise ValueError(f"Unsupported synthetic partition {partition!r}")
    if metadata.get("partition", "fit") != partition:
        raise ValueError("Requested partition differs from synthetic protocol")
    samples = {sample.sample_id: sample for sample in labelme.load_train(
        "data/raw/9_16_train_set/train",
        "IR",
    )}
    result = {}
    for record in metadata["records"]["diverse"]:
        filename = pathlib.Path(record["image_path"]).name
        if filename in result:
            raise ValueError(f"Duplicate synthetic filename {filename!r}")
        sample = samples[record["background_id"]]
        with PIL.Image.open(record["mask_path"]) as opened:
            mask = np.asarray(opened.convert("L")) > 0
        target = altered_panel(mask, sample)
        if (target is None) != (record["kind"] == "normal"):
            raise ValueError("Mask positivity differs from synthetic kind")
        result[filename] = {
            "record": record,
            "sample": canonical_sample(sample),
            "target": target,
            "boxes": mask_box(mask),
        }
    return result


def scaled_geometry(cached: Any, context: Any) -> tuple[Any, np.ndarray]:
    """Transforms every source polygon and the known added-heat box."""
    sample = context["sample"]
    factor = cached["scale"]
    if factor not in (1.0, 0.75, 0.5):
        raise ValueError(f"Unexpected cached scale {factor!r}")
    size = np.maximum(1, np.rint(
        np.array([sample.width, sample.height]) * factor,
    ))
    ratio = size / [sample.width, sample.height]
    offset = (np.array([sample.width, sample.height]) - size) // 2
    expected = context["boxes"].copy()
    expected[:, :2] = expected[:, :2] * ratio + offset
    expected[:, 2:] = expected[:, 2:] * ratio + offset
    shapes = []
    for index, shape in enumerate(sample.shapes):
        shapes.append(dataclasses.replace(
            shape,
            points=shape.points * ratio + offset,
            label="hotspot" if index == context["target"] else shape.label,
        ))
    name = pathlib.Path(cached["image"]).name
    return dataclasses.replace(
        sample,
        sample_id=f"{name}@{factor}",
        shapes=shapes,
    ), expected


def pool_prediction(cached: Any, context: Any) -> list[Any]:
    """Checks local box geometry and restores scaled whole-panel labels."""
    sample, expected = scaled_geometry(cached, context)
    actual = np.asarray(cached["target_boxes"]).reshape(-1, 4)
    if expected.shape != actual.shape or not np.allclose(
        expected,
        actual,
        atol=0.001,
        rtol=0,
    ):
        raise ValueError("Cached target differs from the actual heat mask")
    prediction = {
        "boxes": torch.tensor(
            cached["predicted_boxes"], dtype=torch.float32,
        ).reshape(-1, 4),
        "scores": torch.tensor(
            [pair[0] for pair in cached["hits"]], dtype=torch.float32,
        ),
    }
    if len(prediction["boxes"]) != len(prediction["scores"]):
        raise ValueError("Cached boxes and confidences have different lengths")
    rows = anythermal_official_transfer.score_panels(
        sample,
        torch.empty((
            3,
            sample.height,
            sample.width,
        )),
        prediction,
    )
    heat_score = max(
        (pair[0] for pair in cached["hits"] if pair[1]),
        default=0.0,
    )
    for row in rows:
        row.update({
            "base_image": context["sample"].sample_id,
            "domain": cached["domain"],
            "kind": cached["kind"],
            "placement": cached["placement"],
            "scale": cached["scale"],
            "scene": cached["scene"],
            "heat_box_confidence": heat_score if row["label"] else 0.0,
        })
    return rows


def pooled_cache(path: pathlib.Path, truth: dict[str, Any]) -> list[Any]:
    """Requires every synthetic image/scale exactly once."""
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            cached = json.loads(line)
            name = pathlib.Path(cached["image"]).name
            identity = (name, cached["scale"])
            if identity in seen:
                raise ValueError(f"Duplicate cached prediction {identity!r}")
            seen.add(identity)
            context = truth[name]
            if cached["background_id"] != context["sample"].sample_id:
                raise ValueError("Cached background identity differs")
            record = context["record"]
            if (
                cached["domain"],
                cached["kind"],
                cached["scene"],
            ) != (
                record["source"],
                record["kind"],
                record["scene_group"],
            ):
                raise ValueError("Cached synthetic metadata differs")
            rows.extend(pool_prediction(cached, context))
            if len(seen) % 96 == 0:
                print(
                    "CACHED_PANEL_POOL",
                    len(seen),
                    flush=True,
                )
    expected = set()
    for name in truth:
        for factor in (1.0, 0.75, 0.5):
            expected.add((name, factor))
    if seen != expected:
        raise ValueError("Incomplete synthetic cached prediction coverage")
    return rows


def fold_context(native: list[Any], stress: list[Any]) -> dict[str, Any]:
    """Checks stress ancestry before constructing scene-fold matrices."""
    context = fit_scale_augmented_judge.context(native)
    source_ids = {row["base_image"] for row in stress}
    if not source_ids <= context["train_ids"]:
        raise ValueError("Stress background is outside classifier training")
    return {
        "context": context,
        "split": fit_anythermal_panel_judge.strict_partition(native),
        "native_x": fit_anythermal_panel_judge.feature_matrix(native),
        "stress_x": fit_anythermal_panel_judge.feature_matrix(stress),
        "y": np.array([row["label"] for row in native]),
        "groups": np.array([
            context["groups"][row["base_image"]] for row in stress
        ]),
    }


def fold_scores(native: list[Any], stress: list[Any]) -> tuple[Any, Any]:
    """Fits original official folds while excluding each stress scene."""
    data = fold_context(native, stress)
    split = data["split"]
    oof = np.full(len(native), np.nan)
    scores = np.full(len(stress), np.nan)
    for training_groups, held_groups in data["context"]["folds"]:
        training = split["train"][np.isin(
            split["groups"][split["train"]], training_groups,
        )]
        held = split["train"][np.isin(
            split["groups"][split["train"]], held_groups,
        )]
        classifier = fit_anythermal_panel_judge.make_classifier()
        classifier.fit(data["native_x"][training], data["y"][training])
        oof[held] = classifier.predict_proba(data["native_x"][held])[:, 1]
        selected = np.isin(data["groups"], held_groups)
        if selected.any():
            scores[selected] = classifier.predict_proba(
                data["stress_x"][selected],
            )[:, 1]
        print(
            "SCENE_FOLD_COMPLETED",
            len(held),
            int(selected.sum()),
            flush=True,
        )
    oof[data["native_x"][:, 1] == 0] = 0
    scores[data["stress_x"][:, 1] == 0] = 0
    if not np.isfinite(scores).all():
        raise ValueError("Stress scores are missing a scene fold")
    training = split["train"]
    threshold = fit_anythermal_panel_judge.choose_threshold(
        data["y"][training], oof[training],
    )
    reference = fit_anythermal_panel_judge.classification_metrics(
        data["y"][training],
        oof[training],
        threshold,
    )
    return scores, reference


def metrics(
    rows: list[Any],
    scores: Any,
    threshold: float,
) -> dict[str, Any]:
    """Counts panel errors and false alarms on normal-only images."""
    truth = np.array([row["label"] for row in rows])
    selected = scores >= threshold
    present = np.array([row["detections"] > 0 for row in rows])
    matched = np.array([row["heat_box_confidence"] >= 0.1 for row in rows])
    true_positive = int(np.sum(selected & (truth == 1)))
    false_positive = int(np.sum(selected & (truth == 0)))
    false_negative = int(np.sum(~selected & (truth == 1)))
    denominator = 2 * true_positive + false_positive + false_negative
    normal_images: dict[str, bool] = {}
    for row, predicted in zip(rows, selected):
        if row["kind"] == "normal":
            normal_images[row["image"]] = (
                normal_images.get(row["image"], False) or bool(predicted)
            )
    return {
        "panels": len(rows),
        "positives": int(truth.sum()),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "positive_any_box_c001": int(np.sum((truth == 1) & present)),
        "positive_box_but_rejected": int(np.sum(
            (truth == 1) & present & ~selected,
        )),
        "positive_heat_matched_c010": int(np.sum((truth == 1) & matched)),
        "heat_matched_but_panel_rejected": int(np.sum(
            (truth == 1) & matched & ~selected,
        )),
        "f1": 2 * true_positive / denominator if denominator else 0,
        "ap": float(sklearn.metrics.average_precision_score(
            truth, scores,
        )) if truth.any() else None,
        "normal_images": len(normal_images),
        "normal_images_with_fp": sum(normal_images.values()),
    }


def summarize(
    rows: list[Any],
    scores: Any,
    threshold: float,
) -> dict[str, Any]:
    """Separates domain, scale and placement without choosing thresholds."""
    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for index, row in enumerate(rows):
        prefix = f"{row['domain']}/scale{row['scale']}"
        grouped[prefix + "/all"].append(index)
        grouped[prefix + "/" + row["placement"]].append(index)
        grouped[prefix + f"/scene{row['scene']}"].append(index)
    report = {}
    for key, indices in grouped.items():
        report[key] = metrics(
            [rows[index] for index in indices],
            scores[indices],
            threshold,
        )
    return report


def run(options: Any) -> None:
    """Checks frozen provenance and saves the complete research audit."""
    read = hotspot_improvement_common.read
    native = read(options.root / "evaluation/official_features.json")
    configuration = read(options.predictions / "configuration.json")
    if native["weights_sha256"] != configuration["weights_sha256"]:
        raise ValueError("Cached detector and native classifier differ")
    truth = contexts(options.protocol)
    rows = pooled_cache(options.predictions / "predictions.jsonl", truth)
    scores, control = fold_scores(native["rows"], rows)
    original = read(options.root / "evaluation/judge_report.json")
    if original["detector_sha256"] != native["weights_sha256"]:
        raise ValueError("Native classifier report and feature source differ")
    original = original["training_oof"]
    if abs(control["threshold"] - original["threshold"]) > 1e-5:
        raise ValueError("Native classifier threshold failed to reproduce")
    if abs(control["f1"] - original["f1"]) > 1e-6:
        raise ValueError("Native classifier OOF F1 failed to reproduce")
    report = summarize(rows, scores, original["threshold"])
    options.output.mkdir(parents=True, exist_ok=False)
    hotspot_improvement_common.write(options.output / "complete.json", {
        "native_control": control,
        "metrics": report,
        "weights_sha256": native["weights_sha256"],
        "protocol_sha256": hotspot_improvement_common.digest(options.protocol),
        "predictions_sha256": hotspot_improvement_common.digest(
            options.predictions / "predictions.jsonl",
        ),
        "native_features_sha256": hotspot_improvement_common.digest(
            options.root / "evaluation/official_features.json",
        ),
        "synthetic_views": len(truth),
        "scene_groups": sorted({
            value["record"]["scene_group"] for value in truth.values()
        }),
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "scope": "Synthetic panels; source-scene-excluded classifier; no fit",
        "geometry_policy": "generator vertex order; original coordinates",
    })
    hotspot_improvement_common.write(options.output / "scores.json", {
        "rows": rows,
        "probability": scores.tolist(),
    })
    print(
        "SYNTHETIC_PANEL_STRESS_COMPLETE",
        str(options.output),
        flush=True,
    )


def main() -> None:
    """Requires complete cached calibration predictions and a frozen judge."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(
        parser,
        (
            "--root",
            "--predictions",
            "--protocol",
            "--output",
        ),
    )
    torch.set_num_threads(1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
