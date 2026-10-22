"""Caches native test grids and exports trained MIL panel candidates.

Usage:
    python -m scripts.pipeline.hotspot_mil_candidate --mode cache
    python -m scripts.pipeline.hotspot_mil_candidate --mode export \
        --recipe RUN --output NEW.json

Uses existing panel geometry without treating prior test labels as truth.
Thresholds come from held training scenes. EO, crack and all polygon geometry
are preserved; newly selected hotspots receive a fallback reason pending text.
"""

import argparse
import collections
import copy
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import torch

from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import cache_hotspot_improvement
from scripts.pipeline import train_anythermal_segmentation


BASELINE = pathlib.Path(
    "outputs/submissions/candidates/"
    "final_official_anythermal_original_plus_residual_rbf_"
    "20261019_text_vlm.json",
)
CACHE = pathlib.Path("outputs/experiments/india_full_20261020/test_native")


def arguments() -> argparse.Namespace:
    """Parses a reusable test-cache phase or a frozen candidate export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cache", "export"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline", type=pathlib.Path, default=BASELINE)
    parser.add_argument("--cache-root", type=pathlib.Path, default=CACHE)
    parser.add_argument("--recipe", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--policy",
        choices=("replace", "union"),
        default="replace",
    )
    return parser.parse_args()


def test_row(key: str, objects: list[Any]) -> dict[str, Any]:
    """Builds geometry-only test inputs, with no prior anomaly targets."""
    indices = []
    polygons = []
    for index, item in enumerate(objects):
        if item["label"] in ("solar_panel", "hotspot"):
            indices.append(index)
            polygons.append(item["points"])
    path = pathlib.Path("data/raw/9_30_test_set") / key
    return {
        "id": key,
        "source": "test",
        "image_path": str(path),
        "image_sha256": hotspot_improvement_common.digest(path),
        "indices": indices,
        "polygons": polygons,
    }


def cache_image(
    row: dict[str, Any],
    context: dict[str, Any],
    destination: pathlib.Path,
) -> dict[str, Any]:
    """Caches one exact image/geometry grid using the training encoder."""
    identity = json.dumps({
        "row": row,
        "backbone_sha256": context["backbone_sha256"],
        "processor": context["processor"],
        "schema": "native-test-mil-v1",
    }, sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    path = destination / (digest + ".pt")
    if not path.exists():
        features, original = cache_hotspot_improvement.features(row, context)
        if not torch.isfinite(features).all():
            raise ValueError(f"Nonfinite test features: {row['id']!r}")
        temporary = path.with_suffix(".tmp")
        torch.save({
            "features": features,
            "panel_masks": hotspot_improvement_common.masks(
                row["polygons"],
                original,
            ),
        }, temporary)
        temporary.replace(path)
    return {
        "image": row["id"],
        "image_sha256": row["image_sha256"],
        "indices": row["indices"],
        "cache_path": str(path.resolve()),
        "cache_sha256": hotspot_improvement_common.digest(path),
    }


def cache_test(options: argparse.Namespace) -> None:
    """Caches all696 native IR images independently of any new checkpoint."""
    baseline = hotspot_improvement_common.read(options.baseline)
    context = train_anythermal_segmentation.make_context(
        argparse.Namespace(size=896, device=options.device),
    )
    destination = options.cache_root / "features"
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for key, objects in baseline.items():
        if "/IR/" not in key:
            continue
        records.append(cache_image(
            test_row(key, objects),
            context,
            destination,
        ))
        if len(records) % 25 == 0:
            print(f"Native test cached {len(records)}/696", flush=True)
    if len(records) != 696:
        raise ValueError(f"Expected696 IR images, got {len(records)}")
    hotspot_improvement_common.write(options.cache_root / "manifest.json", {
        "complete": True,
        "baseline_sha256": hotspot_improvement_common.digest(
            options.baseline,
        ),
        "backbone_sha256": context["backbone_sha256"],
        "size": 896,
        "view": "native",
        "contains_test_targets": False,
        "records": records,
    })
    print("Native test cache complete:696 images", flush=True)


def model_context(options: argparse.Namespace) -> dict[str, Any]:
    """Requires a complete fixed-epoch model and matching test encoder."""
    root = options.recipe / "runs/B"
    complete = hotspot_improvement_common.read(root / "complete.json")
    checkpoint = root / "last.pt"
    if complete["model_sha256"] != hotspot_improvement_common.digest(
        checkpoint,
    ):
        raise ValueError("Checkpoint changed after calibration")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = hotspot_improvement_common.read(
        options.cache_root / "manifest.json",
    )
    if not metadata["complete"] or metadata["baseline_sha256"] != (
        hotspot_improvement_common.digest(options.baseline)
    ):
        raise ValueError("Test cache incomplete or baseline changed")
    configuration = state["configuration"]
    if configuration["backbone_sha256"] != metadata["backbone_sha256"]:
        raise ValueError("Test cache and model encoders differ")
    model = hotspot_improvement_common.build_model().to(options.device)
    model.load_state_dict(state["model"])
    model.eval()
    return {
        "model": model,
        "device": options.device,
        "threshold": complete["calibration"]["threshold"],
        "pool": configuration["pool"],
        "metadata": metadata,
        "model_sha256": complete["model_sha256"],
        "policy": options.policy,
    }


def image_scores(
    row: dict[str, Any],
    context: dict[str, Any],
) -> list[float]:
    """Scores fixed test polygons with the exact trained pooling policy."""
    path = pathlib.Path(row["cache_path"])
    if hotspot_improvement_common.digest(path) != row["cache_sha256"]:
        raise ValueError(f"Test cache changed: {row['image']!r}")
    sample = torch.load(path, weights_only=True)
    with torch.inference_mode():
        features = sample["features"].to(
            device=context["device"],
            dtype=torch.float32,
        )
        probability = context["model"](features[None])[0, 0].sigmoid()
        scores = hotspot_improvement_common.pool(
            probability,
            sample["panel_masks"].to(context["device"]),
            context["pool"],
        ).cpu().tolist()
    if len(scores) != len(row["indices"]) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid test scores: {row['image']!r}")
    return scores


def text_key(image: str, points: list[Any]) -> str:
    """Matches prior visual text only at the exact same image and polygon."""
    return image + json.dumps(np.asarray(points, dtype=float).tolist())


def visual_text_bank() -> dict[str, Any]:
    """Reuses already generated visual reasons without using old decisions."""
    names = (
        BASELINE.name,
        "final_official_anythermal_segmentation896_gray_text_vlm_20261020.json",
        "final_official_best_text_vlm.json",
        "final_official_best_text_vlm_hot.json",
    )
    result: dict[str, Any] = {}
    for name in names:
        path = BASELINE.parent / name
        if not path.exists():
            continue
        for image, objects in hotspot_improvement_common.read(path).items():
            for item in objects:
                if item["label"] != "hotspot" or not item.get("reason"):
                    continue
                result.setdefault(text_key(image, item["points"]), {
                    "reason": item["reason"],
                    "source": str(path),
                })
    return result


def assign_reason(
    item: dict[str, Any],
    image: str,
    context: dict[str, Any],
    new_positive: bool,
) -> str:
    """Preserves known text or reuses a prior exact-polygon visual answer."""
    if not new_positive:
        item["reason"] = item.get("reason") or context["fallback"]
        return "baseline"
    known = context["reason_bank"].get(text_key(image, item["points"]))
    if known is not None:
        item["reason"] = known["reason"]
        return known["source"]
    item["reason"] = context["fallback"]
    return "fixed_fallback"


def apply_scores(
    output: dict[str, Any],
    rows: list[Any],
    context: dict[str, Any],
) -> list[Any]:
    """Changes only IR panel decisions and their reason fields."""
    context["fallback"] = hotspot_improvement_common.read(
        pathlib.Path("data/processed/reason_baseline.json"),
    )["hotspot"]
    predictions = []
    for number, row in enumerate(rows, 1):
        for index, score in zip(row["indices"], image_scores(row, context)):
            item = output[row["image"]][index]
            selected = score >= context["threshold"]
            if context["policy"] == "union" and item["label"] == "hotspot":
                selected = True
            new_positive = selected and item["label"] != "hotspot"
            item["label"] = "hotspot" if selected else "solar_panel"
            text_source = None
            if selected:
                text_source = assign_reason(
                    item,
                    row["image"],
                    context,
                    new_positive,
                )
            else:
                item.pop("reason", None)
                item.pop("root_cause", None)
            predictions.append({
                "image": row["image"],
                "object": index,
                "score": score,
                "selected": selected,
                "new_positive": new_positive,
                "text_source": text_source,
            })
        if number % 50 == 0:
            print(f"MIL candidate scored {number}/696", flush=True)
    return predictions


def audit_geometry(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Rejects any EO, crack, object-order or polygon change."""
    if list(before) != list(after):
        raise ValueError("Image keys or order changed")
    for key, original in before.items():
        if "/EO/" in key and original != after[key]:
            raise ValueError(f"EO changed: {key!r}")
        if len(original) != len(after[key]):
            raise ValueError(f"Object count changed: {key!r}")
        for first, second in zip(original, after[key]):
            if first["points"] != second["points"]:
                raise ValueError(f"Polygon/order changed: {key!r}")
            if first["label"] == "crack" and first != second:
                raise ValueError(f"Crack changed: {key!r}")


def export(options: argparse.Namespace) -> None:
    """Exports a calibrated candidate without tuning on test counts."""
    if options.recipe is None or options.output is None:
        raise ValueError("Export requires --recipe and --output")
    if options.output.exists():
        raise FileExistsError(f"Candidate exists: {str(options.output)!r}")
    context = model_context(options)
    context["reason_bank"] = visual_text_bank()
    baseline = hotspot_improvement_common.read(options.baseline)
    output = copy.deepcopy(baseline)
    predictions = apply_scores(output, context["metadata"]["records"], context)
    audit_geometry(baseline, output)
    colors = set(hotspot_improvement_common.read(pathlib.Path(
        "outputs/experiments/test_IR_false_colour_images.json",
    )))
    report = {
        "path": str(options.output.resolve()),
        "recipe": str(options.recipe.resolve()),
        "threshold": context["threshold"],
        "pool": context["pool"],
        "policy": context["policy"],
        "model_sha256": context["model_sha256"],
        "test_cache_sha256": hotspot_improvement_common.digest(
            options.cache_root / "manifest.json",
        ),
        "hotspots": sum(row["selected"] for row in predictions),
        "color_hotspots": sum(row["selected"] for row in predictions
                              if row["image"] in colors),
        "text_sources": dict(collections.Counter(
            row["text_source"] for row in predictions if row["selected"]
        )),
        "images": len(output),
        "objects": sum(len(items) for items in output.values()),
        "all_geometry_order_eo_crack_preserved": True,
        "official_score": None,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = options.output.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(options.output)
    report["sha256"] = hotspot_improvement_common.digest(options.output)
    destination = options.recipe / "test_native" / options.policy
    hotspot_improvement_common.write(
        destination / "predictions.json",
        predictions,
    )
    hotspot_improvement_common.write(destination / "candidate.json", report)
    print(report, flush=True)


def main() -> None:
    """Runs one independently resumable cache or candidate-export phase."""
    options = arguments()
    torch.set_num_threads(2)
    if options.mode == "cache":
        cache_test(options)
    else:
        export(options)


if __name__ == "__main__":
    main()
