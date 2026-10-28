"""Caches frozen spatial features and distinct panel/local-box targets.

Example:
    python -m scripts.pipeline.cache_hotspot_improvement --phase real

Real official inputs reuse the verified896 frozen encoder cache. Synthetic
and external images use the identical raw encoder, resize and normalization.
"""

import argparse
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import PIL.ImageDraw
import torch

from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import train_anythermal_segmentation


def image_tensor(
    row: dict[str, Any],
    context: dict[str, Any],
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Verifies decoded image identity and matches the shared normalization."""
    with PIL.Image.open(row["image_path"]) as opened:
        original = opened.size
        image = opened.convert("RGB")
        identity = hashlib.sha256(np.array(image).tobytes()).hexdigest()
        if "pixel_sha256" in row and identity != row["pixel_sha256"]:
            raise ValueError(f"Source pixels changed for {row['id']!r}")
        image = image.resize(
            hotspot_improvement_common.dimensions(original),
            PIL.Image.Resampling.BILINEAR,
        )
        value = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    mean = torch.tensor(context["processor"]["image_mean"])[:, None, None]
    deviation = torch.tensor(context["processor"]["image_std"])[:, None, None]
    return (value - mean) / deviation, original


def features(
    row: dict[str, Any],
    context: dict[str, Any],
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Loads exactly identified old features or encodes a new image."""
    value, original = image_tensor(row, context)
    if row["source"] == "official":
        identity = json.dumps(
            (
                row["label_sha256"],
                hotspot_improvement_common.digest(
                    pathlib.Path(row["image_path"])
                ),
                context["backbone_sha256"],
                896,
                context["processor"],
            ),
            sort_keys=True,
        )
        digest = hashlib.sha256(identity.encode()).hexdigest()
        cached = hotspot_improvement_common.SEGMENTATION / "frozen_features_896"
        cached = cached / f"{row['original_id']}_{digest}.pt"
        saved = torch.load(cached, weights_only=True)
        return saved["features"], original
    with torch.inference_mode():
        tokens = context["encoder"](
            pixel_values=value[None].to(
                device=context["device"],
                dtype=torch.float16,
            ),
        ).last_hidden_state[:, 1:]
        encoded = (
            tokens.transpose(1, 2)
            .reshape(
                768,
                value.shape[1] // 14,
                value.shape[2] // 14,
            )
            .cpu()
            .contiguous()
        )
    return encoded, original


def conflict_pixels(
    row: dict[str, Any],
    original: tuple[int, int],
) -> np.ndarray:
    """Ignores actual normal/abnormal polygon overlap before patch averaging."""
    resized = hotspot_improvement_common.dimensions(original)
    classes = []
    for label in ("solar_panel", "hotspot"):
        mask = PIL.Image.new("L", resized)
        drawing = PIL.ImageDraw.Draw(mask)
        for panel in row["panels"]:
            if panel["label"] != label:
                continue
            points = []
            for point in panel["points"]:
                points.append(
                    (
                        point[0] * resized[0] / original[0],
                        point[1] * resized[1] / original[1],
                    )
                )
            drawing.polygon(points, fill=1)
        classes.append(np.array(mask, dtype=bool))
    return classes[0] & classes[1]


def prepare_sample(
    row: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Builds separate whole-panel bags and positive local-presence targets."""
    encoded, original = features(row, context)
    panels = [shape["points"] for shape in row["panels"]]
    labels = [float(shape["label"] == "hotspot") for shape in row["panels"]]
    ignore = conflict_pixels(row, original)
    sample = {
        "features": encoded,
        "panel_masks": hotspot_improvement_common.masks(
            panels,
            original,
            ignore,
        ),
        "panel_labels": torch.tensor(labels, dtype=torch.float32),
        "local_masks": hotspot_improvement_common.masks(
            row["local_boxes"],
            original,
        ),
    }
    for key in ("panel_masks", "local_masks"):
        if sample[key].shape[-2:] != encoded.shape[-2:]:
            raise ValueError(f"Mask/features misaligned for {row['id']!r}")
    if not torch.isfinite(encoded).all():
        raise ValueError(f"Nonfinite features for {row['id']!r}")
    return sample


def reusable_samples(
    roots: list[pathlib.Path],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Reuses exact manifest rows only with matching encoder and cache hash."""
    result = {}
    for root in roots:
        manifest_path = root / "manifest.json"
        saved = hotspot_improvement_common.read(root / "real_features.json")
        if not saved["complete"] or saved["backbone_sha256"] != (
            context["backbone_sha256"]
        ):
            raise ValueError("Reuse cache encoder is incomplete or different")
        if saved["source_manifest_sha256"] != (
            hotspot_improvement_common.digest(manifest_path)
        ):
            raise ValueError("Reuse manifest changed after caching")
        metadata = {row["id"]: row for row in saved["records"]}
        for row in hotspot_improvement_common.read(manifest_path):
            result[json.dumps(row, sort_keys=True)] = metadata[row["id"]]
    return result


def cache_record(
    row: dict[str, Any],
    context: dict[str, Any],
    destination: pathlib.Path,
) -> dict[str, Any]:
    """Validates an existing sample or creates a cache with exact lineage."""
    reused = context["reusable"].get(json.dumps(row, sort_keys=True))
    if reused is not None:
        path = pathlib.Path(reused["cache_path"])
        if hotspot_improvement_common.digest(path) != reused["cache_sha256"]:
            raise ValueError(f"Reuse cache changed for {row['id']!r}")
        return reused
    identity = json.dumps(
        {
            "row": row,
            "encoder": context["backbone_sha256"],
            "processor": context["processor"],
            "schema": "panel-bags-local-presence-v1",
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()
    path = destination / f"{row['id']}_{digest}.pt"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        torch.save(prepare_sample(row, context), temporary)
        temporary.replace(path)
    return {
        "id": row["id"],
        "source": row["source"],
        "split": row["split"],
        "task": row["task"],
        "scene_group": row.get("scene_group"),
        "source_group": row.get("source_group"),
        "cache_path": str(path.resolve()),
        "cache_sha256": hotspot_improvement_common.digest(path),
    }


def main() -> None:
    """Writes one bounded feature phase with checkpoint identity and targets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("real", "synthetic"), required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=hotspot_improvement_common.ROOT,
    )
    parser.add_argument("--reuse-root", type=pathlib.Path, action="append")
    options = parser.parse_args()
    root = options.root
    source = root / "manifest.json"
    if options.phase == "synthetic":
        source = root / "synthetic/manifest.json"
    rows = hotspot_improvement_common.read(source)
    torch.set_num_threads(2)
    context = train_anythermal_segmentation.make_context(
        argparse.Namespace(
            size=896,
            device=options.device,
        )
    )
    destination = root / (options.phase + "_cache")
    destination.mkdir(exist_ok=True)
    context["reusable"] = reusable_samples(options.reuse_root or [], context)
    records = []
    for index, row in enumerate(rows, 1):
        records.append(cache_record(row, context, destination))
        if index % 50 == 0 or index == len(rows):
            print(f"{options.phase} cached {index}/{len(rows)}", flush=True)
    hotspot_improvement_common.write(
        root / (options.phase + "_features.json"),
        {
            "source_manifest_sha256": hotspot_improvement_common.digest(source),
            "backbone_sha256": context["backbone_sha256"],
            "records": records,
            "complete": True,
        },
    )


if __name__ == "__main__":
    main()
