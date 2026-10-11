"""Applies the DINOv3 set-wise hotspot ranker to test panel proposals.

Every IR polygon from an existing high-recall submission is embedded with the
same rectified-panel DINOv3 representation used for training.  The set-wise
head then chooses either one panel or the image-level no-hotspot alternative.
Two outputs are written: the model's direct null decision and a one-per-image
top-K candidate matching the labelled training image prior.

Example:
    python -m scripts.pipeline.panel_set_dino_test --device 0
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
from typing import Sequence

import cv2
import numpy as np
import torch

from scripts.pipeline import dino_seg
from scripts.pipeline import panel_set_ranker


# OpenCV publishes extension members dynamically, so pylint cannot inspect them.
# pylint: disable=no-member

_SIDE = 224
_MARGIN = 0.10
_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_STANDARD_DEVIATION = np.asarray(
    (0.229, 0.224, 0.225),
    dtype=np.float32,
)


def _quad_of(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Approximates a polygon as an ordered quadrilateral."""
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
    perimeter = cv2.arcLength(hull, True)
    quad = None
    for epsilon in np.linspace(0.005, 0.25, 60) * perimeter:
        approximation = cv2.approxPolyDP(
            hull,
            epsilon,
            True,
        ).reshape(-1, 2)
        if len(approximation) == 4:
            quad = approximation.astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    coordinate_sum = quad.sum(axis=1)
    coordinate_difference = np.diff(quad, axis=1)[:, 0]
    return np.asarray(
        (
            quad[np.argmin(coordinate_sum)],
            quad[np.argmin(coordinate_difference)],
            quad[np.argmax(coordinate_sum)],
            quad[np.argmax(coordinate_difference)],
        ),
        dtype=np.float32,
    )


def _rectify(gray: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perspective-rectifies one panel with context and no stretching."""
    center = quad.mean(axis=0)
    expanded = center + (quad - center) * (1 + 2 * _MARGIN)
    width = float((
        np.linalg.norm(expanded[1] - expanded[0])
        + np.linalg.norm(expanded[2] - expanded[3])
    ) / 2)
    height = float((
        np.linalg.norm(expanded[3] - expanded[0])
        + np.linalg.norm(expanded[2] - expanded[1])
    ) / 2)
    scale = _SIDE / max(width, height, 1e-3)
    target_width = max(int(round(width * scale)), 4)
    target_height = max(int(round(height * scale)), 4)
    offset_x = (_SIDE - target_width) // 2
    offset_y = (_SIDE - target_height) // 2
    destination = np.asarray(
        (
            (offset_x, offset_y),
            (offset_x + target_width, offset_y),
            (offset_x + target_width, offset_y + target_height),
            (offset_x, offset_y + target_height),
        ),
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(expanded, destination)
    crop = cv2.warpPerspective(
        gray,
        transform,
        (_SIDE, _SIDE),
        flags=cv2.INTER_LINEAR,
    )
    valid = cv2.warpPerspective(
        np.ones_like(gray, dtype=np.uint8),
        transform,
        (_SIDE, _SIDE),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    return crop, valid


def _to_channels(crop: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Creates the robust grey triplet used by training feature extraction."""
    values = crop[valid] if valid.sum() > 20 else crop.ravel()
    low, high = np.percentile(values, (2, 98))
    normalized = (
        np.clip((crop - low) / max(high - low, 1e-3), 0, 1) * valid
    )
    return np.stack((normalized,) * 3, axis=-1).astype(np.float32)


def _embed(
    encoder: dino_seg.Dino,
    crops: Sequence[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Pools DINOv3 patch tokens into mean-plus-max panel embeddings."""
    images = np.stack(crops)
    normalized = ((images - _MEAN) / _STANDARD_DEVIATION).astype(np.float32)
    inputs = torch.from_numpy(normalized).permute(0, 3, 1, 2).to(device)
    with torch.no_grad():
        features = encoder(inputs)
    return torch.cat(
        (features.mean((2, 3)), features.amax((2, 3))),
        dim=1,
    ).cpu().numpy().astype(np.float32)


def _flush_embeddings(
    encoder: dino_seg.Dino,
    crops: list[np.ndarray],
    references: list[tuple[str, int]],
    output: dict[str, list[np.ndarray | None]],
    device: torch.device,
) -> None:
    """Embeds a crop buffer and assigns results to their image sets."""
    if not crops:
        return
    embeddings = _embed(encoder, crops, device)
    for reference, embedding in zip(references, embeddings):
        key, index = reference
        output[key][index] = embedding
    crops.clear()
    references.clear()


def _append_image_crops(
    key: str,
    objects: Sequence[dict],
    image_root: pathlib.Path,
    crops: list[np.ndarray],
    references: list[tuple[str, int]],
) -> None:
    """Adds all rectified panel crops from one image to a batch buffer."""
    gray = cv2.imread(
        str(image_root / key),
        cv2.IMREAD_GRAYSCALE,
    )
    if gray is None:
        raise FileNotFoundError(f"Could not read test IR image {key!r}")
    gray_float = gray.astype(np.float32) / 255
    for object_index, item in enumerate(objects):
        crop, valid = _rectify(gray_float, _quad_of(item["points"]))
        crops.append(_to_channels(crop, valid))
        references.append((key, object_index))


def _extract_test_embeddings(
    submission: dict[str, list[dict]],
    image_root: pathlib.Path,
    encoder: dino_seg.Dino,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Extracts DINOv3 embeddings for every proposed IR panel."""
    output: dict[str, list[np.ndarray | None]] = {
        key: [None] * len(objects)
        for key, objects in submission.items()
        if "/IR/" in key and objects
    }
    crops: list[np.ndarray] = []
    references: list[tuple[str, int]] = []
    for image_index, (key, objects) in enumerate(output.items(), start=1):
        _append_image_crops(
            key,
            submission[key],
            image_root,
            crops,
            references,
        )
        if len(crops) >= batch_size:
            _flush_embeddings(
                encoder,
                crops,
                references,
                output,
                device,
            )
        if image_index % 100 == 0:
            print(f"Embedded {image_index}/{len(output)} test images", flush=True)
    _flush_embeddings(encoder, crops, references, output, device)
    completed = {}
    for key, features in output.items():
        complete_features = []
        for feature in features:
            if feature is None:
                raise RuntimeError(f"Missing one or more embeddings for {key!r}")
            complete_features.append(feature)
        completed[key] = np.stack(complete_features)
    return completed


def _load_ranker(
    checkpoint_path: pathlib.Path,
    device: torch.device,
) -> tuple[panel_set_ranker.PanelSetRanker, str]:
    """Loads the all-training-images set-wise head."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model = panel_set_ranker.PanelSetRanker(
        feature_count=int(checkpoint["feature_count"]),
        hidden_size=int(checkpoint.get("hidden_size", 64)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    transform = str(checkpoint.get("embedding_transform", "raw"))
    return model.eval(), transform


def _save_embeddings(
    embeddings: dict[str, np.ndarray],
    output_path: pathlib.Path,
) -> None:
    """Saves variable-length image sets in one portable NumPy archive."""
    keys = list(embeddings)
    counts = np.asarray([len(embeddings[key]) for key in keys], dtype=np.int64)
    offsets = np.concatenate((np.asarray((0,)), np.cumsum(counts)))
    features = np.concatenate([embeddings[key] for key in keys])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        features=features,
        keys=np.asarray(keys),
        offsets=offsets,
    )


def _load_embeddings(input_path: pathlib.Path) -> dict[str, np.ndarray]:
    """Loads image-set embeddings written by `_save_embeddings`."""
    archive = np.load(input_path)
    features = archive["features"]
    keys = archive["keys"]
    offsets = archive["offsets"]
    return {
        str(key): features[offsets[index]:offsets[index + 1]]
        for index, key in enumerate(keys)
    }


def _score_sets(
    model: panel_set_ranker.PanelSetRanker,
    embeddings: dict[str, np.ndarray],
    embedding_transform: str,
    device: torch.device,
) -> list[tuple[float, str, int, bool]]:
    """Returns null-relative best-panel margins for every IR image."""
    scores = []
    with torch.no_grad():
        for key, features in embeddings.items():
            transformed = panel_set_ranker.transform_panel_embeddings(
                features,
                embedding_transform,
            )
            inputs = torch.from_numpy(transformed).to(device)
            panel_logits, null_logit = model(inputs)
            index = int(torch.argmax(panel_logits))
            margin = float((panel_logits[index] - null_logit).cpu())
            scores.append((margin, key, index, margin > 0))
    return scores


def _emit(
    base: dict[str, list[dict]],
    selected: set[tuple[str, int]],
    reason: str,
    output_path: pathlib.Path,
) -> None:
    """Relabels IR proposals according to a set-wise selection."""
    output = copy.deepcopy(base)
    for key, objects in output.items():
        if "/IR/" not in key:
            continue
        for index, item in enumerate(objects):
            if (key, index) in selected:
                item["label"] = "hotspot"
                item["reason"] = reason
            else:
                item["label"] = "solar_panel"
                item.pop("reason", None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/submissions/uploaded/final_official_A_gray_c0.25.json",
        ),
    )
    parser.add_argument(
        "--image-root",
        type=pathlib.Path,
        default=pathlib.Path("data/processed/test_ir_gray"),
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/panel_set_ranker_dino_all.pt",
        ),
    )
    parser.add_argument(
        "--model-path",
        type=pathlib.Path,
        default=pathlib.Path(
            "/tmp2/richard/models/dinov3/"
            "dinov3-vitb16-pretrain-lvd1689m",
        ),
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=286)
    parser.add_argument(
        "--embedding-cache",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/panel_set_dino_test_embeddings.npz",
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=pathlib.Path,
        default=pathlib.Path("outputs/predictions/det_panel_set_dino"),
    )
    parser.add_argument(
        "--summary",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/panel_set_dino_test_summary.json",
        ),
    )
    return parser.parse_args()


def _load_or_extract_embeddings(
    args: argparse.Namespace,
    base: dict[str, list[dict]],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Loads cached test embeddings or extracts and caches them once."""
    if args.embedding_cache.exists():
        return _load_embeddings(args.embedding_cache)
    encoder = dino_seg.Dino(str(args.model_path), str(device))
    embeddings = _extract_test_embeddings(
        base,
        args.image_root,
        encoder,
        device,
        args.batch_size,
    )
    _save_embeddings(embeddings, args.embedding_cache)
    del encoder
    torch.cuda.empty_cache()
    return embeddings


def main() -> None:
    """Extracts test embeddings and writes direct and prior-matched outputs."""
    args = _parse_args()
    device = torch.device(
        f"cuda:{args.device}" if args.device.isdigit() else args.device,
    )
    base = json.loads(args.base.read_text(encoding="utf-8"))
    embeddings = _load_or_extract_embeddings(args, base, device)
    model, embedding_transform = _load_ranker(args.checkpoint, device)
    scores = _score_sets(
        model,
        embeddings,
        embedding_transform,
        device,
    )
    direct = {(key, index) for _, key, index, chosen in scores if chosen}
    ranked = sorted(scores, reverse=True)
    prior_matched = {(key, index) for _, key, index, _ in ranked[:args.top_k]}
    reason = next(
        item["reason"]
        for objects in base.values()
        for item in objects
        if item["label"] == "hotspot"
    )
    direct_path = args.output_prefix.with_name(
        f"{args.output_prefix.name}_direct.json",
    )
    prior_path = args.output_prefix.with_name(
        f"{args.output_prefix.name}_top{args.top_k}.json",
    )
    _emit(base, direct, reason, direct_path)
    _emit(base, prior_matched, reason, prior_path)
    margins = np.asarray([score[0] for score in scores])
    summary = {
        "images": len(scores),
        "direct_hotspots": len(direct),
        "top_k_hotspots": len(prior_matched),
        "embedding_transform": embedding_transform,
        "margin_percentiles": {
            str(percentile): float(np.percentile(margins, percentile))
            for percentile in (1, 10, 25, 50, 75, 90, 99)
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote {direct_path!s} and {prior_path!s}", flush=True)


if __name__ == "__main__":
    main()
