"""Trains a set-wise IR hotspot ranker over all panels in each image.

The competition labels a hotspot as a whole panel, and almost every positive
training image contains exactly one hotspot.  Independent detection and binary
classification objectives do not encode that structure.  This experiment
instead makes every panel in an image compete with a learned ``no hotspot``
choice using a list-wise likelihood.

The input is deliberately model-light: robust thermal statistics from each
rectified panel, normalized relative to every other panel in the same image.
No absolute image coordinates are included.  Cross-validation uses strict
near-duplicate scene groups and reports both clean and palette/JPEG stress
results.

Example:
    python scripts/pipeline/panel_set_ranker.py --device cpu
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import pathlib
from typing import Sequence

import cv2
import numpy as np
import scipy.spatial  # type: ignore[import-untyped]
import sklearn.metrics  # type: ignore[import-untyped]
import torch

from pvdefect.datasets import labelme

# OpenCV publishes extension members dynamically, so pylint cannot inspect them.
# pylint: disable=no-member


_QUANTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
_CROP_SIDE = 64
_INFERNO_LUT = cv2.applyColorMap(
    np.arange(256, dtype=np.uint8).reshape(256, 1),
    cv2.COLORMAP_INFERNO,
).reshape(256, 3).astype(np.float32)
_INFERNO_TREE = scipy.spatial.cKDTree(_INFERNO_LUT)
_PALETTE_GRID_SIZE = 32
_PALETTE_GRID = np.indices(
    (_PALETTE_GRID_SIZE,) * 3,
    dtype=np.float32,
).reshape(3, -1).T
_PALETTE_GRID = _PALETTE_GRID * (256 / _PALETTE_GRID_SIZE) + 4
_INVERSE_PALETTE_LUT = _INFERNO_TREE.query(_PALETTE_GRID)[1].reshape(
    (_PALETTE_GRID_SIZE,) * 3,
).astype(np.uint8)


@dataclasses.dataclass(frozen=True)
class ImageSet:
    """Stores all panel features and labels belonging to one image.

    Attributes:
        sample_id: Stable training image identifier.
        fold: Strict scene-group cross-validation fold.
        features: Feature variants with shape ``(V, N, D)``.
        labels: Boolean hotspot labels with shape ``(N,)``.
    """

    sample_id: str
    fold: int
    features: np.ndarray
    labels: np.ndarray


@dataclasses.dataclass
class EvaluationCounts:
    """Accumulates image-level ranking and decision counts."""

    positive_images: int = 0
    top_one_correct: int = 0
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def record(
        self,
        has_hotspot: bool,
        predicts_hotspot: bool,
        is_correct_panel: bool,
    ) -> None:
        """Records one image decision."""
        if has_hotspot:
            self.positive_images += 1
            self.top_one_correct += int(is_correct_panel)
        correct_detection = (
            has_hotspot and predicts_hotspot and is_correct_panel
        )
        self.true_positive += int(correct_detection)
        self.false_positive += int(
            predicts_hotspot and not correct_detection,
        )
        self.false_negative += int(has_hotspot and not correct_detection)


@dataclasses.dataclass(frozen=True)
class FitConfig:
    """Stores model-fitting settings shared by every strict fold.

    Attributes:
        device: Torch device used for optimization.
        epochs: Number of training passes over image sets.
        seed: Random seed for initialization and batch ordering.
        hidden_size: Width of the nonlinear head, or zero for linear.
    """

    device: torch.device
    epochs: int
    seed: int
    hidden_size: int


class PanelSetRanker(torch.nn.Module):
    """Scores panels jointly against a learned no-hotspot alternative."""

    def __init__(self, feature_count: int, hidden_size: int) -> None:
        super().__init__()
        if hidden_size == 0:
            self.panel_head = torch.nn.Sequential(
                torch.nn.Linear(feature_count, 1),
            )
        else:
            self.panel_head = torch.nn.Sequential(
                torch.nn.Linear(feature_count, hidden_size),
                torch.nn.LayerNorm(hidden_size),
                torch.nn.GELU(),
                torch.nn.Dropout(0.15),
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_size, 1),
            )
        self.null_bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores every panel and the image-level no-hotspot choice.

        Args:
            features: Panel features with shape ``(N, D)``.

        Returns:
            Panel logits and the scalar no-hotspot logit.
        """
        panel_logits = self.panel_head(features).squeeze(1)
        panel_count = max(features.shape[0], 1)
        null_logit = (
            panel_logits.mean() + self.null_bias + math.log(panel_count)
        )
        return panel_logits, null_logit


def _warp_panel(gray: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Extracts one panel as a compact, masked local crop."""
    local_gray, local_mask = _panel_region(gray, points)
    output_size = (_CROP_SIDE, _CROP_SIDE)
    crop = cv2.resize(
        local_gray,
        output_size,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / 255.0
    valid = cv2.resize(
        local_mask,
        output_size,
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    values = crop[valid]
    if values.size < 20:
        return crop
    low, high = np.percentile(values, (2, 98))
    normalized = np.clip((crop - low) / max(high - low, 1e-4), 0.0, 1.0)
    return (normalized * valid).astype(np.float32)


def _panel_region(
    gray: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns a tight image region and polygon mask for one panel."""
    lower = np.floor(points.min(axis=0)).astype(int)
    upper = np.ceil(points.max(axis=0)).astype(int)
    area = cv2.contourArea(points.astype(np.float32))
    margin = max(int(round(np.sqrt(area) * 0.1)), 2)
    image_height, image_width = gray.shape
    x_min = max(lower[0] - margin, 0)
    y_min = max(lower[1] - margin, 0)
    x_max = min(upper[0] + margin + 1, image_width)
    y_max = min(upper[1] + margin + 1, image_height)
    local_points = np.round(points - (x_min, y_min)).astype(np.int32)
    local_gray = gray[y_min:y_max, x_min:x_max]
    local_mask = np.zeros(local_gray.shape, dtype=np.uint8)
    cv2.fillPoly(local_mask, (local_points,), 1)
    return local_gray, local_mask


def _panel_features(gray: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Extracts monotonic-lighting-resistant features from one panel."""
    crop = _warp_panel(gray, points)
    values = crop[crop > 0]
    if values.size < 20:
        values = crop.ravel()
    quantiles = np.percentile(values, _QUANTILES).astype(np.float32)
    smooth = cv2.GaussianBlur(crop, (0, 0), 2.0)
    residual = crop - smooth
    positive_residual = np.maximum(residual, 0.0)
    gradient_x = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    local_max = cv2.GaussianBlur(crop, (0, 0), 1.0).max()
    tail_95 = values >= np.percentile(values, 95)
    return np.concatenate(
        (
            quantiles,
            np.asarray(
                (
                    values.mean(),
                    values.std(),
                    quantiles[-1] - quantiles[4],
                    quantiles[-1] - quantiles[0],
                    positive_residual.max(),
                    np.percentile(positive_residual, 99),
                    positive_residual.mean(),
                    gradient.mean(),
                    np.percentile(gradient, 95),
                    local_max,
                    tail_95.mean(),
                ),
                dtype=np.float32,
            ),
        ),
    )


def _relative_features(panel_features: np.ndarray) -> np.ndarray:
    """Adds within-image robust ranks and centered panel statistics."""
    median = np.median(panel_features, axis=0)
    lower, upper = np.percentile(panel_features, (25, 75), axis=0)
    relative = (panel_features - median) / np.maximum(upper - lower, 1e-3)
    order = np.argsort(np.argsort(panel_features, axis=0), axis=0)
    denominator = max(panel_features.shape[0] - 1, 1)
    ranks = order.astype(np.float32) / denominator
    return np.concatenate((panel_features, relative, ranks), axis=1)


def _image_variants(gray: np.ndarray) -> tuple[np.ndarray, ...]:
    """Builds clean and deterministic domain-shift stress variants."""
    non_black = gray[gray > 5]
    low, high = np.percentile(non_black, (1, 99))
    stretched = np.where(
        gray > 5,
        np.clip(
            (gray.astype(np.float32) - low) / max(high - low, 1.0) * 255,
            0,
            255,
        ),
        0,
    ).astype(np.uint8)
    colour = cv2.applyColorMap(stretched, cv2.COLORMAP_INFERNO)
    colour[gray <= 5] = 0
    encoded = cv2.imencode(
        ".jpg",
        colour,
        (cv2.IMWRITE_JPEG_QUALITY, 90),
    )[1]
    compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if compressed is None:
        raise ValueError("OpenCV failed to decode the synthetic JPEG image")
    palette_indices = np.minimum(
        compressed.astype(np.uint16) // (256 // _PALETTE_GRID_SIZE),
        _PALETTE_GRID_SIZE - 1,
    )
    stressed = _INVERSE_PALETTE_LUT[
        palette_indices[:, :, 0],
        palette_indices[:, :, 1],
        palette_indices[:, :, 2],
    ]
    stressed[compressed.sum(axis=2) < 30] = 0
    return gray, stressed


def _build_sets(
    train_root: pathlib.Path,
    splits_path: pathlib.Path,
    workers: int,
) -> list[ImageSet]:
    """Extracts feature sets for all labelled IR images."""
    split_data = json.loads(splits_path.read_text(encoding="utf-8"))
    fold_of = dict(zip(split_data["ids"], split_data["fold"]))
    samples = labelme.load_train(train_root, "IR")
    tasks = [(sample, int(fold_of[sample.sample_id])) for sample in samples]
    image_sets = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
    ) as executor:
        extracted = executor.map(_extract_sample, tasks)
        for index, image_set in enumerate(extracted, start=1):
            image_sets.append(image_set)
            if index % 100 == 0 or index == 1:
                print(
                    f"Extracted {index}/{len(samples)} image sets",
                    flush=True,
                )
    return image_sets


def _extract_sample(task: tuple[labelme.Sample, int]) -> ImageSet:
    """Extracts every panel feature variant for one labelled image."""
    sample, fold = task
    shapes = [
        shape
        for shape in sample.shapes
        if shape.label in ("solar_panel", "hotspot")
        and cv2.contourArea(shape.points.astype(np.float32)) >= 20
    ]
    gray = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read IR image {sample.image_path!s}")
    variants = []
    for variant in _image_variants(gray):
        base_features = np.stack(
            [_panel_features(variant, shape.points) for shape in shapes],
        )
        variants.append(_relative_features(base_features))
    return ImageSet(
        sample_id=sample.sample_id,
        fold=fold,
        features=np.stack(variants).astype(np.float32),
        labels=np.asarray([shape.label == "hotspot" for shape in shapes]),
    )


def _save_feature_cache(
    cache_path: pathlib.Path,
    image_sets: Sequence[ImageSet],
) -> None:
    """Saves variable-length image sets as flat NumPy arrays."""
    counts = np.asarray(
        [item.labels.size for item in image_sets],
        dtype=np.int32,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        sample_ids=np.asarray([item.sample_id for item in image_sets]),
        folds=np.asarray([item.fold for item in image_sets], dtype=np.int8),
        counts=counts,
        features=np.concatenate(
            [item.features for item in image_sets],
            axis=1,
        ),
        labels=np.concatenate([item.labels for item in image_sets]),
    )


def _load_feature_cache(cache_path: pathlib.Path) -> list[ImageSet]:
    """Loads image sets created by :func:`_save_feature_cache`."""
    cache = np.load(cache_path, allow_pickle=False)
    sample_ids = cache["sample_ids"]
    folds = cache["folds"]
    features = cache["features"]
    labels = cache["labels"]
    offsets = np.concatenate(((0,), np.cumsum(cache["counts"])))
    image_sets = []
    for index, sample_id in enumerate(sample_ids):
        start, end = offsets[index:index + 2]
        image_sets.append(
            ImageSet(
                sample_id=str(sample_id),
                fold=int(folds[index]),
                features=features[:, start:end],
                labels=labels[start:end],
            ),
        )
    return image_sets


def _load_embedding_cache(cache_path: pathlib.Path) -> list[ImageSet]:
    """Loads panel embeddings produced by ``panel_roi.py`` by image set."""
    cache = np.load(cache_path, allow_pickle=False)
    clean = ~cache["jitter"].astype(bool)
    features = cache["feats"][clean].astype(np.float32)
    labels = cache["y"][clean].astype(bool)
    folds = cache["fold"][clean]
    image_ids = cache["img"][clean]
    image_sets = []
    for sample_id in dict.fromkeys(image_ids.tolist()):
        selected = image_ids == sample_id
        selected_folds = np.unique(folds[selected])
        if selected_folds.size != 1:
            raise ValueError(
                f"Image {sample_id!r} spans multiple strict folds",
            )
        image_sets.append(
            ImageSet(
                sample_id=str(sample_id),
                fold=int(selected_folds[0]),
                features=features[selected][None],
                labels=labels[selected],
            ),
        )
    return image_sets


def transform_panel_embeddings(
    features: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Removes image-common embedding components to reduce domain shortcuts.

    Args:
        features: Panel embeddings with shape ``(N, D)``.
        mode: One of ``raw``, ``mean_center``, ``median_center``,
            ``cosine_center``, ``cosine_knn_center``, or
            ``cosine_global_local``.

    Returns:
        Transformed embeddings with the same panel order.

    Raises:
        ValueError: If ``mode`` is unsupported.
    """
    if mode == "raw":
        return features
    if mode == "mean_center":
        return features - features.mean(axis=0, keepdims=True)
    if mode == "median_center":
        return features - np.median(features, axis=0, keepdims=True)
    if mode == "cosine_center":
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized = features / np.maximum(norms, 1e-8)
        return normalized - normalized.mean(axis=0, keepdims=True)
    if mode == "cosine_knn_center":
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized = features / np.maximum(norms, 1e-8)
        if len(normalized) == 1:
            return np.zeros_like(normalized)
        similarities = normalized @ normalized.T
        np.fill_diagonal(similarities, -np.inf)
        neighbor_count = min(5, len(normalized) - 1)
        neighbor_indices = np.argsort(similarities, axis=1)[
            :, -neighbor_count:
        ]
        local_centers = np.stack(
            [normalized[indices].mean(axis=0) for indices in neighbor_indices],
        )
        return normalized - local_centers
    if mode == "cosine_global_local":
        global_features = transform_panel_embeddings(
            features,
            "cosine_center",
        )
        local_features = transform_panel_embeddings(
            features,
            "cosine_knn_center",
        )
        return np.concatenate((global_features, local_features), axis=1)
    raise ValueError(f"Unsupported embedding transform {mode!r}")


def _transform_embedding_sets(
    image_sets: Sequence[ImageSet],
    mode: str,
) -> list[ImageSet]:
    """Applies one domain-invariant transform within every image set."""
    transformed = []
    for item in image_sets:
        variants = [
            transform_panel_embeddings(features, mode)
            for features in item.features
        ]
        transformed.append(
            dataclasses.replace(
                item,
                features=np.stack(variants).astype(np.float32),
            ),
        )
    return transformed


def _train_fold(
    image_sets: Sequence[ImageSet],
    validation_fold: int,
    config: FitConfig,
) -> PanelSetRanker:
    """Trains one strict-fold set ranker."""
    training_sets = [item for item in image_sets if item.fold != validation_fold]
    return _fit_sets(
        training_sets,
        config,
        validation_fold,
    )


def _fit_sets(
    training_sets: Sequence[ImageSet],
    config: FitConfig,
    run_id: int | str,
) -> PanelSetRanker:
    """Fits one panel-set ranker on the supplied image sets."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    feature_count = training_sets[0].features.shape[2]
    model = PanelSetRanker(
        feature_count,
        hidden_size=config.hidden_size,
    ).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-3,
        weight_decay=1e-3,
    )
    for epoch in range(config.epochs):
        mean_loss = _train_epoch(
            model,
            training_sets,
            optimizer,
            config.device,
            rng,
        )
        if (epoch + 1) % 25 == 0:
            print(
                f"run={run_id} epoch={epoch + 1} "
                f"loss={mean_loss:.4f}",
                flush=True,
            )
    return model.eval()


def _train_epoch(
    model: PanelSetRanker,
    training_sets: Sequence[ImageSet],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    rng: np.random.Generator,
) -> float:
    """Runs one randomized feature-variant training epoch."""
    model.train()
    running_loss = 0.0
    order = rng.permutation(len(training_sets))
    for start in range(0, len(order), 32):
        batch_indices = order[start:start + 32]
        batch = [training_sets[index] for index in batch_indices]
        optimizer.zero_grad()
        loss = _batch_listwise_loss(model, batch, device)
        loss.backward()
        running_loss += float(loss.detach()) * len(batch)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return running_loss / len(training_sets)


def _batch_listwise_loss(
    model: PanelSetRanker,
    batch: Sequence[ImageSet],
    device: torch.device,
) -> torch.Tensor:
    """Computes list losses plus clean/stress ranking consistency."""
    feature_arrays = [
        item.features[variant_index]
        for item in batch
        for variant_index in range(item.features.shape[0])
    ]
    all_features = torch.from_numpy(np.concatenate(feature_arrays)).to(device)
    all_logits = model.panel_head(all_features).squeeze(1)
    losses = []
    offset = 0
    for item in batch:
        panel_count = item.labels.size
        variant_logits = []
        for _ in range(item.features.shape[0]):
            variant_logits.append(all_logits[offset:offset + panel_count])
            offset += panel_count
        losses.append(
            _image_variant_loss(model, variant_logits, item.labels, device),
        )
    return torch.stack(losses).mean()


def _image_variant_loss(
    model: PanelSetRanker,
    variant_logits: Sequence[torch.Tensor],
    labels_array: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Scores every domain variant and aligns their relative panel ranks."""
    labels = torch.from_numpy(labels_array).to(device)
    losses = []
    for panel_logits in variant_logits:
        null_logit = (
            panel_logits.mean()
            + model.null_bias
            + math.log(max(labels_array.size, 1))
        )
        denominator = torch.logsumexp(
            torch.cat((panel_logits, null_logit.reshape(1))),
            dim=0,
        )
        numerator = (
            torch.logsumexp(panel_logits[labels], dim=0)
            if torch.any(labels)
            else null_logit
        )
        losses.append(denominator - numerator)
    total_loss = torch.stack(losses).mean()
    if len(variant_logits) > 1:
        centered = [logits - logits.mean() for logits in variant_logits]
        total_loss += 0.1 * (centered[0] - centered[1]).square().mean()
    return total_loss


def _evaluate_variant(
    model: PanelSetRanker,
    image_sets: Sequence[ImageSet],
    validation_fold: int,
    variant_index: int,
    device: torch.device,
) -> dict[str, float | int]:
    """Evaluates ranking and full hotspot decisions for one variant."""
    counts = EvaluationCounts()
    labels_all = []
    scores_all = []
    model.eval()
    with torch.no_grad():
        for item in image_sets:
            if item.fold != validation_fold:
                continue
            scores, has_hotspot, predicts_hotspot, is_correct_panel = (
                _score_image(model, item, variant_index, device)
            )
            counts.record(has_hotspot, predicts_hotspot, is_correct_panel)
            labels_all.extend(item.labels.tolist())
            scores_all.extend(scores.tolist())
    return _evaluation_metrics(counts, labels_all, scores_all)


def _score_image(
    model: PanelSetRanker,
    item: ImageSet,
    variant_index: int,
    device: torch.device,
) -> tuple[np.ndarray, bool, bool, bool]:
    """Scores one panel set and returns its discrete decision."""
    features = torch.from_numpy(item.features[variant_index]).to(device)
    panel_logits, null_logit = model(features)
    scores = panel_logits.cpu().numpy()
    predicted_index = int(np.argmax(scores))
    return (
        scores,
        bool(item.labels.any()),
        bool(panel_logits[predicted_index] > null_logit),
        bool(item.labels[predicted_index]),
    )


def _evaluation_metrics(
    counts: EvaluationCounts,
    labels_all: Sequence[bool],
    scores_all: Sequence[float],
) -> dict[str, float | int]:
    """Converts accumulated decisions into report metrics."""
    precision = counts.true_positive / max(
        counts.true_positive + counts.false_positive,
        1,
    )
    recall = counts.true_positive / max(
        counts.true_positive + counts.false_negative,
        1,
    )
    f1_score = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "positive_images": counts.positive_images,
        "top1_correct": counts.top_one_correct,
        "top1_accuracy": (
            counts.top_one_correct / max(counts.positive_images, 1)
        ),
        "decision_tp": counts.true_positive,
        "decision_fp": counts.false_positive,
        "decision_fn": counts.false_negative,
        "decision_precision": precision,
        "decision_recall": recall,
        "decision_f1": f1_score,
        "panel_auc": float(sklearn.metrics.roc_auc_score(labels_all, scores_all)),
        "panel_ap": float(
            sklearn.metrics.average_precision_score(labels_all, scores_all),
        ),
    }


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-root",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/9_16_train_set/train"),
    )
    parser.add_argument(
        "--splits",
        type=pathlib.Path,
        default=pathlib.Path("data/processed/splits_strict.json"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--feature-cache",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/panel_set_ranker_features.npz",
        ),
    )
    parser.add_argument(
        "--embedding-cache",
        type=pathlib.Path,
        help="optional panel_roi.py embedding cache instead of statistics",
    )
    parser.add_argument(
        "--embedding-transform",
        choices=(
            "raw",
            "mean_center",
            "median_center",
            "cosine_center",
            "cosine_knn_center",
            "cosine_global_local",
        ),
        default="raw",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/panel_set_ranker_strict_cv.json",
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/checkpoints/panel_set_ranker_dino_all.pt",
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Runs strict-group cross-validation for the set-wise ranker."""
    args = _parse_args()
    fit_config = FitConfig(
        device=torch.device(args.device),
        epochs=args.epochs,
        seed=args.seed,
        hidden_size=args.hidden_size,
    )
    if args.embedding_cache is not None:
        image_sets = _load_embedding_cache(args.embedding_cache)
        image_sets = _transform_embedding_sets(
            image_sets,
            args.embedding_transform,
        )
        print(f"Loaded embedding cache {args.embedding_cache!s}", flush=True)
    elif args.feature_cache.exists():
        image_sets = _load_feature_cache(args.feature_cache)
        print(f"Loaded feature cache {args.feature_cache!s}", flush=True)
    else:
        image_sets = _build_sets(args.train_root, args.splits, args.workers)
        _save_feature_cache(args.feature_cache, image_sets)
        print(f"Saved feature cache {args.feature_cache!s}", flush=True)
    if args.train_all:
        model = _fit_sets(
            image_sets,
            config=fit_config,
            run_id="all",
        )
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "feature_count": image_sets[0].features.shape[2],
                "embedding_transform": args.embedding_transform,
                "hidden_size": args.hidden_size,
                "state_dict": model.cpu().state_dict(),
            },
            args.checkpoint,
        )
        print(f"Saved checkpoint to {args.checkpoint!s}", flush=True)
        return
    folds = (
        [args.fold]
        if args.fold is not None
        else sorted({item.fold for item in image_sets})
    )
    results = {}
    for fold in folds:
        model = _train_fold(
            image_sets,
            validation_fold=fold,
            config=fit_config,
        )
        fold_results = {}
        variant_names = (
            ("embedding",)
            if image_sets[0].features.shape[0] == 1
            else ("clean", "roundtrip_stress")
        )
        for variant_index, variant_name in enumerate(variant_names):
            metrics = _evaluate_variant(
                model,
                image_sets,
                validation_fold=fold,
                variant_index=variant_index,
                device=fit_config.device,
            )
            fold_results[variant_name] = metrics
            print(
                f"fold={fold} variant={variant_name} "
                f"top1={metrics['top1_accuracy']:.3f} "
                f"decision_f1={metrics['decision_f1']:.3f} "
                f"P={metrics['decision_precision']:.3f} "
                f"R={metrics['decision_recall']:.3f}",
                flush=True,
            )
        results[str(fold)] = fold_results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved results to {args.output!s}", flush=True)


if __name__ == "__main__":
    main()
