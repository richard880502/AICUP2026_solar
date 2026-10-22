"""Shares spatial pooling and artifact helpers for the hotspot factorial study.

Example:
    python -m scripts.pipeline.train_hotspot_improvement --help

The same trainable local score map receives official panel-bag supervision
and external positive-box presence supervision. Unannotated external regions
are never assigned normal panel labels.
"""

import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import PIL.ImageDraw
import torch
import torch.nn.functional

ROOT = pathlib.Path("outputs/experiments/hotspot_improvement_20261020")
SEGMENTATION = pathlib.Path(
    "outputs/experiments/anythermal_segmentation_20261020",
)
ENCODER = pathlib.Path("data/external/anythermal")


def read(path: pathlib.Path) -> Any:
    """Loads a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: pathlib.Path, value: Any) -> None:
    """Writes JSON through an atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def digest(path: pathlib.Path) -> str:
    """Identifies exact file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dimensions(original: tuple[int, int]) -> tuple[int, int]:
    """Matches the existing 896-pixel frozen-feature transform."""
    scale = 896 / max(original)
    return (
        max(14, round(original[0] * scale / 14) * 14),
        max(14, round(original[1] * scale / 14) * 14),
    )


def masks(
    polygons: list[Any],
    original: tuple[int, int],
    ignore: np.ndarray | None = None,
) -> torch.Tensor:
    """Rasterizes area-coverage masks on the native patch grid."""
    resized = dimensions(original)
    grid = (resized[0] // 14, resized[1] // 14)
    result = []
    for polygon in polygons:
        mask = PIL.Image.new("L", resized)
        points = []
        for point in polygon:
            points.append(
                (
                    point[0] * resized[0] / original[0],
                    point[1] * resized[1] / original[1],
                )
            )
        PIL.ImageDraw.Draw(mask).polygon(points, fill=255)
        if ignore is not None:
            values = np.array(mask)
            values[ignore] = 0
            mask = PIL.Image.fromarray(values)
        values = np.array(mask.resize(grid, PIL.Image.Resampling.BOX))
        result.append(torch.from_numpy(values.copy()).float() / 255)
    if not result:
        return torch.empty((0, grid[1], grid[0]), dtype=torch.float16)
    return torch.stack(result).half()


def build_model(output_channels: int = 1) -> torch.nn.Module:
    """Creates the shared local evidence map used by both supervision tasks."""
    return torch.nn.Sequential(
        torch.nn.Conv2d(
            768,
            128,
            kernel_size=3,
            padding=1,
        ),
        torch.nn.ReLU(),
        torch.nn.Dropout2d(0.1),
        torch.nn.Conv2d(
            128,
            output_channels,
            kernel_size=1,
        ),
    )


def pool(
    probability: torch.Tensor,
    coverage: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """Pools means or the strongest contiguous 2x2 covered-patch region."""
    if method not in ("mean", "mil"):
        raise ValueError(f"Unknown pooling method {method!r}")
    if coverage.shape[0] == 0:
        return probability.new_empty(0)
    weights = coverage.float()
    area = weights.sum(dim=(1, 2))
    average = (weights * probability).sum(dim=(1, 2)) / area.clamp(min=1e-8)
    if method == "mean" or min(probability.shape) < 2:
        return average
    numerator = torch.nn.functional.avg_pool2d(
        (weights * probability)[:, None],
        kernel_size=2,
        stride=1,
    )[:, 0]
    denominator = torch.nn.functional.avg_pool2d(
        weights[:, None],
        kernel_size=2,
        stride=1,
    )[:, 0]
    minimum = torch.minimum(area * 0.5, area.new_tensor(1.5))
    valid = denominator * 4 >= minimum[:, None, None]
    values = numerator / denominator.clamp(min=1e-8)
    strongest = values.masked_fill(~valid, -1).flatten(1).max(dim=1).values
    return torch.where(strongest >= 0, strongest, average)


def mean_log_pair(
    logits: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes stable log probabilities for weighted means of sigmoids."""
    log_weights = (
        weights.clamp(min=1e-30).log().masked_fill(weights == 0, -1e30)
    )
    mass = weights.sum(dim=(1, 2)).clamp(min=1e-30).log()
    positive = torch.nn.functional.logsigmoid(logits) + log_weights
    negative = torch.nn.functional.logsigmoid(-logits) + log_weights
    return (
        torch.logsumexp(positive.flatten(1), dim=1) - mass,
        torch.logsumexp(negative.flatten(1), dim=1) - mass,
    )


def window_log_means(
    values: torch.Tensor,
    log_weights: torch.Tensor,
    mass: torch.Tensor,
) -> torch.Tensor:
    """Computes stable connected-window log means without sigmoid clipping."""
    patches = torch.nn.functional.unfold(
        (values + log_weights)[:, None],
        kernel_size=2,
        stride=1,
    )
    return torch.logsumexp(patches, dim=1) - mass.clamp(min=1e-30).log()


def log_pair(
    logits: torch.Tensor,
    coverage: torch.Tensor,
    method: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Matches mean/MIL pooling with stable gradients for extreme logits."""
    weights = coverage.float()
    area = weights.sum(dim=(1, 2))
    if (area <= 0).any():
        raise ValueError("A supervised bag has zero visible pixel coverage")
    average = mean_log_pair(logits, weights)
    if method == "mean" or min(logits.shape) < 2:
        return average
    if method != "mil":
        raise ValueError(f"Unknown pooling method {method!r}")
    mass = (
        torch.nn.functional.avg_pool2d(
            weights[:, None],
            kernel_size=2,
            stride=1,
        ).flatten(1)
        * 4
    )
    log_weights = (
        weights.clamp(min=1e-30).log().masked_fill(weights == 0, -1e30)
    )
    positive = window_log_means(
        torch.nn.functional.logsigmoid(logits),
        log_weights,
        mass,
    )
    negative = window_log_means(
        torch.nn.functional.logsigmoid(-logits),
        log_weights,
        mass,
    )
    valid = mass >= torch.minimum(area * 0.5, area.new_tensor(1.5))[:, None]
    selected = positive.masked_fill(~valid, -1e30).argmax(dim=1)[:, None]
    return (
        torch.where(
            valid.any(dim=1), positive.gather(1, selected)[:, 0], average[0]
        ),
        torch.where(
            valid.any(dim=1), negative.gather(1, selected)[:, 0], average[1]
        ),
    )


def box_polygons(path: pathlib.Path, size: tuple[int, int]) -> list[Any]:
    """Reads class-zero YOLO boxes without treating empty files as normal."""
    result = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"Unexpected local-hotspot label in {str(path)!r}")
        center_x, center_y, width, height = map(float, fields[1:])
        if not 0 < width <= 1 or not 0 < height <= 1:
            raise ValueError(f"Invalid local box extent in {str(path)!r}")
        left = max(0.0, center_x - width / 2) * size[0]
        right = min(1.0, center_x + width / 2) * size[0]
        top = max(0.0, center_y - height / 2) * size[1]
        bottom = min(1.0, center_y + height / 2) * size[1]
        if right <= left or bottom <= top:
            raise ValueError(f"Empty local box in {str(path)!r}")
        result.append(
            [
                [left, top],
                [right, top],
                [right, bottom],
                [left, bottom],
            ]
        )
    return result
