"""Adds paired image/box scale augmentation to frozen-encoder training.

Example:
    dataset = ScaledHotspotImages(root, "train", (1.0, 0.75, 0.5))

Each sampled scale preserves the full black canvas and translates labels
using actual rounded resize dimensions. A single native scale consumes no
extra random draws and leaves the original training data path unchanged.
"""

import pathlib
import random
from typing import Any

import torch
import torch.nn.functional

from scripts.pipeline import train_anythermal_detector


def resize_content(
    image: torch.Tensor,
    boxes: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrinks scene content and transforms every target on the same canvas."""
    if not 0 < scale <= 1:
        raise ValueError(f"Content scale must be in (0, 1], got {scale!r}")
    if scale == 1:
        return image, boxes
    height, width = image.shape[-2:]
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    offset = ((height - size[0]) // 2, (width - size[1]) // 2)
    resized = torch.nn.functional.interpolate(
        image.unsqueeze(0),
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    canvas = torch.zeros_like(image)
    canvas[:, offset[0]:offset[0] + size[0], offset[1]:offset[1] + size[1]] = (
        resized
    )
    transformed = boxes.clone()
    transformed[:, [0, 2]] *= size[1] / width
    transformed[:, [1, 3]] *= size[0] / height
    transformed[:, [0, 2]] += offset[1]
    transformed[:, [1, 3]] += offset[0]
    return canvas, transformed


class ScaledHotspotImages(train_anythermal_detector.HotspotImages):
    """Samples content scales after the original synchronized flip rules.

    Attributes:
        content_scales: Fixed supported scale factors, sampled uniformly.
    """

    def __init__(
        self,
        root: pathlib.Path,
        split: str,
        content_scales: tuple[float, ...],
    ) -> None:
        if not content_scales or any(
            not 0 < value <= 1 for value in content_scales
        ):
            raise ValueError("Expected nonempty content scales in (0, 1]")
        super().__init__(root, split)
        self.content_scales = content_scales

    def augmentation_protocol(self) -> dict[str, Any]:
        """Reports the actual scale distribution for experiment provenance."""
        return {
            "training": self.training,
            "content_scales": list(self.content_scales),
            "sampling": "uniform over configured entries",
            "canvas": "original shape with centered zero padding",
            "box_mapping": "actual rounded resize ratios plus canvas offsets",
            "interpolation": "bilinear with antialiasing",
        }

    def __getitem__(self, index: int) -> tuple[Any, Any, str]:
        image, target, source = super().__getitem__(index)
        if not self.training:
            return image, target, source
        scale = self.content_scales[0]
        if len(self.content_scales) > 1:
            scale = random.choice(self.content_scales)
        image, boxes = resize_content(image, target["boxes"], scale)
        return image, {**target, "boxes": boxes}, source
