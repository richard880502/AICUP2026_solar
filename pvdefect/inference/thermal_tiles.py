"""Adds four overlapping zoom views to a frozen thermal detector.

Example:
    model = TiledDetector(model).eval()
    predictions = model(images)

Every image uses the full canvas and four corner crops of 60% width/height.
Each view runs alone. Boxes return to full-canvas coordinates and class-aware
NMS at IoU0.5 removes overlapping predictions across views.
"""

from typing import Any

import torch
import torchvision.ops


def view_bounds(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """Returns deterministic full and overlapping corner view bounds."""
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive")
    crop_height = max(1, round(height * 0.6))
    crop_width = max(1, round(width * 0.6))
    bounds = [(0, 0, width, height)]
    for top in (0, height - crop_height):
        for left in (0, width - crop_width):
            view = (left, top, left + crop_width, top + crop_height)
            if view not in bounds:
                bounds.append(view)
    return bounds


class TiledDetector(torch.nn.Module):
    """Preserves full-scene evidence and merges fixed zoom detections.

    Attributes:
        detector: Frozen detector producing boxes, scores and labels.
    """

    def __init__(self, detector: Any) -> None:
        super().__init__()
        self.detector = detector

    def preprocessing_protocol(self) -> dict[str, Any]:
        """Describes the fixed view and duplicate-suppression rules."""
        return {
            "version": "thermal_tiles_v1",
            "views": "full canvas + four 60% corner crops",
            "detector_batch_size": 1,
            "class_aware_nms_iou": 0.5,
        }

    def forward(self, images: list[torch.Tensor]) -> list[Any]:
        """Returns one prediction per original image in original order."""
        predictions = []
        for image in images:
            views = []
            for left, top, right, bottom in view_bounds(*image.shape[-2:]):
                prediction = self.detector([
                    image[:, top:bottom, left:right],
                ])[0]
                boxes = prediction["boxes"].clone()
                boxes[:, [0, 2]] += left
                boxes[:, [1, 3]] += top
                views.append({**prediction, "boxes": boxes})
            merged = {
                key: torch.cat([view[key] for view in views])
                for key in ("boxes", "scores", "labels")
            }
            retained = torchvision.ops.batched_nms(
                merged["boxes"],
                merged["scores"],
                merged["labels"],
                0.5,
            )
            predictions.append({
                key: value[retained] for key, value in merged.items()
            })
        return predictions
