"""Normalizes black canvas margins without altering thermal scene pixels.

Example:
    cropped, bounds = crop_foreground(image)
    prediction = restore_prediction(prediction, bounds)

Rules apply uniformly to all images. Small disconnected dark-canvas noise
does not determine crop extents. Empty masks retain the original canvas.
"""

from typing import Any

import cv2
import numpy as np
import torch


def crop_foreground(
    image: torch.Tensor,
    minimum_component: int = 64,
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Crops around all substantial foreground components, with 1% margin."""
    if image.ndim != 3 or image.shape[0] != 3 or minimum_component < 1:
        raise ValueError("Expected a three-channel tensor and positive area")
    height, width = image.shape[-2:]
    pixels = image.detach().cpu().numpy().max(axis=0)
    binary = (pixels > 4 / 255).astype(np.uint8)
    _, _, statistics, _ = cv2.connectedComponentsWithStats(binary)
    retained = statistics[1:][
        statistics[1:, cv2.CC_STAT_AREA] >= minimum_component
    ]
    if retained.size == 0:
        return image, (0, 0, width, height)
    left = int(retained[:, cv2.CC_STAT_LEFT].min())
    top = int(retained[:, cv2.CC_STAT_TOP].min())
    right = int((
        retained[:, cv2.CC_STAT_LEFT] + retained[:, cv2.CC_STAT_WIDTH]
    ).max())
    bottom = int((
        retained[:, cv2.CC_STAT_TOP] + retained[:, cv2.CC_STAT_HEIGHT]
    ).max())
    margin = max(2, round(max(right - left, bottom - top) * 0.01))
    bounds = (
        max(0, left - margin),
        max(0, top - margin),
        min(width, right + margin),
        min(height, bottom + margin),
    )
    left, top, right, bottom = bounds
    return image[:, top:bottom, left:right], bounds


def restore_prediction(
    prediction: dict[str, Any],
    bounds: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Maps crop detections back to the original canvas coordinates."""
    boxes = prediction["boxes"].clone()
    boxes[:, [0, 2]] += bounds[0]
    boxes[:, [1, 3]] += bounds[1]
    return {**prediction, "boxes": boxes}


class ForegroundDetector(torch.nn.Module):
    """Adapts an inference detector to a consistent foreground-only frame.

    Attributes:
        detector: Frozen inference model returning pixel-coordinate boxes.
    """

    def __init__(self, detector: Any) -> None:
        super().__init__()
        self.detector = detector

    def preprocessing_protocol(self) -> dict[str, Any]:
        """Reports the fixed preprocessing policy for feature-cache audits."""
        return {
            "version": "thermal_foreground_v1",
            "threshold": "RGBmax>4/255",
            "minimum_component_pixels": 64,
            "margin": "max(2,round(1% foreground extent))",
            "empty_mask": "retain full canvas",
            "box_coordinates": "restored to full input canvas",
            "detector_batch_size": 1,
        }

    def forward(self, images: list[torch.Tensor]) -> list[Any]:
        """Preserves batch order and restores each image's crop offsets."""
        predictions = []
        # Variable crop shapes must use identical padding during fit and test.
        for image in images:
            cropped, bounds = crop_foreground(image)
            prediction = self.detector([cropped])[0]
            predictions.append(restore_prediction(prediction, bounds))
        return predictions
