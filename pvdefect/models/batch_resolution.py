"""Samples one detector resize for an entire training batch.

Example:
    losses, size = training_forward(model, images, targets, generator)

A dedicated CPU generator isolates resolution sampling from data augmentation
and detector sampling RNG. Original transform settings are always restored,
including when the detector raises. Passing None preserves native behavior.
"""

from typing import Any

import torch


def training_forward(
    model: Any,
    images: list[Any],
    targets: list[Any],
    generator: torch.Generator | None,
) -> tuple[Any, int | None]:
    """Runs a supervised batch with a shared sampled minimum image size."""
    if generator is None:
        return model(images, targets), None
    original = model.transform.min_size
    index = int(torch.randint(len(original), (1,), generator=generator).item())
    selected = int(original[index])
    model.transform.min_size = (selected,)
    try:
        return model(images, targets), selected
    finally:
        model.transform.min_size = original
