"""Loader for the competition's LabelMe-style data.

Layout (relative to the extracted ``9_16_train_set`` / ``9_30_test_set`` roots)::

    train/{EO,IR}/image/train_0001.jpg    train/{EO,IR}/label/train_0001.json
    test/{EO,IR}/image/test_001.jpg

EO and IR are *separate prediction targets* (the submission has one entry per
modality image) with different resolutions (EO 1920x1080, IR 640x512). A defect
polygon takes the place of a ``solar_panel`` polygon rather than overlapping it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODALITIES = ("EO", "IR")
CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")
# Which defect each modality is annotated with (verified on the training set).
DEFECT_OF = {"EO": "crack", "IR": "hotspot"}


@dataclass
class Shape:
    label: str
    points: np.ndarray  # (N, 2) float64, x/y pixels
    reason: str | None = None


@dataclass
class Sample:
    sample_id: str  # e.g. "train_0001"
    modality: str  # "EO" | "IR"
    image_path: Path
    width: int
    height: int
    shapes: list[Shape] = field(default_factory=list)


def load_shapes(label_json: Path) -> tuple[int, int, list[Shape]]:
    d = json.loads(Path(label_json).read_text(encoding="utf-8"))
    shapes = []
    for s in d["shapes"]:
        if s.get("shape_type", "polygon") != "polygon":
            raise ValueError(f"{label_json}: unsupported shape_type {s['shape_type']!r}")
        shapes.append(Shape(s["label"], np.asarray(s["points"], dtype=np.float64), s.get("reason")))
    return d["imageWidth"], d["imageHeight"], shapes


def load_train(train_root: str | Path, modality: str) -> list[Sample]:
    """All labelled samples of one modality, ordered by id. ``train_root`` is ``.../train``."""
    root = Path(train_root) / modality
    out = []
    for lj in sorted((root / "label").glob("*.json")):
        w, h, shapes = load_shapes(lj)
        out.append(Sample(lj.stem, modality, root / "image" / f"{lj.stem}.jpg", w, h, shapes))
    return out


def test_keys(test_root: str | Path) -> list[str]:
    """Submission keys in the form the official format uses, e.g. ``test/EO/image/test_001.jpg``.

    ``test_root`` is the directory that *contains* ``test/``.
    """
    root = Path(test_root)
    return [
        p.relative_to(root).as_posix()
        for m in MODALITIES
        for p in sorted((root / "test" / m / "image").glob("*.jpg"))
    ]
