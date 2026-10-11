"""Trains and applies a peer-template hotspot panel classifier.

Every panel is represented by relative thermal residuals against nearby panels
and the image-level median panel.  The classifier is deliberately small and
uses neither absolute image coordinates nor camera-specific raw intensity.

Example:
    python -m scripts.pipeline.peer_template_hotspot \
        --top-images 300 500 696
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
from typing import Sequence

import cv2
import numpy as np
import sklearn.ensemble  # type: ignore[import-untyped]

from pvdefect.datasets import labelme
from pvdefect.features import peer_template

# OpenCV exposes extension members dynamically, which pylint cannot inspect.
# pylint: disable=no-member

_PANEL_LABELS = ("solar_panel", "hotspot")
_HOTSPOT_REASON = (
    "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
)


def _read_gray(path: pathlib.Path) -> np.ndarray:
    """Reads one grayscale image or raises an actionable error."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read thermal image {path!s}.")
    return image


def _training_rows(
    train_root: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts labelled peer-relative panel features."""
    feature_batches = []
    label_batches = []
    samples = labelme.load_train(train_root, "IR")
    for sample_number, sample in enumerate(samples, start=1):
        shapes = [
            shape
            for shape in sample.shapes
            if shape.label in _PANEL_LABELS
            and cv2.contourArea(shape.points.astype(np.float32)) >= 20
        ]
        if len(shapes) < 3:
            continue
        polygons = [shape.points for shape in shapes]
        feature_batches.append(
            peer_template.peer_features(
                _read_gray(sample.image_path),
                polygons,
            ),
        )
        label_batches.append(
            np.asarray(
                [shape.label == "hotspot" for shape in shapes],
                dtype=np.uint8,
            ),
        )
        if sample_number % 200 == 0:
            print(
                f"Extracted train features {sample_number}/{len(samples)}",
                flush=True,
            )
    return np.concatenate(feature_batches), np.concatenate(label_batches)


def _fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
) -> sklearn.ensemble.HistGradientBoostingClassifier:
    """Fits the compact panel classifier on every labelled scene."""
    model = sklearn.ensemble.HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=7,
        learning_rate=0.05,
        l2_regularization=2.0,
        class_weight="balanced",
        random_state=0,
    )
    return model.fit(features, labels)


def _score_test(
    model: sklearn.ensemble.HistGradientBoostingClassifier,
    submission: dict[str, list[dict]],
    test_root: pathlib.Path,
) -> list[dict]:
    """Scores every test image's most anomalous panel."""
    scored_images = []
    ir_keys = [key for key in submission if "/IR/" in key]
    for image_number, key in enumerate(ir_keys, start=1):
        objects = submission[key]
        panel_indices = [
            index
            for index, item in enumerate(objects)
            if item["label"] in _PANEL_LABELS
        ]
        if not panel_indices:
            continue
        polygons = [
            np.asarray(objects[index]["points"], dtype=np.float32)
            for index in panel_indices
        ]
        image_path = test_root / key
        features = peer_template.peer_features(
            _read_gray(image_path),
            polygons,
        )
        probabilities = model.predict_proba(features)[:, 1]
        best_local_index = int(np.argmax(probabilities))
        scored_images.append(
            {
                "key": key,
                "object_index": panel_indices[best_local_index],
                "score": float(probabilities[best_local_index]),
            },
        )
        if image_number % 100 == 0:
            print(
                f"Scored test images {image_number}/{len(ir_keys)}",
                flush=True,
            )
    return sorted(
        scored_images,
        key=lambda item: item["score"],
        reverse=True,
    )


def _candidate(
    base: dict[str, list[dict]],
    selected: Sequence[dict],
) -> dict[str, list[dict]]:
    """Relabels the selected panel per image while preserving all else."""
    output = copy.deepcopy(base)
    selected_by_key = {
        item["key"]: int(item["object_index"])
        for item in selected
    }
    for key, objects in output.items():
        if "/IR/" not in key:
            continue
        selected_index = selected_by_key.get(key)
        for index, item in enumerate(objects):
            if item["label"] not in _PANEL_LABELS:
                continue
            if index == selected_index:
                item["label"] = "hotspot"
                item["reason"] = _HOTSPOT_REASON
            else:
                item["label"] = "solar_panel"
                item.pop("reason", None)
    return output


def _parse_args() -> argparse.Namespace:
    """Parses command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-root",
        type=pathlib.Path,
        default=pathlib.Path("data/raw/9_16_train_set/train"),
    )
    parser.add_argument(
        "--test-root",
        type=pathlib.Path,
        default=pathlib.Path("data/processed/test_ir_gray"),
    )
    parser.add_argument(
        "--base",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/submissions/uploaded/"
            "final_official_A_gray_c0.25.json",
        ),
    )
    parser.add_argument(
        "--top-images",
        nargs="+",
        type=int,
        default=(300, 500, 696),
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs/submissions/candidates"),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/peer_template_test_scores.json",
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Trains the peer model and writes requested ranked candidates."""
    args = _parse_args()
    features, labels = _training_rows(args.train_root)
    print(
        f"Training on {len(labels)} panels, "
        f"including {int(labels.sum())} hotspots",
        flush=True,
    )
    model = _fit_classifier(features, labels)
    base = json.loads(args.base.read_text(encoding="utf-8"))
    scored = _score_test(model, base, args.test_root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(scored, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for requested_count in args.top_images:
        selected_count = min(requested_count, len(scored))
        candidate = _candidate(base, scored[:selected_count])
        output_path = args.out_dir / (
            f"final_official_peer_template_top{selected_count}.json"
        )
        output_path.write_text(
            json.dumps(candidate, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Wrote {output_path!s}: {selected_count} hotspots",
            flush=True,
        )


if __name__ == "__main__":
    main()
