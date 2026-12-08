"""Ablates robust, array-aware peer features against the nine-feature judge.

Usage:
    python -m scripts.analysis.evaluate_peer_robust_ablation \
        --features official_features.json --peer-cache peer_cache.npz \
        --output DIR

Every design appends fixed feature groups to the nine native detector
features and is scored with the same corrected scene-group nested CV, the
same balanced logistic regression and the same paired scene bootstrap as
peer_study_common. Groups: A local same-array median residual,
B plus cross-array reference, C plus the array anomaly score. No test images
are used and no design is chosen on held-out performance.
"""

import argparse
import pathlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import PIL.Image

from pvdefect.datasets import labelme
from pvdefect.features import peer_robust
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import peer_study_common

GROUPS = {"A": slice(0, 5), "B": slice(0, 10), "C": slice(0, 13)}


def official_images(rows: list[Any]) -> Iterator[tuple[Any, ...]]:
    """Yields every official image with its panel rows, polygons and path."""
    samples = {sample.sample_id: sample for sample in labelme.load_train(
        "data/raw/9_16_train_set/train",
        "IR",
    )}
    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(row["image"], []).append(index)
    for number, (name, indices) in enumerate(grouped.items(), 1):
        sample = samples[name]
        yield (name, indices,
               [sample.shapes[rows[i]["object"]].points for i in indices],
               sample.image_path)
        if number % 100 == 0:
            print("FEATURE_PROGRESS", number, len(grouped), flush=True)


def extract(rows: list[Any]) -> tuple[Any, Any]:
    """Robust features for every native panel plus per-image audit counts."""
    features = np.zeros((len(rows), len(peer_robust.FEATURE_NAMES)),
                        dtype=np.float32)
    audit = []
    for name, indices, polygons, path in official_images(rows):
        with PIL.Image.open(path) as image:
            features[indices] = peer_robust.robust_features(
                np.asarray(image.convert("L")),
                polygons,
            )
        audit.append({
            "image": name,
            "panels": len(indices),
            "arrays": int(len(np.unique(peer_robust.panel_arrays(polygons)))),
        })
    if not np.isfinite(features).all():
        raise ValueError("Robust features contain non-finite values")
    return features, audit


def designs(rows: list[Any], peer: Any, robust: Any) -> dict[str, Any]:
    """Fixed feature designs, all built on the nine native features."""
    native = fit_anythermal_panel_judge.feature_matrix(rows)
    output = {
        "native9": native,
        "native_peer21": np.concatenate([native, peer], axis=1),
    }
    for name, columns in GROUPS.items():
        output[f"native_robust_{name}"] = np.concatenate(
            [native, robust[:, columns]], axis=1)
    output["native_peer_robust_C"] = np.concatenate(
        [native, peer, robust], axis=1)
    return output


def run(options: Any) -> None:
    # pylint: disable=too-many-locals
    """Extracts robust features, then scores and bootstraps every design."""
    rows = hotspot_improvement_common.read(options.features)["rows"]
    peer = np.load(options.peer_cache)["peer"]
    if len(rows) != 26701 or len(peer) != len(rows):
        raise ValueError("Rows and peer features must cover 26701 panels")
    options.output.mkdir(parents=True, exist_ok=False)
    robust, audit = extract(rows)
    np.savez_compressed(options.output / "robust_cache.npz", robust=robust)
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    mapping, count = peer_study_common.corrected_groups()
    groups = np.asarray([mapping[row["image"]] for row in rows])
    matrices = designs(rows, peer, robust)
    available = matrices["native9"][:, 1] != 0
    report: dict[str, Any] = {
        "groups": count,
        "arrays_per_image": np.bincount(
            [min(item["arrays"], 6) for item in audit]).tolist(),
        "models": {},
        "bootstrap": {},
    }
    decisions = {}
    for name, matrix in matrices.items():
        report["models"][name], probability, decision = (
            peer_study_common.evaluate(
                matrix,
                labels,
                groups,
                available if name == "native9" else np.ones_like(available),
            )
        )
        decisions[name] = decision
        np.savez_compressed(options.output / f"oof_{name}.npz",
                            probability=probability, decision=decision)
        print("ROBUST_MODEL", name, report["models"][name], flush=True)
    for base in ("native9", "native_peer21"):
        for name, decision in decisions.items():
            if name != base:
                report["bootstrap"][f"{name}_vs_{base}"] = (
                    peer_study_common.bootstrap_delta(
                        labels, groups, decisions[base], decision,
                        1999))
    hotspot_improvement_common.write(options.output / "complete.json", report)


def main() -> None:
    """Parses the frozen official detector cache, peer cache and output."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "peer-cache", "output"):
        parser.add_argument(f"--{name}", type=pathlib.Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
