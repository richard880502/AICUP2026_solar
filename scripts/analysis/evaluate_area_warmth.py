"""Validates whole-panel warmth features on gray and synthetic-colour views.

Usage:
    python -m scripts.analysis.evaluate_area_warmth \
        --features official_features.json --inferno inferno_features.json \
        --peer-cache peer_cache.npz --robust-cache robust_cache.npz \
        --output DIR

Features are deterministic formulas; the only fitted model is the balanced
logistic regression used by evaluate_peer_detector_fusion, scored with the
same corrected scene-group nested CV and paired scene bootstrap. Two views:
gray (train and held gray) and colour stress (train gray, predict the held
scenes from the same images coloured with INFERNO, JPEG-coded and restored
with the nearest-palette inverse used for the test images). No test image
or label is used, and nothing is chosen on held-out performance.
"""

import argparse
from typing import Any

import cv2
import numpy as np
import PIL.Image
import scipy.spatial
import sklearn.model_selection

from pvdefect import cli
from pvdefect.features import area_warmth
from pvdefect.features import peer_robust
from pvdefect.features import peer_template
from scripts.analysis import fit_anythermal_panel_judge
from scripts.analysis import evaluate_peer_robust_ablation
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import peer_study_common

_PALETTE = cv2.applyColorMap(
    np.arange(256, dtype=np.uint8).reshape(256, 1),
    cv2.COLORMAP_INFERNO,
).reshape(256, 3).astype(np.float32)
_TREE = scipy.spatial.cKDTree(_PALETTE)


def round_trip(gray: np.ndarray) -> np.ndarray:
    """Colours with INFERNO, JPEG-codes at 95 and restores to gray levels."""
    colour = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    colour[gray <= 5] = 0
    coded = cv2.imdecode(
        cv2.imencode(".jpg", colour, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1)
    if coded is None:
        raise ValueError("JPEG round trip failed")
    restored = _TREE.query(coded.reshape(-1, 3).astype(np.float32))[1]
    restored = restored.reshape(gray.shape).astype(np.uint8)
    restored[coded.sum(axis=2) < 30] = 0
    return restored


def extract(rows: list[Any]) -> tuple[Any, Any, Any, Any, Any]:
    # pylint: disable=too-many-locals
    """Gray area features plus every feature family on restored colour."""
    area_gray = np.zeros((len(rows), len(area_warmth.FEATURE_NAMES)),
                         np.float32)
    area_colour = np.zeros_like(area_gray)
    peer_colour = np.zeros((len(rows), 12), np.float32)
    robust_colour = np.zeros((len(rows), len(peer_robust.FEATURE_NAMES)),
                             np.float32)
    ranks_colour = np.zeros(len(rows))
    for _, indices, polygons, path in (
            evaluate_peer_robust_ablation.official_images(rows)):
        with PIL.Image.open(path) as handle:
            gray = np.asarray(handle.convert("L"))
        restored = round_trip(gray)
        area_gray[indices] = area_warmth.area_features(gray, polygons)
        area_colour[indices] = area_warmth.area_features(restored, polygons)
        peer_colour[indices] = peer_template.peer_features(restored, polygons)
        robust_colour[indices] = peer_robust.robust_features(restored,
                                                             polygons)
    return area_gray, area_colour, peer_colour, robust_colour, ranks_colour


def transfer(  # pylint: disable=too-many-locals
        gray: Any, colour: Any, labels: Any, groups: Any,
        available: Any) -> tuple[Any, Any]:
    """Fits on gray training scenes and scores held scenes in both views."""
    probability = np.zeros((2, len(labels)))
    decision = np.zeros((2, len(labels)), dtype=bool)
    folds = sklearn.model_selection.GroupKFold(n_splits=5)
    for training, held in folds.split(gray, labels, groups):
        classifier, inner = peer_study_common.training_fit(
            gray[training], labels[training], groups[training],
            available[training])
        threshold = fit_anythermal_panel_judge.choose_threshold(
            labels[training], inner)
        for view, matrix in enumerate((gray, colour)):
            scores = classifier.predict_proba(matrix[held])[:, 1]
            probability[view, held] = scores
            decision[view, held] = scores >= threshold
    return probability, decision


def run(options: Any) -> None:
    # pylint: disable=too-many-locals
    """Scores gray OOF and colour-stress transfer for every fixed design."""
    rows = hotspot_improvement_common.read(options.features)["rows"]
    inferno = hotspot_improvement_common.read(options.inferno)
    if len(rows) != 26701 or len(inferno["rows"]) != len(rows):
        raise ValueError("Native and INFERNO rows must cover 26701 panels")
    if any((a["image"], a["object"]) != (b["image"], b["object"])
           for a, b in zip(rows, inferno["rows"])):
        raise ValueError("Native and INFERNO panel identities differ")
    options.output.mkdir(parents=True, exist_ok=False)
    peer = np.load(options.peer_cache)["peer"]
    robust = np.load(options.robust_cache)["robust"]
    area, area_c, peer_c, robust_c, _ = extract(rows)
    np.savez_compressed(options.output / "area_cache.npz", area=area,
                        area_colour=area_c, peer_colour=peer_c,
                        robust_colour=robust_c)
    native = fit_anythermal_panel_judge.feature_matrix(rows)
    native_c = fit_anythermal_panel_judge.feature_matrix(inferno["rows"])
    gray_views = {
        "native9": native,
        "native_area": np.concatenate([native, area], axis=1),
        "native_peer_robust": np.concatenate([native, peer, robust], axis=1),
        "native_peer_robust_area": np.concatenate(
            [native, peer, robust, area], axis=1),
    }
    colour_views = {
        "native9": native_c,
        "native_area": np.concatenate([native_c, area_c], axis=1),
        "native_peer_robust": np.concatenate(
            [native_c, peer_c, robust_c], axis=1),
        "native_peer_robust_area": np.concatenate(
            [native_c, peer_c, robust_c, area_c], axis=1),
    }
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    mapping, count = peer_study_common.corrected_groups()
    groups = np.asarray([mapping[row["image"]] for row in rows])
    report: dict[str, Any] = {"groups": count, "gray": {}, "colour": {},
                              "bootstrap": {}, "drift": {}}
    decisions: dict[tuple[str, str], Any] = {}
    for name, gray_matrix in gray_views.items():
        available = (native[:, 1] != 0 if name == "native9"
                     else np.ones(len(rows), dtype=bool))
        probability, decision = transfer(gray_matrix, colour_views[name],
                                         labels, groups, available)
        for view, key in enumerate(("gray", "colour")):
            report[key][name] = peer_study_common.summarize_metrics(
                labels, probability[view], decision[view], [])
            decisions[(key, name)] = decision[view]
        np.savez_compressed(options.output / f"oof_{name}.npz",
                            probability=probability, decision=decision)
        print("AREA_MODEL", name, "gray", report["gray"][name]["pooled_f1"],
              "colour", report["colour"][name]["pooled_f1"], flush=True)
    for key in ("gray", "colour"):
        for name in gray_views:
            for base in ("native9", "native_peer_robust"):
                if name != base:
                    report["bootstrap"][f"{key}:{name}_vs_{base}"] = (
                        peer_study_common.bootstrap_delta(
                            labels, groups, decisions[(key, base)],
                            decisions[(key, name)], 1999))
    for family, before, after, names in (
            ("area", area, area_c, area_warmth.FEATURE_NAMES),
            ("peer", peer, peer_c, [f"peer{i}" for i in range(12)]),
            ("robust", robust, robust_c, peer_robust.FEATURE_NAMES)):
        report["drift"][family] = {
            column: float(np.corrcoef(before[:, i], after[:, i])[0, 1])
            for i, column in enumerate(names)}
    hotspot_improvement_common.write(options.output / "complete.json", report)


def main() -> None:
    """Parses cached detector features, caches and the new output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--features", "--inferno", "--peer-cache",
                                    "--robust-cache", "--output"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
