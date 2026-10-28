"""Builds the gray cross-fit / colour reference hybrid submission.

Usage:
    python -m scripts.analysis.build_crossfit_hybrid \
        --roots ROOT_A ROOT_B ROOT_C ROOT_D \
        --protocol data/processed/yolo/crossfit_real_20261023/protocol.json \
        --output outputs/submissions/candidates/hybrid.json

Each root holds fold{k}/evaluation/{official,candidate}*.json written by
scripts/tools/run_crossfit_real_*.sh. Every official training image is
scored by the fold model that never saw it, so the nine-feature judge is
fitted on clean out-of-fold features. Historical, test and seed-set scores
are averaged; the panel count maximizes calibrated expected F1. Gray test
images use the cross-fit selection; pseudo-colour images keep the reference
submission's hotspots. Every IR panel is also kept as solar_panel.
"""

import argparse
import collections
import json
import pathlib
from typing import Any

import numpy as np
import sklearn.linear_model

from scripts.analysis import fit_anythermal_panel_judge as judge_module

COLOUR_LIST = pathlib.Path(
    "outputs/experiments/test_IR_false_colour_images.json",
)
GEOMETRY = pathlib.Path(
    "outputs/experiments/india_full_20261020/"
    "original_geometry_best_known_text.json",
)
REFERENCE = pathlib.Path(
    "outputs/submissions/best/manual_local15_text8287.json",
)
REASON_SOURCES = (
    "outputs/submissions/candidates/ens17_text8287.json",
    "outputs/submissions/best/manual_local15_text8287.json",
    "outputs/submissions/candidates/"
    "final_official_joint_allmapped_c001_20261021_text_vlm_8287.json",
    "outputs/submissions/candidates/a2_gray05_colour05_vlm.json",
    "outputs/submissions/candidates/joint_gray01.json",
    "outputs/submissions/uploaded/final_official_anythermal_original"
    "_plus_residual_rbf_20261019_text_vlm.json",
)
FOLDS = 5


def read(path: pathlib.Path | str) -> Any:
    """Reads one UTF-8 JSON file."""
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def logit(probability: np.ndarray) -> np.ndarray:
    """Clipped log-odds used for every average."""
    clipped = np.clip(probability, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def panel_key(image: str, points: Any) -> tuple[str, str]:
    """Identifies one panel polygon exactly."""
    return image, json.dumps(points)


def clean_judge(
    root: pathlib.Path,
    fold_of: dict[str, int],
) -> tuple[Any, np.ndarray]:
    """Fits the judge on features from the fold model blind to each image."""
    official = [
        {
            (row["image"], row["object"]): row
            for row in read(
                root / f"fold{fold}/evaluation/official_features.json",
            )["rows"]
        }
        for fold in range(FOLDS)
    ]
    keys = sorted(set.intersection(*[set(rows) for rows in official]))
    split = judge_module.strict_partition([official[0][k] for k in keys])
    train = split["train"]
    clean = np.zeros((len(keys), len(judge_module.FEATURE_COLUMNS)))
    for fold in range(FOLDS):
        matrix = judge_module.feature_matrix(
            [official[fold][key] for key in keys],
        )
        held = [i for i in train if fold_of[keys[i][0]] == fold]
        clean[held] = matrix[held]
    classifier, oof = judge_module.training_predictions(
        clean[train],
        np.array([official[0][keys[i]]["label"] for i in train]),
        split["groups"][train],
        False,
    )
    oof[clean[train, 1] == 0] = 0
    return classifier, oof


def seed_set_scores(
    root: pathlib.Path,
    fold_of: dict[str, int],
    geometry: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    """Returns clean OOF and fold-averaged test probabilities of one set."""
    classifier, oof = clean_judge(root, fold_of)
    tests = []
    units: list[tuple[str, str]] = []
    for fold in range(FOLDS):
        rows = read(
            root / f"fold{fold}/evaluation/candidate_audit.json",
        )["panel_scores"]
        matrix = judge_module.feature_matrix(rows)
        probability = classifier.predict_proba(matrix)[:, 1]
        probability[matrix[:, 1] == 0] = 0
        fold_units = [
            panel_key(
                row["image"],
                geometry[row["image"]][row["members"][0]]["points"],
            )
            for row in rows
        ]
        if units and fold_units != units:
            raise ValueError("Fold panel order differs")
        units = fold_units
        tests.append(probability)
    return oof, np.mean(tests, axis=0), units


def expected_f1_selection(
    oof: np.ndarray,
    truth: np.ndarray,
    test: np.ndarray,
) -> np.ndarray:
    """Platt-calibrates OOF logits and maximizes expected test F1."""
    calibrator = sklearn.linear_model.LogisticRegression(C=1e3)
    calibrator.fit(oof[:, None], truth)
    probability = calibrator.predict_proba(test[:, None])[:, 1]
    order = np.argsort(-probability)
    expected = np.cumsum(probability[order])
    counts = np.arange(1, len(probability) + 1)
    best = int((2 * expected / (counts + probability.sum())).argmax()) + 1
    selected = np.zeros(len(probability), bool)
    selected[order[:best]] = True
    return selected


def training_truth(root: pathlib.Path) -> np.ndarray:
    """Training-split labels in the same sorted order as the OOF rows."""
    official = {
        (row["image"], row["object"]): row
        for row in read(
            root / "fold0/evaluation/official_features.json",
        )["rows"]
    }
    rows = [official[key] for key in sorted(official)]
    split = judge_module.strict_partition(rows)
    return np.array([row["label"] for row in rows])[split["train"]]


def reason_lookup() -> tuple[dict[tuple[str, str], str], str]:
    """Collects cached VLM reasons in priority order plus a modal fallback."""
    reasons: dict[tuple[str, str], str] = {}
    for source in REASON_SOURCES:
        for image, objects in read(source).items():
            for item in objects:
                if item["label"] == "hotspot" and item.get("reason"):
                    reasons.setdefault(
                        panel_key(image, item["points"]),
                        item["reason"],
                    )
    modal = collections.Counter(reasons.values()).most_common(1)[0][0]
    return reasons, modal


def gray_selection(
    roots: list[pathlib.Path],
    protocol: pathlib.Path,
    colour: set[str],
) -> set[tuple[str, str]]:
    """Returns cross-fit selected panels on gray test images."""
    fold_of = read(protocol)["fold_of"]
    geometry = read(GEOMETRY)
    oofs, tests, units = [], [], None
    for root in roots:
        oof, test, root_units = seed_set_scores(root, fold_of, geometry)
        if units is not None and root_units != units:
            raise ValueError("Seed sets disagree on test panels")
        units = root_units
        oofs.append(logit(oof))
        tests.append(logit(test))
    assert units is not None
    selected = expected_f1_selection(
        np.mean(oofs, axis=0),
        training_truth(roots[0]),
        np.mean(tests, axis=0),
    )
    return {
        unit for unit, chosen in zip(units, selected)
        if chosen and unit[0] not in colour
    }


def ir_objects(
    image: str,
    objects: list[Any],
    colour: set[str],
    gray_hot: set[tuple[str, str]],
    reasons: tuple[dict[tuple[str, str], str], str],
) -> tuple[list[Any], int]:
    """Keeps every panel and appends the selected hotspot twins."""
    panels, hotspots, missing = [], [], 0
    for item in objects:
        key = panel_key(image, item["points"])
        panels.append({"label": "solar_panel", "points": item["points"]})
        keep = (
            item["label"] == "hotspot" if image in colour
            else key in gray_hot
        )
        if keep:
            reason = reasons[0].get(key)
            missing += reason is None
            hotspots.append({
                "label": "hotspot",
                "points": item["points"],
                "reason": reason or reasons[1],
            })
    return panels + hotspots, missing


def build(options: argparse.Namespace) -> dict[str, Any]:
    """Writes the hybrid submission and returns an audit summary."""
    colour = set(read(COLOUR_LIST))
    gray_hot = gray_selection(options.roots, options.protocol, colour)
    reference = read(REFERENCE)
    reasons = reason_lookup()
    output: dict[str, Any] = {}
    fallback = 0
    for image, objects in reference.items():
        if "/EO/" in image:
            output[image] = objects
            continue
        output[image], missing = ir_objects(
            image,
            objects,
            colour,
            gray_hot,
            reasons,
        )
        fallback += missing
    if options.output.exists():
        raise SystemExit(f"Refusing to overwrite {options.output}")
    options.output.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "gray_hotspots": len(gray_hot),
        "colour_hotspots": sum(
            item["label"] == "hotspot"
            for image, objects in reference.items()
            if image in colour for item in objects
        ),
        "fallback_reasons": fallback,
    }


def main() -> None:
    """Parses seed-set roots and the destination path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=pathlib.Path, nargs="+",
                        required=True)
    parser.add_argument("--protocol", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    print(json.dumps(build(parser.parse_args())))


if __name__ == "__main__":
    main()
