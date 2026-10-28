"""Evaluates external detector class scores against competition train labels.

Usage:
    python -m scripts.analysis.evaluate_external_source --help

Uses genuine train annotations, never test judgments. Results describe transfer
to the competition training distribution and do not predict leaderboard F1.
"""

import argparse
import itertools
import json
import operator
import pathlib

from scripts.analysis import map_external_boxes


def auc(labels: list[int], scores: list[float]) -> float:
    """Returns tie-aware binary AUROC using average ranks.

    Args:
        labels: Binary ground-truth labels containing both classes.
        scores: Equally sized finite confidence scores in [0, 1].

    Returns:
        Probability that a positive outranks a negative, with half for ties.

    Raises:
        ValueError: Inputs have invalid lengths, labels, scores, or classes.
    """
    if len(labels) != len(scores) or not labels:
        raise ValueError("Labels and scores must have equal nonzero lengths")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must be binary")
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("Scores must be finite confidences in [0, 1]")
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires positive and negative labels")
    rank = 1
    rank_sum = 0.0
    pairs = sorted(zip(scores, labels))
    for _, group in itertools.groupby(pairs, key=operator.itemgetter(0)):
        entries = list(group)
        count = len(entries)
        rank_sum += sum(label for _, label in entries) * (
            rank + (count - 1) / 2
        )
        rank += count
    return (rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def evaluate(
    labels: pathlib.Path,
    detections: pathlib.Path,
) -> dict[str, float]:
    """Reports per-class AUROC on annotated competition training panels.

    Args:
        labels: Competition IR LabelMe JSON directory.
        detections: Confidence-bearing YOLO label exports for these images.

    Returns:
        Per-class and predefined class-combination AUROCs.

    Raises:
        ValueError: Annotations have unexpected dimensions or no panels.
    """
    panels = {}
    for path in sorted(labels.glob("*.json")):
        annotation = json.loads(path.read_text(encoding="utf-8"))
        if (annotation["imageWidth"], annotation["imageHeight"]) != (640, 512):
            raise ValueError(f"Unexpected IR dimensions in {str(path)!r}")
        panels[f"train/IR/image/{path.stem}.jpg"] = annotation["shapes"]
    records = map_external_boxes.map_boxes(panels, detections, (640, 512))
    truth = [
        int(panels[row["key"]][row["obj"]]["label"] == "hotspot")
        for row in records
    ]
    print(f"Annotated panels: {len(truth)}; hotspots: {sum(truth)}")
    combinations: dict[str, tuple[str, ...]] = {
        str(category): (str(category),) for category in range(8)
    }
    combinations["hotspot_only"] = ("2", "5")
    combinations["hotspot_and_diode"] = ("1", "2", "4", "5")
    combinations["all_classes"] = tuple(str(category) for category in range(8))
    report = {}
    for name, categories in combinations.items():
        scores = []
        for row in records:
            scores.append(max(row["scores"].get(key, 0) for key in categories))
        report[name] = auc(truth, scores)
        print(f"{name}: AUROC {report[name]:.4f}")
    return report


def main() -> None:
    """Loads genuine train labels and saves class-transfer measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=pathlib.Path, required=True)
    parser.add_argument("--detections", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    if not arguments.labels.is_dir() or not arguments.detections.is_dir():
        raise ValueError("Annotation and detection directories must exist")
    report = evaluate(arguments.labels, arguments.detections)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
