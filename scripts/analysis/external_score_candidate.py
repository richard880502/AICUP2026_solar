"""Builds fixed-geometry candidates from external per-class panel scores.

Usage:
    python scripts/analysis/external_score_candidate.py --help

Only IR panel labels change. EO objects and polygon coordinates are preserved.
Zero-score panels are never added merely to fill a requested prediction count.
Run finalize_submission.py afterwards for the organiser's format validation.
"""

import argparse
import copy
import dataclasses
import json
import pathlib
from typing import Any


@dataclasses.dataclass(frozen=True)
class Selection:
    """Defines which external detections can relabel a panel.

    Attributes:
        classes: External class IDs to consider as hotspot evidence.
        minimum: Positive minimum confidence, at most one.
        top_n: Optional maximum number of selected panels.
    """

    classes: frozenset[str]
    minimum: float
    top_n: int | None = None


def _rank_records(
    records: list[dict[str, Any]],
    classes: frozenset[str],
    minimum: float,
) -> list[tuple[float, str, int]]:
    ranked = []
    seen = set()
    for record in records:
        identity = (record["key"], record["obj"])
        if identity in seen:
            raise ValueError(f"Duplicate panel score {identity!r}")
        seen.add(identity)
        for value in record["scores"].values():
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid confidence for {identity!r}")
        score = max(
            (record["scores"].get(category, 0.0) for category in classes),
            default=0.0,
        )
        if score >= minimum:
            ranked.append((score, identity[0], identity[1]))
    return sorted(ranked, key=lambda row: (-row[0], row[1], row[2]))


def build_candidate(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    selection: Selection,
    reason: str,
) -> dict[str, Any]:
    """Returns an independent submission with IR panels relabeled.

    Args:
        baseline: Submission providing fixed polygons and EO predictions.
        records: Complete IR panel scores produced by map_external_boxes.py.
        selection: Class IDs, confidence threshold, and optional count limit.
        reason: Fixed root-cause sentence for selected hotspots.

    Returns:
        A copied submission preserving geometry and EO predictions.

    Raises:
        ValueError: Settings or score coverage are invalid.
    """
    if (
        not selection.classes
        or not 0 < selection.minimum <= 1
        or not reason.strip()
    ):
        raise ValueError(
            "Classes, positive confidence, and reason are required",
        )
    if selection.top_n is not None and selection.top_n < 1:
        raise ValueError(f"Invalid top_n {selection.top_n!r}")
    ranked = _rank_records(records, selection.classes, selection.minimum)
    expected = set()
    result = copy.deepcopy(baseline)
    for key, objects in result.items():
        if "/IR/" not in key:
            continue
        for index, panel in enumerate(objects):
            if panel["label"] in ("solar_panel", "hotspot"):
                expected.add((key, index))
                panel["label"] = "solar_panel"
                panel.pop("reason", None)
                panel.pop("root_cause", None)
    actual = {(record["key"], record["obj"]) for record in records}
    if actual != expected:
        raise ValueError("Panel score coverage differs from baseline geometry")
    for _, key, index in ranked[:selection.top_n]:
        result[key][index]["label"] = "hotspot"
        result[key][index]["reason"] = reason
    return result


def main() -> None:
    """Reads scores and writes one explicitly configured candidate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=pathlib.Path, required=True)
    parser.add_argument("--scores", type=pathlib.Path, required=True)
    parser.add_argument("--classes", nargs="+", default=["2", "5"])
    parser.add_argument("--minimum", type=float, default=0.25)
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--reasons", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    result = build_candidate(
        json.loads(arguments.baseline.read_text(encoding="utf-8")),
        json.loads(arguments.scores.read_text(encoding="utf-8")),
        Selection(
            frozenset(arguments.classes),
            arguments.minimum,
            arguments.top_n,
        ),
        json.loads(arguments.reasons.read_text(encoding="utf-8"))["hotspot"],
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(
        json.dumps(result, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved candidate to {arguments.out}")


if __name__ == "__main__":
    main()
