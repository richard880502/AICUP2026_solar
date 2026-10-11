"""Fuses reliable EO crack evidence into a calibrated IR hotspot candidate.

EO crack predictions transfer to the corresponding IR panel with about 0.48
precision and 0.82 recall on labelled validation data.  This script gives
those mapped panels priority over the lowest-ranked IR-only hotspots while
preserving the selected hotspot count separately in the native-grey and
false-colour test domains.  It also emits a less conservative union candidate.

Example:
    python scripts/pipeline/cross_modal_hotspot_fusion.py
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import pathlib
import re
from typing import Sequence

from pvdefect.inference import panel_match


_SAMPLE_ID_PATTERN = re.compile(r"test_\d+")


@dataclasses.dataclass(frozen=True)
class FusionResult:
    """Contains fused selections and their audit counts.

    Attributes:
        replaced: Fixed-count hotspot indices by image.
        union: Union hotspot indices by image.
        audit: Named counts used to verify the fusion operation.
    """

    replaced: dict[str, set[int]]
    union: dict[str, set[int]]
    audit: dict[str, int]


def _sample_id(key: str) -> str:
    """Returns the shared EO/IR sample identifier from a submission key."""
    match = _SAMPLE_ID_PATTERN.search(key)
    if match is None:
        raise ValueError(f"Submission key has no test sample id: {key!r}")
    return match.group(0)


def _polygon_key(points: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """Builds a stable key for polygons copied between prediction files."""
    return tuple(round(value, 3) for point in points for value in point)


def _mapped_panel_indices(
    submission: dict[str, list[dict]],
    cap: int,
) -> dict[str, set[int]]:
    """Maps predicted EO crack panels onto each paired IR panel layout."""
    ir_key_of = {
        _sample_id(key): key
        for key in submission
        if "/IR/" in key
    }
    mapped = {}
    for eo_key, eo_objects in submission.items():
        if "/EO/" not in eo_key:
            continue
        cracks = [item for item in eo_objects if item["label"] == "crack"]
        ir_key = ir_key_of.get(_sample_id(eo_key))
        if not cracks or ir_key is None or not submission[ir_key]:
            continue
        selected = _map_pair(eo_objects, submission[ir_key], cracks, cap)
        if selected:
            mapped[ir_key] = selected
    return mapped


def _map_pair(
    eo_objects: Sequence[dict],
    ir_objects: Sequence[dict],
    cracks: Sequence[dict],
    cap: int,
) -> set[int]:
    """Maps the crack panels for one paired EO/IR image."""
    eo_centres, eo_sizes = panel_match.centres_sizes(
        [item["points"] for item in eo_objects],
    )
    ir_centres, ir_sizes = panel_match.centres_sizes(
        [item["points"] for item in ir_objects],
    )
    scale, translation, _ = panel_match.best_transform(
        eo_centres,
        eo_sizes,
        ir_centres,
        ir_sizes,
    )
    selected = set()
    for crack in cracks[:cap]:
        crack_centre = panel_match.centres_sizes([crack["points"]])[0][0]
        panel_index = panel_match.map_to_ir(
            crack_centre,
            scale,
            translation,
            ir_centres,
            ir_sizes,
        )
        if panel_index is not None:
            selected.add(panel_index)
    return selected


def _hotspot_scores(
    detections: dict[str, list[dict]],
) -> dict[tuple[str, tuple[float, ...]], tuple[int, float]]:
    """Indexes consistency votes and confidence for IR hotspot candidates."""
    scores = {}
    for key, objects in detections.items():
        for item in objects:
            if item["label"] != "hotspot":
                continue
            scores[(key, _polygon_key(item["points"]))] = (
                int(item.get("votes", 0)),
                float(item["conf"]),
            )
    return scores


def _selection_of(
    submission: dict[str, list[dict]],
) -> dict[str, set[int]]:
    """Returns currently selected IR hotspot indices by image."""
    return {
        key: {
            index
            for index, item in enumerate(objects)
            if item["label"] == "hotspot"
        }
        for key, objects in submission.items()
        if "/IR/" in key
    }


def _replace_lowest_in_domain(
    submission: dict[str, list[dict]],
    current: dict[str, set[int]],
    mapped: dict[str, set[int]],
    scores: dict[tuple[str, tuple[float, ...]], tuple[int, float]],
    domain_keys: set[str],
) -> tuple[dict[str, set[int]], int, int]:
    """Forces mapped panels while removing equally many weak IR candidates."""
    selected = {key: set(indices) for key, indices in current.items()}
    additions = [
        (key, index)
        for key, indices in mapped.items()
        if key in domain_keys
        for index in indices - selected.get(key, set())
    ]
    protected = {
        (key, index)
        for key, indices in mapped.items()
        for index in indices
    }
    removable = []
    for key in domain_keys:
        for index in selected.get(key, set()):
            if (key, index) in protected:
                continue
            polygon = submission[key][index]["points"]
            score = scores.get((key, _polygon_key(polygon)), (0, 0.0))
            removable.append((score, key, index))
    removable.sort()
    remove_count = min(len(additions), len(removable))
    for _, key, index in removable[:remove_count]:
        selected[key].remove(index)
    for key, index in additions[:remove_count]:
        selected.setdefault(key, set()).add(index)
    return selected, remove_count, len(additions) - remove_count


def _emit(
    base: dict[str, list[dict]],
    selection: dict[str, set[int]],
    reason: str,
    output_path: pathlib.Path,
) -> None:
    """Writes a relabelled detection submission."""
    output = copy.deepcopy(base)
    for key, objects in output.items():
        if "/IR/" not in key:
            continue
        selected = selection.get(key, set())
        for index, item in enumerate(objects):
            if index in selected:
                item["label"] = "hotspot"
                item["reason"] = reason
            else:
                item["label"] = "solar_panel"
                item.pop("reason", None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/predictions/det_consistency_ratematch_votes111.json",
        ),
    )
    parser.add_argument(
        "--detections",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/consistency_test_det.json",
        ),
    )
    parser.add_argument(
        "--colour-keys",
        type=pathlib.Path,
        default=pathlib.Path(
            "outputs/experiments/test_IR_false_colour_images.json",
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=pathlib.Path,
        default=pathlib.Path("outputs/predictions/det_cross_modal"),
    )
    parser.add_argument("--cap", type=int, default=2)
    return parser.parse_args()


def _create_fusions(
    base: dict[str, list[dict]],
    detections: dict[str, list[dict]],
    colour_keys: set[str],
    cap: int,
) -> FusionResult:
    """Builds fixed-count and union selections with audit statistics."""
    mapped = _mapped_panel_indices(base, cap)
    current = _selection_of(base)
    replaced, grey_count, colour_count, unfilled = _replace_domains(
        base,
        current,
        mapped,
        _hotspot_scores(detections),
        colour_keys,
    )
    union = {key: set(indices) for key, indices in current.items()}
    for key, indices in mapped.items():
        union.setdefault(key, set()).update(indices)
    return FusionResult(
        replaced=replaced,
        union=union,
        audit={
            "mapped": sum(len(indices) for indices in mapped.values()),
            "grey_replaced": grey_count,
            "colour_replaced": colour_count,
            "unfilled": unfilled,
            "current": sum(len(indices) for indices in current.values()),
            "union": sum(len(indices) for indices in union.values()),
        },
    )


def _replace_domains(
    base: dict[str, list[dict]],
    current: dict[str, set[int]],
    mapped: dict[str, set[int]],
    scores: dict[tuple[str, tuple[float, ...]], tuple[int, float]],
    colour_keys: set[str],
) -> tuple[dict[str, set[int]], int, int, int]:
    """Applies count-preserving replacements independently by IR domain."""
    ir_keys = {key for key in base if "/IR/" in key}
    replaced, grey_count, grey_unfilled = _replace_lowest_in_domain(
        base,
        current,
        mapped,
        scores,
        ir_keys - colour_keys,
    )
    replaced, colour_count, colour_unfilled = _replace_lowest_in_domain(
        base,
        replaced,
        mapped,
        scores,
        colour_keys,
    )
    return (
        replaced,
        grey_count,
        colour_count,
        grey_unfilled + colour_unfilled,
    )


def main() -> None:
    """Creates fixed-count and union cross-modal hotspot candidates."""
    args = _parse_args()
    base = json.loads(args.base.read_text(encoding="utf-8"))
    detections = json.loads(args.detections.read_text(encoding="utf-8"))
    colour_keys = set(json.loads(args.colour_keys.read_text(encoding="utf-8")))
    result = _create_fusions(base, detections, colour_keys, args.cap)
    reason = next(
        item["reason"]
        for objects in base.values()
        for item in objects
        if item["label"] == "hotspot"
    )
    fixed_path = args.output_prefix.with_name(
        f"{args.output_prefix.name}_replace.json",
    )
    union_path = args.output_prefix.with_name(
        f"{args.output_prefix.name}_union.json",
    )
    _emit(base, result.replaced, reason, fixed_path)
    _emit(base, result.union, reason, union_path)
    print(
        f"Mapped {result.audit['mapped']} EO cracks; replaced "
        f"{result.audit['grey_replaced']} grey and "
        f"{result.audit['colour_replaced']} colour candidates; unfilled "
        f"replacements {result.audit['unfilled']}",
    )
    print(
        f"Fixed-count hotspots {result.audit['current']}; "
        f"union hotspots {result.audit['union']}",
    )
    print(f"Wrote {fixed_path!s} and {union_path!s}")


if __name__ == "__main__":
    main()
