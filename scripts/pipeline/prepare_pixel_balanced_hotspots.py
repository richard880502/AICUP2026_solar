"""Balances point heat size and roundness at fixed scene positions.

Example:
    python -m scripts.pipeline.prepare_pixel_balanced_hotspots --help

The same backgrounds, selected panels, centers, source-normal controls,
strips, blocks and whole-panel heat remain fixed. Added point support is
balanced across three actual detector-input pixel bins at native448/640.
Point profiles become image-space isotropic Gaussians, so this experiment
cannot isolate size from roundness versus the canonical anisotropic control.
Labels always come from observable rounded heat, never desired extents.
"""

import argparse
import collections
import copy
import pathlib
from typing import Any

import cv2
import numpy as np

from pvdefect import cli
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import synthetic_panel_stress
from scripts.pipeline import prepare_manual_local_hotspots
from scripts.pipeline import prepare_position_hotspots


PIXEL_BINS = ((3.0, 5.0), (6.0, 8.0), (9.0, 16.0))


def input_ratio(shape: tuple[int, ...]) -> np.ndarray:
    """Matches floor-rounded detector resize dimensions at448/640."""
    height, width = shape
    if min(shape) <= 0 or max(shape) > 640:
        raise ValueError("Pixel balancing requires a positive canvas <=640px")
    factor = min(448 / min(shape), 640 / max(shape))
    return np.floor(np.array([width, height]) * factor) / [width, height]


def pixel_extent(mask: np.ndarray) -> float:
    """Returns the tight target's long side after native detector resize."""
    boxes = synthetic_panel_stress.mask_box(mask)
    if boxes.shape[0] == 0:
        return 0.0
    extent = (boxes[0, 2:] - boxes[0, :2]) * input_ratio(mask.shape)
    return float(extent.max())


def distances(normal: Any, center: list[float]) -> np.ndarray:
    """Measures canonical pixels in source-image Euclidean coordinates."""
    transform = cv2.getPerspectiveTransform(
        np.array([[0, 0], [95, 0], [95, 191], [0, 191]], np.float32),
        normal["panel"],
    )
    vertical, horizontal = np.indices((192, 96), dtype=np.float32)
    grid = np.stack((horizontal, vertical), axis=-1)
    projected = cv2.perspectiveTransform(grid, transform)
    anchor = np.array([[center]], dtype=np.float32) * [95, 191]
    location = cv2.perspectiveTransform(anchor.astype(np.float32), transform)
    return ((projected - location[0, 0]) ** 2).sum(axis=-1)


def sized_render(row: Any, state: Any, sigma: float) -> Any:
    """Uses the unchanged image rendering and mask support definitions."""
    heat = np.exp(-state["distances"] / sigma ** 2)
    peak = float(heat.max())
    if peak == 0:
        raise ValueError("Invisible synthetic heat from undersampled pattern")
    heat /= peak
    heat *= state["amplitude"]
    return prepare_manual_local_hotspots.render(
        row,
        "point",
        np.random.default_rng(0),
        pattern=heat.astype(np.float32),
    )


def calibrate(row: Any, state: Any, target: Any) -> tuple[Any, float]:
    """Requires observable target size in the declared bin, without clipping."""
    low = 0.001
    high = target[1] / float(input_ratio(state["normal"]["gray"].shape).min())
    best = None
    for _ in range(18):
        middle = (low + high) / 2
        try:
            rendered = sized_render(row, state, middle)
        except ValueError as error:
            if "Invisible synthetic heat" not in str(error):
                raise
            low = middle
            continue
        actual = pixel_extent(rendered["mask"])
        if target[0] <= actual <= target[1]:
            best = (rendered, actual)
            if abs(actual - state["desired"]) < 0.5:
                return best
        if actual < state["desired"]:
            low = middle
        else:
            high = middle
    if best is None:
        raise ValueError(
            f"Could not realize pixel bin {target!r} on {row['id']}",
        )
    return best


def point_episode(
    context: Any,
    record: Any,
    index: int,
) -> tuple[Any, Any, Any]:
    """Retains the original point center while changing its observable size."""
    sample = context["sample"]
    row = {
        "id": sample.sample_id,
        "image_path": str(sample.image_path),
        "panels": [sample.shapes[context["target"]].points.tolist()],
        "kind": "point",
        "scene_group": record["scene_group"],
    }
    normal = prepare_manual_local_hotspots.render(
        row,
        "normal",
        np.random.default_rng(0),
    )
    pattern, _ = prepare_position_hotspots.point_pattern(
        normal,
        index,
        np.random.default_rng(context["point_seed"] + index),
    )
    target = PIXEL_BINS[index % len(PIXEL_BINS)]
    state = {
        "normal": normal,
        "amplitude": float(pattern.max()),
        "distances": distances(normal, record["placement"]["center"]),
        "desired": float(np.random.default_rng(20261105 + index).uniform(
            *target,
        )),
    }
    rendered, actual = calibrate(row, state, target)
    return row, rendered, {
        **record["placement"],
        "pixel_bin": list(target),
        "desired_input_long_side": state["desired"],
        "actual_input_long_side": actual,
        "original_input_long_side": float((
            (context["boxes"][0, 2:] - context["boxes"][0, :2])
            * input_ratio(normal["gray"].shape)
        ).max()),
        "source_amplitude": state["amplitude"],
    }


def generate(options: Any) -> list[Any]:
    """Replaces paired gray/INFERNO point views without resampling scenes."""
    protocol = hotspot_improvement_common.read(options.protocol)
    truth = synthetic_panel_stress.contexts(options.protocol, options.partition)
    by_name = {}
    output = []
    for record in protocol["records"]["diverse"]:
        if record["kind"] != "point":
            output.append(copy.deepcopy(record))
            continue
        name = pathlib.Path(record["image_path"]).name
        index = int(name.split("_")[1])
        if index not in by_name:
            context = truth[name]
            context["point_seed"] = protocol["seed"] + (
                10000 * (options.partition != "fit")
            )
            row, rendered, metadata = point_episode(context, record, index)
            saved = prepare_manual_local_hotspots.save_views(
                options.output / "synthetic/diverse",
                row,
                index,
                rendered,
            )
            for view in saved:
                view["placement"] = metadata
            by_name[index] = {view["source"]: view for view in saved}
        output.append({
            **by_name[index][record["source"]],
            "paired_original_pixel_sha256": record["pixel_sha256"],
        })
    if len(by_name) != 48 or len(output) != 384:
        raise ValueError("Expected48 point pairs and384 total manual views")
    return output


def main() -> None:
    """Builds the size-balanced arm and audits all actual masks and pixels."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--protocol", "--output"))
    parser.add_argument(
        "--partition",
        choices=("fit", "calibration"),
        required=True,
    )
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "synthetic/diverse").mkdir(parents=True)
    records = generate(options)
    if options.partition == "fit":
        prepare_position_hotspots.datasets(options.output, {"diverse": records})
    else:
        prepare_manual_local_hotspots.audit_views({"valid": records})
    hotspot_improvement_common.write(options.output / "protocol.json", {
        "records": {"diverse": records},
        "partition": options.partition,
        "seed": 20261105,
        "pixel_bins": PIXEL_BINS,
        "native_detector_sizes": [448, 640],
        "source_protocol_sha256": hotspot_improvement_common.digest(
            options.protocol,
        ),
        "counts": dict(collections.Counter(row["kind"] for row in records)),
        "scope": "only point profiles change; source scenes/positions retained",
        "point_profile": "image-space isotropic Gaussian; canonical peak fixed",
        "test_used_for_generation": False,
    })
    prepare_position_hotspots.gallery(options.output, records)
    print("PIXEL_BALANCED_DATA_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
