"""Builds matched legacy/diverse hotspot augmentation arms from fit data.

Example:
    python -m scripts.pipeline.prepare_position_hotspots --output DATA

Both arms contain identical backgrounds, paired normal controls and real
external views. Only local point/strip morphology changes. Calibration and
test examples are excluded from generation of training images.
"""

import argparse
import collections
import pathlib
from typing import Any

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw

from scripts.pipeline import prepare_manual_local_hotspots


BASE = pathlib.Path("data/processed/yolo/manual_local_hotspots_20261022")
SEED = 20261023


def canonical_view(data: dict[str, Any]) -> np.ndarray:
    """Returns the selected normal panel in canonical coordinates."""
    transform = cv2.getPerspectiveTransform(
        data["panel"],
        np.array([[0, 0], [95, 0], [95, 191], [0, 191]], np.float32),
    )
    return cv2.warpPerspective(data["gray"], transform, (96, 192))


def bright_anchor(normal: dict[str, Any]) -> list[float]:
    """Locates local brightness contrast without assigning component types."""
    gray = canonical_view(normal).astype(np.float32)
    contrast = gray - cv2.GaussianBlur(gray, (0, 0), 7)
    contrast[:4] = -np.inf
    contrast[-4:] = -np.inf
    contrast[:, :4] = -np.inf
    contrast[:, -4:] = -np.inf
    location = np.unravel_index(contrast.argmax(), gray.shape)
    return [float(location[1]) / 95, float(location[0]) / 191]


def point_pattern(
    normal: dict[str, Any],
    index: int,
    generator: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Samples grid locations or offsets from existing bright anchors."""
    if index % 2:
        anchor = bright_anchor(normal)
        center = np.array(anchor)
        center += generator.uniform(-0.08, 0.08, size=2)
        mode = "near_bright_anchor"
    else:
        cell = (index // 2) % 9
        center = np.array([cell % 3, cell // 3], dtype=float)
        center += generator.uniform(0.05, 0.95, size=2)
        center /= 3
        anchor = None
        mode = "grid_3x3"
    center = np.clip(center, 0.02, 0.98)
    verticals, horizontals = np.indices((192, 96), dtype=np.float32)
    horizontal_delta = (horizontals - center[0] * 95) / generator.uniform(3, 12)
    vertical_delta = (verticals - center[1] * 191) / generator.uniform(4, 18)
    heat = np.exp(-(horizontal_delta ** 2 + vertical_delta ** 2))
    heat *= generator.uniform(25, 100)
    return heat.astype(np.float32), {
        "mode": mode,
        "center": center.tolist(),
        "anchor": anchor,
    }


def rectangle_pattern(
    index: int,
    generator: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Samples partial strips and localized blocks, including all edges."""
    heat = np.zeros((192, 96), dtype=np.float32)
    mode = ("vertical_strip", "horizontal_strip", "block")[index % 3]
    if mode == "vertical_strip":
        width, height = generator.uniform(0.05, 0.25), generator.uniform(0.3, 1)
    elif mode == "horizontal_strip":
        width, height = generator.uniform(0.3, 1), generator.uniform(0.04, 0.18)
    else:
        width = generator.uniform(0.12, 0.4)
        height = generator.uniform(0.06, 0.2)
    left = generator.uniform(0, 1 - width)
    top = generator.uniform(0, 1 - height)
    edge = (index // 3) % 5
    if edge == 1:
        left = 0
    elif edge == 2:
        left = 1 - width
    elif edge == 3:
        top = 0
    elif edge == 4:
        top = 1 - height
    horizontal_start, horizontal_end = np.rint(
        [left * 96, (left + width) * 96],
    ).astype(int)
    vertical_start, vertical_end = np.rint(
        [top * 192, (top + height) * 192],
    ).astype(int)
    heat[vertical_start:vertical_end, horizontal_start:horizontal_end] = (
        generator.uniform(12, 55)
    )
    blurred = cv2.GaussianBlur(heat, (0, 0), generator.uniform(0.6, 1.8))
    return blurred, {
        "mode": mode,
        "edge": edge,
        "bounds": [left, top, width, height],
    }


def context(groups: dict[int, list[Any]], generator: Any) -> dict[str, Any]:
    """Selects a shared normal image and one shared panel."""
    group = int(generator.choice(sorted(groups)))
    row = dict(groups[group][int(generator.integers(len(groups[group])))])
    selected = int(generator.integers(len(row["panels"])))
    row["panels"] = [row["panels"][selected]]
    return row


def episode(
    row: dict[str, Any],
    index: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Generates both positives and an unchanged normal on one panel."""
    pipeline = prepare_manual_local_hotspots
    kind = ("point", "strip", "area")[index // 48]
    normal = pipeline.render(row, "normal", np.random.default_rng(seed))
    original = pipeline.render(row, kind, np.random.default_rng(seed + index))
    if kind == "point":
        heat, metadata = point_pattern(
            normal,
            index,
            np.random.default_rng(seed + index),
        )
    elif kind == "strip":
        heat, metadata = rectangle_pattern(
            index - 48,
            np.random.default_rng(seed + index),
        )
    else:
        return original, original, {"mode": "unchanged_area", "normal": normal}
    diverse = pipeline.render(
        row,
        kind,
        np.random.default_rng(seed),
        pattern=heat,
    )
    return original, diverse, {**metadata, "normal": normal}


def save_episode(
    root: pathlib.Path,
    row: dict[str, Any],
    index: int,
    images: dict[str, Any],
) -> dict[str, list[Any]]:
    """Writes matched positive views and their shared unchanged normal."""
    pipeline = prepare_manual_local_hotspots
    records = {}
    for arm in ("control", "diverse"):
        saved = pipeline.save_views(
            root / "synthetic" / arm,
            row,
            index,
            images[arm],
        )
        for record in saved:
            record["placement"] = (
                images["metadata"] if arm == "diverse" else None
            )
            record["rejected_contexts"] = images["attempt"]
        if index < 48:
            saved.extend(pipeline.save_views(
                root / "synthetic" / arm,
                {**row, "kind": "normal"},
                index + 144,
                images["normal"],
            ))
        records[arm] = saved
    return records


def generate(
    root: pathlib.Path,
    partition: str,
    seed: int = SEED,
) -> dict[str, list[Any]]:
    """Creates equal-sized arms with matched point/normal pairs."""
    groups = prepare_manual_local_hotspots.normal_backgrounds(partition)
    generator = np.random.default_rng(seed + (partition != "fit"))
    records: dict[str, list[Any]] = {"control": [], "diverse": []}
    for arm in records:
        (root / "synthetic" / arm).mkdir(parents=True)
    for index in range(144):
        for attempt in range(30):
            row = context(groups, generator)
            try:
                original, diverse, metadata = episode(
                    row,
                    index,
                    seed + 10000 * (partition != "fit"),
                )
            except ValueError as error:
                if "Invisible synthetic heat" not in str(error):
                    raise
                continue
            break
        else:
            raise ValueError(f"Invisible heat in 30 contexts at index {index}")
        row["kind"] = ("point", "strip", "area")[index // 48]
        for arm, arm_records in save_episode(root, row, index, {
            "control": original,
            "diverse": diverse,
            "normal": metadata["normal"],
            "metadata": {
                key: value for key, value in metadata.items() if key != "normal"
            },
            "attempt": attempt,
        }).items():
            records[arm].extend(arm_records)
    return records


def datasets(root: pathlib.Path, records: dict[str, list[Any]]) -> None:
    """Keeps reference real views and validation byte-identical in both arms."""
    pipeline = prepare_manual_local_hotspots
    reference = pipeline.read(BASE / "datasets/augmented/manifest.json")
    real = []
    for row in reference["train"]:
        if not row["source"].startswith("manual_"):
            real.append(row)
    if len(real) != 384:
        raise ValueError("Expected 384 fixed real training views")
    for arm, manual in records.items():
        training: list[Any] = []
        for index, row in enumerate(manual):
            training.extend((dict(real[index]), dict(row)))
        valid = [dict(row) for row in reference["valid"]]
        destination = root / "datasets" / arm
        pipeline.link_split(destination, "train", training)
        pipeline.link_split(destination, "valid", valid)
        pipeline.write(destination / "manifest.json", {
            "train": training,
            "valid": valid,
        })
        pipeline.audit_views({"train": manual})


def marked_image(row: dict[str, Any]) -> PIL.Image.Image:
    """Loads a view and marks its actual target box in red."""
    with PIL.Image.open(row["image_path"]) as opened:
        image = opened.convert("RGB")
    box = pathlib.Path(row["label_path"]).read_text(encoding="utf-8").split()
    if box:
        horizontal, vertical, width, height = map(float, box[1:])
        PIL.ImageDraw.Draw(image).rectangle(
            (
                (horizontal - width / 2) * image.width,
                (vertical - height / 2) * image.height,
                (horizontal + width / 2) * image.width,
                (vertical + height / 2) * image.height,
            ),
            outline="red",
            width=2,
        )
    return image


def gallery(root: pathlib.Path, records: list[Any]) -> None:
    """Renders selected views with actual red mask-derived boxes."""
    selected = []
    for kind in ("point", "strip", "area", "normal"):
        matching = [row for row in records if row["kind"] == kind]
        selected.extend(matching[:8:2])
    canvas = PIL.Image.new("RGB", (1200, 1200))
    for index, row in enumerate(selected):
        image = marked_image(row)
        image.thumbnail((300, 270))
        position = ((index % 4) * 300, (index // 4) * 300 + 25)
        canvas.paste(image, position)
        PIL.ImageDraw.Draw(canvas).text(
            (position[0] + 3, position[1] - 20),
            row["kind"] + " | " + row["background_id"],
            fill="white",
        )
    canvas.save(root / "preview.jpg")


def main() -> None:
    """Builds a complete, audited comparison dataset without training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--partition",
        choices=("fit", "calibration"),
        default="fit",
    )
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    records = generate(arguments.output, arguments.partition, arguments.seed)
    if arguments.partition == "fit":
        datasets(arguments.output, records)
    else:
        for rows in records.values():
            prepare_manual_local_hotspots.audit_views({"valid": rows})
    counts = {}
    for arm, rows in records.items():
        counts[arm] = dict(collections.Counter(row["kind"] for row in rows))
    prepare_manual_local_hotspots.write(arguments.output / "protocol.json", {
        "seed": arguments.seed,
        "records": records,
        "counts": counts,
        "partition": arguments.partition,
        "views_per_arm": 768 if arguments.partition == "fit" else 384,
        "real_views_per_arm": 384 if arguments.partition == "fit" else 0,
        "synthetic_views_per_arm": 384,
        "paired_normal_contexts": 48,
        "validation": "original baseline unchanged; extra diagnostics separate",
        "diagnostic_limit": (
            "Synthetic coverage is not real-world accuracy. Shared scene "
            "ancestry is grouped; templates use separate calibration seeds."
        ),
        "test_used_for_generation": False,
        "scope": "combined morphology ablation; not isolated position only",
        "state": "generated_and_mask_audited_not_trained",
    })
    gallery(arguments.output, records["diverse"])
    print("POSITION_DATA_COMPLETE", counts, flush=True)


if __name__ == "__main__":
    main()
