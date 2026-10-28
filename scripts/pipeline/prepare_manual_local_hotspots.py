"""Builds procedural local heat targets without whole-panel pseudo boxes.

Usage:
    python -m scripts.pipeline.prepare_manual_local_hotspots --output DATA

Only annotated-normal official fit backgrounds enter training. Calibration
backgrounds produce a separate synthetic diagnostic set. Original external
Solar/CSD holdouts and the official final212 never enter generated training.
"""

import argparse
import collections
import hashlib
import json
import pathlib
from typing import Any

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw


REFERENCE = pathlib.Path("data/processed/yolo/solar_csd_local_hotspots")
PROTOCOL = pathlib.Path(
    "outputs/experiments/all_sources_joint_20261020/protocol.json",
)
OFFICIAL = pathlib.Path(
    "outputs/experiments/anythermal_segmentation_20261020/"
    "official_manifest.json",
)
KINDS = (
    "point",
    "strip",
    "area",
    "normal",
)


def read(path: pathlib.Path) -> Any:
    """Reads an existing provenance artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: pathlib.Path, value: Any) -> None:
    """Writes a dataset artifact with actual, rather than promised, state."""
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def normal_backgrounds(split: str) -> dict[int, list[Any]]:
    """Returns normal-only quadrilaterals balanced by scene ancestry."""
    allowed = set(read(PROTOCOL)["official_partitions"][split]["ids"])
    groups: dict[int, list[Any]] = collections.defaultdict(list)
    for row in read(OFFICIAL):
        if row["id"] not in allowed:
            continue
        shapes = read(pathlib.Path(row["label_path"]))["shapes"]
        if any(shape["label"] == "hotspot" for shape in shapes):
            continue
        panels = []
        for shape in shapes:
            points = np.asarray(shape["points"], dtype=np.float32)
            if shape["label"] == "solar_panel" and points.shape == (4, 2):
                if abs(cv2.contourArea(points)) >= 500:
                    panels.append(points.tolist())
        if panels:
            groups[row["scene_group"]].append({**row, "panels": panels})
    if not groups:
        raise ValueError(f"No eligible normal backgrounds for {split!r}")
    return dict(groups)


def heat_pattern(kind: str, generator: Any) -> np.ndarray:
    """Returns an additive pattern in canonical panel coordinates."""
    vertical, horizontal = np.indices((192, 96), dtype=np.float32)
    pattern: np.ndarray = np.zeros((192, 96), dtype=np.float32)
    if kind == "point":
        horizontal = (
            horizontal - generator.uniform(0.2, 0.8) * 96
        ) / generator.uniform(5, 12)
        vertical = (
            vertical - generator.uniform(0.2, 0.8) * 192
        ) / generator.uniform(7, 18)
        pattern = np.exp(-(horizontal ** 2 + vertical ** 2))
        pattern *= generator.uniform(30, 100)
    elif kind == "strip":
        left = int(generator.integers(2, 65))
        width = int(generator.integers(15, 31))
        top = int(generator.integers(0, 50))
        pattern[top:, left:left + width] = generator.uniform(12, 42)
        pattern = cv2.GaussianBlur(pattern, (0, 0), 1.1)
    elif kind == "area":
        pattern = generator.uniform(10, 38) * (
            0.85 + 0.15 * np.cos(horizontal / 30)
        )
    elif kind != "normal":
        raise ValueError(f"Unknown heat morphology {kind!r}")
    return pattern.astype(np.float32)


def render(
    row: Any,
    kind: str,
    generator: Any,
    pattern: np.ndarray | None = None,
) -> dict[str, Any]:
    """Records observable added heat after warping, clipping and rounding."""
    with PIL.Image.open(row["image_path"]) as opened:
        gray = np.asarray(opened.convert("L"))
    points = np.asarray(
        row["panels"][int(generator.integers(len(row["panels"])))],
        dtype=np.float32,
    )
    angles = np.arctan2(*(points - points.mean(axis=0))[:, ::-1].T)
    points = points[np.argsort(angles)]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    transform = cv2.getPerspectiveTransform(
        np.array([
            [0, 0],
            [95, 0],
            [95, 191],
            [0, 191],
        ], np.float32),
        points,
    )
    if pattern is None:
        pattern = heat_pattern(kind, generator)
    if pattern.shape != (192, 96) or not np.isfinite(pattern).all():
        raise ValueError("Expected finite 192x96 canonical heat pattern")
    if np.any(pattern < 0):
        raise ValueError("Additive heat must be nonnegative")
    added = cv2.warpPerspective(
        pattern,
        transform,
        (gray.shape[1], gray.shape[0]),
    )
    panel = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(panel, np.rint(points).astype(np.int32), 1)
    after = np.rint(np.clip(gray.astype(float) + added * panel, 0, 255))
    delta = after - gray
    mask = delta >= max(2.0, float(delta.max()) * 0.2)
    if kind == "normal":
        mask[:] = False
    elif int(mask.sum()) < 2:
        raise ValueError(f"Invisible synthetic heat on {row['id']!r}")
    if np.any(delta[panel == 0]) or np.any(delta[mask] <= 0):
        raise ValueError("Synthetic target does not match observable heat")
    return {"gray": after.astype(np.uint8), "mask": mask, "panel": points}


def mask_label(mask: np.ndarray) -> str:
    """Computes the tight pixel-support box instead of a panel extent."""
    if not mask.any():
        return ""
    vertical, horizontal = np.nonzero(mask)
    left, right = int(horizontal.min()), int(horizontal.max()) + 1
    top, bottom = int(vertical.min()), int(vertical.max()) + 1
    values = (
        (left + right) / (2 * mask.shape[1]),
        (top + bottom) / (2 * mask.shape[0]),
        (right - left) / mask.shape[1],
        (bottom - top) / mask.shape[0],
    )
    return "0 " + " ".join(f"{value:.8f}" for value in values) + "\n"


def save_views(
    root: pathlib.Path,
    row: Any,
    index: int,
    data: Any,
) -> list[Any]:
    """Writes gray and INFERNO views with identical local heat targets."""
    result = []
    stem = f"manual_{index:04d}"
    mask_path = root / f"{stem}_mask.png"
    PIL.Image.fromarray(data["mask"].astype(np.uint8) * 255).save(mask_path)
    for domain in ("gray", "colour"):
        pixels = cv2.cvtColor(data["gray"], cv2.COLOR_GRAY2RGB)
        if domain == "colour":
            pixels = cv2.cvtColor(
                cv2.applyColorMap(data["gray"], cv2.COLORMAP_INFERNO),
                cv2.COLOR_BGR2RGB,
            )
        image_path = root / f"{stem}_{domain}.png"
        label_path = image_path.with_suffix(".txt")
        PIL.Image.fromarray(pixels).save(image_path)
        label_path.write_text(mask_label(data["mask"]))
        result.append({
            "image_path": str(image_path.resolve()),
            "label_path": str(label_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "source": f"manual_{domain}",
            "kind": row["kind"],
            "background_id": row["id"],
            "scene_group": row["scene_group"],
            "positive_pixels": int(data["mask"].sum()),
            "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "target_support": "actual rounded added heat >=max(2,20%peak)",
        })
    return result


def generate(
    root: pathlib.Path,
    split: str,
    count: int,
) -> list[Any]:
    """Generates paired views with disjoint fit/calibration ancestry."""
    destination = root / "synthetic" / split
    destination.mkdir(parents=True)
    groups = normal_backgrounds("fit" if split == "train" else "calibration")
    generator = np.random.default_rng(20261022 + (split == "valid"))
    records = []
    for index in range(count):
        group = int(generator.choice(sorted(groups)))
        row = dict(groups[group][int(generator.integers(len(groups[group])))])
        row["kind"] = KINDS[index % len(KINDS)]
        records.extend(save_views(
            destination,
            row,
            index,
            render(row, row["kind"], generator),
        ))
    return records


def external_records(split: str) -> list[Any]:
    """Preserves the exact original273/110 local-box manifests."""
    records = read(REFERENCE / "manifest.json")[split]
    return [{
        **row,
        "image_path": str(
            (REFERENCE / split / "images" / row["output"]).resolve(),
        ),
        "label_path": str(
            (REFERENCE / split / "labels" / row["output"])
            .with_suffix(".txt").resolve(),
        ),
    } for row in records]


def link_split(
    root: pathlib.Path,
    split: str,
    records: list[Any],
) -> None:
    """Links immutable source views under the existing detector schema."""
    for name in ("images", "labels"):
        (root / split / name).mkdir(parents=True)
    for index, row in enumerate(records):
        output = f"sample_{index:04d}" + pathlib.Path(row["image_path"]).suffix
        row["output"] = output
        (root / split / "images" / output).symlink_to(row["image_path"])
        (root / split / "labels" / output).with_suffix(".txt").symlink_to(
            row["label_path"],
        )


def make_datasets(root: pathlib.Path, generated: dict[str, list[Any]]) -> None:
    """Matches768 updates-per-epoch views, with 50% manual in treatment."""
    external = external_records("train")
    generator = np.random.default_rng(20261022)
    indices: list[int] = []
    while len(indices) < 768:
        indices.extend(generator.permutation(len(external)).tolist())
    for arm in ("control", "augmented"):
        training = []
        for index, manual in enumerate(generated["train"]):
            training.append(dict(external[indices[index]]))
            training.append(dict(
                manual if arm == "augmented"
                else external[indices[index + 384]],
            ))
        validation = external_records("valid") + generated["valid"]
        destination = root / "datasets" / arm
        link_split(destination, "train", training)
        link_split(destination, "valid", validation)
        write(destination / "manifest.json", {
            "train": training,
            "valid": validation,
        })


def audit_views(generated: dict[str, list[Any]]) -> None:
    """Checks every saved box against its mask and background allowlist."""
    for split, records in generated.items():
        allowed = set(read(PROTOCOL)["official_partitions"][
            "fit" if split == "train" else "calibration"
        ]["ids"])
        for row in records:
            with PIL.Image.open(row["mask_path"]) as image:
                mask = np.asarray(image) > 0
            label = pathlib.Path(row["label_path"]).read_text(encoding="utf-8")
            if mask_label(mask) != label:
                raise ValueError("Saved local box differs from saved heat mask")
            if row["background_id"] not in allowed:
                raise ValueError("Synthetic background escaped its partition")


def save_preview(root: pathlib.Path, records: list[Any]) -> None:
    """Draws actual local-mask boxes for all four procedural morphologies."""
    preview = PIL.Image.new("RGB", (1280, 1024))
    for index, row in enumerate(records[:8]):
        with PIL.Image.open(row["image_path"]) as opened:
            image = opened.convert("RGB")
        label = pathlib.Path(row["label_path"]).read_text(
            encoding="utf-8",
        ).split()
        if label:
            center_x, center_y, width, height = map(float, label[1:])
            PIL.ImageDraw.Draw(image).rectangle(
                (
                    (center_x - width / 2) * image.width,
                    (center_y - height / 2) * image.height,
                    (center_x + width / 2) * image.width,
                    (center_y + height / 2) * image.height,
                ),
                outline="red",
                width=2,
            )
        image.thumbnail((320, 512))
        preview.paste(image, ((index % 4) * 320, (index // 4) * 512))
    preview.save(root / "mask_box_preview.png")


def main() -> None:
    """Builds a bounded paired dataset and checks actual mask/box files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    generated = {
        "train": generate(
            arguments.output,
            "train",
            192,
        ),
        "valid": generate(
            arguments.output,
            "valid",
            60,
        ),
    }
    audit_views(generated)
    make_datasets(arguments.output, generated)
    write(arguments.output / "protocol.json", {
        "generated": generated,
        "train_views": 384,
        "valid_views": 120,
        "training_real_originals": 273,
        "training_real_repeated_views": 384,
        "training_manual_views": 384,
        "batch": 8,
        "steps_per_epoch": 96,
        "pair_palette_ancestry": "gray/colour variants remain in same split",
        "mask_box_audit": "all504 views pass exact saved-mask bbox checks",
        "official_final212_used_for_generation": False,
        "classifier_oof_limitation": (
            "Detector sees fit636 backgrounds; downstream classifier OOF "
            "is not end-to-end OOF."
        ),
    })
    save_preview(arguments.output, generated["train"])
    print("MANUAL_LOCAL_DATASET_COMPLETE", str(arguments.output), flush=True)


if __name__ == "__main__":
    main()
