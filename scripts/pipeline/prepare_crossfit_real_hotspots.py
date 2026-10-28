"""Builds grouped cross-fitting datasets with real official local hotspots.

Usage:
    python -m scripts.pipeline.prepare_crossfit_real_hotspots --output DIR

Official labels mark whole hotspot modules. The local box inside a labelled
module is its largest connected region clearly warmer than the image's normal
modules (median + max(8, 3 MAD)), falling back to the score-weighted fusion
of three frozen member detectors' boxes (pb_s1, pixel_balanced, multiscale).
Modules with neither are painted with the normal-module median so they never
become background. Fold k trains on the base synthetic and external split
plus official images of the other four scene-group folds: positives, an
INFERNO copy of each positive, and as many hotspot-free images. The
historical 212 images are never used.
"""

import argparse
import json
import pathlib
import random
from typing import Any

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold

BASE = pathlib.Path(
    "data/processed/yolo/pixel_balanced_hotspots_20261023/datasets/diverse",
)
OFFICIAL = pathlib.Path("data/raw/9_16_train_set/train/IR")
BOXES = pathlib.Path("outputs/experiments/crossfit_real_20261023/train_boxes")
MEMBERS = ("pb_s1", "pixel_balanced", "multiscale")
FOLDS = 5
Box = tuple[float, float, float, float, float, int]


def read(path: pathlib.Path) -> Any:
    """Reads one UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def member_boxes(stem: str, width: int, height: int) -> list[Box]:
    """Returns pixel boxes with confidence and member index."""
    boxes = []
    for member, name in enumerate(MEMBERS):
        path = BOXES / name / "labels" / f"{stem}.txt"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                _, cx, cy, w, h, conf = map(float, line.split())
                boxes.append((
                    (cx - w / 2) * width, (cy - h / 2) * height,
                    (cx + w / 2) * width, (cy + h / 2) * height,
                    conf, member,
                ))
    return boxes


def iou(first: Box, second: Box) -> float:
    """Axis-aligned box IoU."""
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    inter = width * height
    union = ((first[2] - first[0]) * (first[3] - first[1])
             + (second[2] - second[0]) * (second[3] - second[1]) - inter)
    return inter / union if union > 0 else 0.0


def fused_box(polygon: np.ndarray, boxes: list[Box]) -> np.ndarray | None:
    """Fuses member boxes around the strongest one centred in the module."""
    inside = [
        box for box in boxes
        if cv2.pointPolygonTest(
            polygon,
            ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
            False,
        ) >= 0
    ]
    if not inside:
        return None
    anchor = max(inside, key=lambda box: box[4])
    group = [box for box in inside if iou(anchor, box) >= 0.3]
    weights = np.array([box[4] for box in group])
    coords = np.array([box[:4] for box in group])
    fused: np.ndarray = (coords * weights[:, None]).sum(0) / weights.sum()
    return fused


def warm_pixels(gray: np.ndarray, normal_mask: np.ndarray) -> np.ndarray:
    """Pixels above the normal-module median by max(8, 3 MAD)."""
    reference = (
        gray[normal_mask > 0] if normal_mask.any() else gray.reshape(-1)
    )
    median = float(np.median(reference))
    mad = float(np.median(np.abs(reference - median))) * 1.4826
    warm: np.ndarray = (gray.astype(np.float32) - median) > max(
        8.0, 3.0 * mad,
    )
    return warm


def thermal_box(
    gray: np.ndarray,
    polygon: np.ndarray,
    normal_mask: np.ndarray,
) -> np.ndarray | None:
    """Largest region inside the module clearly warmer than normal ones."""
    inside = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(inside, [polygon], 1)
    hot = warm_pixels(gray, normal_mask) & (inside > 0)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        hot.astype(np.uint8),
        connectivity=8,
    )
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left, top, width, height, area = stats[best]
    if area < 4:
        return None
    return np.array([left, top, left + width, top + height], dtype=float)


def yolo_line(box: np.ndarray, width: int, height: int) -> str:
    """Formats one clipped pixel box as a class-zero YOLO label."""
    x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
    return (
        f"0 {(x1 + x2) / 2 / width:.8f} {(y1 + y2) / 2 / height:.8f} "
        f"{(x2 - x1) / width:.8f} {(y2 - y1) / height:.8f}"
    )


def normal_modules(
    image: np.ndarray,
    polygons: list[np.ndarray],
) -> tuple[np.ndarray, list[int]]:
    """Normal-module mask and its median BGR colour for painting."""
    normal = np.zeros(image.shape[:2], np.uint8)
    for polygon in polygons:
        cv2.fillPoly(normal, [polygon], 1)
    source = image[normal > 0] if normal.any() else image.reshape(-1, 3)
    fill: list[int] = np.median(source, axis=0).astype(np.uint8).tolist()
    return normal, fill


def official_view(image_id: str) -> tuple[np.ndarray, list[str], int, int]:
    """Returns the edited gray image, YOLO lines, painted and total counts."""
    loaded = cv2.imread(str(OFFICIAL / "image" / f"{image_id}.jpg"))
    if loaded is None:
        raise FileNotFoundError(image_id)
    image: np.ndarray = loaded
    height, width = image.shape[:2]
    shapes = read(OFFICIAL / "label" / f"{image_id}.json")["shapes"]
    polygons = {
        label: [
            np.round(np.array(shape["points"])).astype(np.int32)
            for shape in shapes if shape["label"] == label
        ]
        for label in ("solar_panel", "hotspot")
    }
    normal, fill = normal_modules(image, polygons["solar_panel"])
    boxes = member_boxes(image_id, width, height)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines, painted = [], 0
    for polygon in polygons["hotspot"]:
        box = thermal_box(gray, polygon, normal)
        if box is None:
            box = fused_box(polygon, boxes)
        if box is None:
            cv2.fillPoly(image, [polygon], fill)
            painted += 1
        else:
            lines.append(yolo_line(box, width, height))
    return image, lines, painted, len(polygons["hotspot"])


def scene_folds() -> tuple[list[str], dict[str, int]]:
    """Assigns the 834 strict-train images to grouped folds."""
    splits = read(pathlib.Path("data/processed/splits_strict.json"))
    group = dict(zip(splits["ids"], splits["group"]))
    train_ids = sorted(
        path.stem.removeprefix("official_")
        for path in pathlib.Path(
            "data/processed/yolo/strict40_official/train/images",
        ).iterdir()
    )
    groups = np.array([group[image_id] for image_id in train_ids])
    fold_of = {}
    for fold, (_, held) in enumerate(
        GroupKFold(FOLDS).split(train_ids, groups=groups),
    ):
        for index in held:
            fold_of[train_ids[index]] = fold
    return train_ids, fold_of


def write_pool(
    pool: pathlib.Path,
    views: dict[str, tuple[np.ndarray, list[str]]],
) -> None:
    """Writes every official view once; folds only link to them."""
    pool.mkdir(parents=True)
    for image_id, (image, lines) in views.items():
        cv2.imwrite(str(pool / f"{image_id}_gray.png"), image)
        text = "\n".join(lines) + ("\n" if lines else "")
        (pool / f"{image_id}_gray.txt").write_text(text, encoding="utf-8")
        if lines:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(
                str(pool / f"{image_id}_inferno.png"),
                cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO),
            )
            (pool / f"{image_id}_inferno.txt").write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )


def link_base(root: pathlib.Path, base_manifest: dict[str, Any]) -> None:
    """Links the unchanged base training and validation files."""
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            (root / split / kind).mkdir(parents=True)
        for row in base_manifest[split]:
            names = (
                ("images", row["output"]),
                ("labels", pathlib.Path(row["output"]).with_suffix(
                    ".txt").name),
            )
            for kind, name in names:
                target = (BASE / split / kind / name).resolve()
                if target.exists():
                    (root / split / kind / name).symlink_to(target)


def write_fold(
    root: pathlib.Path,
    pool: pathlib.Path,
    chosen: list[tuple[str, str]],
    base_manifest: dict[str, Any],
) -> int:
    """Creates one fold dataset and returns its training view count."""
    link_base(root, base_manifest)
    manifest = {
        "train": list(base_manifest["train"]),
        "valid": list(base_manifest["valid"]),
    }
    for image_id, style in chosen:
        output = f"official_{image_id}_{style}.png"
        (root / "train/images" / output).symlink_to(
            (pool / f"{image_id}_{style}.png").resolve(),
        )
        (root / "train/labels" / f"official_{image_id}_{style}.txt").symlink_to(
            (pool / f"{image_id}_{style}.txt").resolve(),
        )
        manifest["train"].append({
            "source": f"official_{style}",
            "output": output,
            "official_id": image_id,
        })
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=1),
        encoding="utf-8",
    )
    return len(manifest["train"])


def official_views(
    train_ids: list[str],
) -> tuple[dict[str, tuple[np.ndarray, list[str]]], dict[str, int]]:
    """Edits every strict-train image and counts painted hotspots."""
    views, stats = {}, {"hotspots": 0, "painted": 0}
    for image_id in train_ids:
        image, lines, painted, count = official_view(image_id)
        views[image_id] = (image, lines)
        stats["hotspots"] += count
        stats["painted"] += painted
    return views, stats


def fold_choice(
    fold: int,
    seed: int,
    sources: tuple[list[str], list[str], dict[str, int]],
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Positives, INFERNO copies and equal negatives outside the fold."""
    positives, negatives, fold_of = sources
    fold_pos = [i for i in positives if fold_of[i] != fold]
    fold_neg = [i for i in negatives if fold_of[i] != fold]
    random.Random(seed + fold).shuffle(fold_neg)
    chosen = ([(i, "gray") for i in fold_pos]
              + [(i, "inferno") for i in fold_pos]
              + [(i, "gray") for i in fold_neg[:len(fold_pos)]])
    return chosen, {
        "positives": len(fold_pos),
        "negatives": min(len(fold_neg), len(fold_pos)),
        "held_images": sum(1 for v in fold_of.values() if v == fold),
    }


def main() -> None:
    """Writes the shared view pool, five fold datasets and the protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20261023)
    options = parser.parse_args()
    if options.output.exists():
        raise SystemExit(f"refusing to overwrite {options.output}")
    train_ids, fold_of = scene_folds()
    views, stats = official_views(train_ids)
    positives = [i for i in train_ids if views[i][1]]
    negatives = [
        i for i in train_ids
        if not views[i][1]
        and "hotspot" not in repr(read(OFFICIAL / "label" / f"{i}.json")[
            "shapes"])
    ]
    pool = options.output / "official_views"
    write_pool(pool, views)
    base_manifest = read(BASE / "manifest.json")
    summary: dict[str, Any] = {"fold_of": fold_of, "stats": stats,
                               "folds": {}}
    for fold in range(FOLDS):
        chosen, counts = fold_choice(
            fold, options.seed, (positives, negatives, fold_of),
        )
        counts["train_views"] = write_fold(
            options.output / f"fold{fold}", pool, chosen, base_manifest,
        )
        summary["folds"][fold] = {
            key: counts[key]
            for key in ("positives", "negatives", "train_views",
                        "held_images")
        }
    (options.output / "protocol.json").write_text(
        json.dumps(summary, indent=1),
        encoding="utf-8",
    )
    print(json.dumps({"stats": stats, "folds": summary["folds"],
                      "positive_images": len(positives)}))


if __name__ == "__main__":
    main()
