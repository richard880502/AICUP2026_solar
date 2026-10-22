"""Builds scene-partitioned panel crops before testing frozen detectors.

Example:
    python -m scripts.pipeline.prepare_panel_crop_probe --help

Source scenes shrink before rectification, so the crop retains information
loss from distance. Targets project the original observable heat mask into
the fixed panel frame; they do not become normal when downsampling blurs heat.
Normal crops use the same selected panel as their paired positive example.
"""

import argparse
import hashlib
import pathlib
from typing import Any

import cv2
import numpy as np
import PIL.Image

from pvdefect import cli
from scripts.analysis import hotspot_improvement_common
from scripts.analysis import synthetic_panel_stress
from scripts.pipeline import prepare_manual_local_hotspots


CROP_SIZE = (224, 448)
INNER_BOUNDS = (28.0, 56.0, 195.0, 391.0)
SCALES = (1.0, 0.75, 0.5)


def panel_quad(points: np.ndarray) -> np.ndarray:
    """Requires a convex quad and maps its shorter edge to crop width."""
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Panel crop requires four finite vertices")
    ordered = synthetic_panel_stress.ordered_vertices(points).astype(np.float32)
    if not cv2.isContourConvex(ordered) or abs(cv2.contourArea(ordered)) < 1:
        raise ValueError("Panel crop requires a nondegenerate convex quad")
    if np.linalg.norm(ordered[1] - ordered[0]) > np.linalg.norm(
        ordered[2] - ordered[1],
    ):
        ordered = np.roll(ordered, -1, axis=0)
    return ordered


def perspective(points: np.ndarray) -> np.ndarray:
    """Keeps one eighth of the crop canvas as context on each side."""
    left, top, right, bottom = INNER_BOUNDS
    destination = np.array([
        [left, top],
        [right, top],
        [right, bottom],
        [left, bottom],
    ], dtype=np.float32)
    return cv2.getPerspectiveTransform(points.astype(np.float32), destination)


def polygon_quad(points: np.ndarray) -> np.ndarray:
    """Uses a convex quad or a minimum-area rectangle for other contours."""
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Crop polygon needs at least three 2D vertices")
    if not np.isfinite(points).all():
        raise ValueError("Crop polygon vertices must be finite")
    if points.shape == (4, 2):
        try:
            return panel_quad(points)
        except ValueError:
            pass
    rectangle = cv2.minAreaRect(points.astype(np.float32))
    return panel_quad(cv2.boxPoints(rectangle))


def scaled_pixels(pixels: np.ndarray, factor: float) -> tuple[Any, Any, Any]:
    """Matches the original full-scene resize/paste before cropping."""
    if factor not in SCALES:
        raise ValueError(f"Unsupported source scale {factor!r}")
    image = PIL.Image.fromarray(pixels)
    size = (max(1, round(image.width * factor)),
            max(1, round(image.height * factor)))
    offset = ((image.width - size[0]) // 2,
              (image.height - size[1]) // 2)
    canvas = PIL.Image.new("RGB", image.size)
    canvas.paste(image.resize(size, PIL.Image.Resampling.BILINEAR), offset)
    ratio = np.array(size) / [image.width, image.height]
    return np.asarray(canvas), ratio, np.array(offset)


def crop_view(
    pixels: np.ndarray,
    points: np.ndarray,
    factor: float,
) -> np.ndarray:
    """Restores panel size after source-image resolution has been reduced."""
    scaled, ratio, offset = scaled_pixels(pixels, factor)
    matrix = perspective(points * ratio + offset)
    return cv2.warpPerspective(
        scaled,
        matrix,
        CROP_SIZE,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def selected_quad(name: str, truth: dict[str, Any]) -> np.ndarray:
    """Uses the altered source panel, including for paired normal controls."""
    context = truth[name]
    if context["target"] is None:
        index = int(name.split("_")[1])
        paired = name.replace(f"_{index:04d}_", f"_{index - 144:04d}_")
        positive = truth[paired]
        if positive["sample"].sample_id != context["sample"].sample_id:
            raise ValueError("Normal and positive source backgrounds differ")
        target = positive["target"]
    else:
        target = context["target"]
    if target is None:
        raise ValueError("Selected crop panel is missing")
    return panel_quad(context["sample"].shapes[target].points)


def source_data(record: Any) -> tuple[np.ndarray, np.ndarray]:
    """Pins original pixels and observable masks before rectifying anything."""
    with PIL.Image.open(record["image_path"]) as opened:
        pixels = np.asarray(opened.convert("RGB"))
    if hashlib.sha256(pixels.tobytes()).hexdigest() != record["pixel_sha256"]:
        raise ValueError("Source image pixels differ from generation protocol")
    with PIL.Image.open(record["mask_path"]) as opened:
        mask = (np.asarray(opened.convert("L")) > 0).astype(np.uint8)
    if mask.shape != pixels.shape[:2]:
        raise ValueError("Source image and heat mask dimensions differ")
    return pixels, mask


def save_record(record: Any, quad: Any, destination: pathlib.Path) -> list[Any]:
    """Saves three scale views with a fixed original-support target."""
    pixels, mask = source_data(record)
    projected = cv2.warpPerspective(
        mask,
        perspective(quad),
        CROP_SIZE,
        flags=cv2.INTER_NEAREST,
    ) > 0
    if bool(projected.any()) != (record["kind"] != "normal"):
        raise ValueError("Projected heat support and source label differ")
    stem = pathlib.Path(record["image_path"]).stem
    results = []
    for factor in SCALES:
        cropped = crop_view(pixels, quad, factor)
        path = destination / f"{stem}_s{int(factor * 100):03d}.png"
        label = path.with_suffix(".txt")
        PIL.Image.fromarray(cropped).save(path)
        label.write_text(
            prepare_manual_local_hotspots.mask_label(projected),
            encoding="utf-8",
        )
        results.append({
            "image_path": str(path.resolve()),
            "label_path": str(label.resolve()),
            "identity_path": str(path.resolve()),
            "pixel_sha256": hashlib.sha256(cropped.tobytes()).hexdigest(),
            "source_image_path": record["image_path"],
            "source_pixel_sha256": record["pixel_sha256"],
            "background_id": record["background_id"],
            "scene_group": record["scene_group"],
            "source": record["source"],
            "kind": record["kind"],
            "placement": record.get("placement"),
            "source_scale": factor,
            "source_quad": quad.tolist(),
        })
    return results


def main() -> None:
    """Writes all paired scenes without selecting crops using predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--protocol", "--output"))
    parser.add_argument(
        "--partition", choices=("fit", "calibration"), required=True,
    )
    options = parser.parse_args()
    original = hotspot_improvement_common.read(options.protocol)
    truth = synthetic_panel_stress.contexts(options.protocol, options.partition)
    options.output.mkdir(parents=True, exist_ok=False)
    images = options.output / "images"
    images.mkdir()
    records = []
    for record in original["records"]["diverse"]:
        name = pathlib.Path(record["image_path"]).name
        records.extend(save_record(record, selected_quad(name, truth), images))
    hotspot_improvement_common.write(options.output / "protocol.json", {
        "partition": options.partition,
        "records": records,
        "source_protocol_sha256": hotspot_improvement_common.digest(
            options.protocol,
        ),
        "source_sha256": hotspot_improvement_common.digest(
            pathlib.Path(__file__),
        ),
        "crop_size": CROP_SIZE,
        "inner_bounds": INNER_BOUNDS,
        "scales": SCALES,
        "target_policy": "original observable mask projected into crop frame",
        "geometry_source": "source GT quad; selected independently of detector",
        "test_used": False,
    })
    print("PANEL_CROP_DATA_COMPLETE", len(records), flush=True)


if __name__ == "__main__":
    main()
