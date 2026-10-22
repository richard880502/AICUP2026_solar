"""Exports AnyThermal detections as normalized YOLO boxes with confidence.

Example:
    python -m scripts.pipeline.infer_anythermal_detector --weights PATH \
        --source data/raw/9_30_test_set/test/IR/image --output OUTPUT

Checkpoint training arguments determine the detector input resolution.
Only inference outputs are created; competition panel mapping is separate.
"""

import argparse
import json
import pathlib
from typing import Any

import numpy as np
import PIL.Image
import torch

from pvdefect.inference import thermal_foreground
from pvdefect.inference import thermal_tiles
from scripts.pipeline import train_anythermal_detector


def load_model(arguments: argparse.Namespace) -> tuple[Any, dict[str, float]]:
    """Restores the trained detector and its recorded image sizes."""
    model, metrics = train_anythermal_detector.load_detector(
        pathlib.Path(arguments.weights),
        arguments.device,
        legacy_pool=arguments.legacy_pool,
    )
    model.roi_heads.score_thresh = arguments.confidence
    if getattr(arguments, "foreground", False):
        model = thermal_foreground.ForegroundDetector(model).eval()
    if getattr(arguments, "tiles", False):
        model = thermal_tiles.TiledDetector(model).eval()
    return model, metrics


def image_tensor(path: pathlib.Path) -> torch.Tensor:
    """Matches the detector dataset's RGB loading and thumbnail step."""
    with PIL.Image.open(path) as opened:
        image = opened.convert("RGB")
        image.thumbnail((640, 640), PIL.Image.Resampling.BILINEAR)
        pixels = np.array(image)
    return torch.from_numpy(pixels).permute(
        2,
        0,
        1,
    ).float() / 255


def serialize_boxes(output: Any, image: torch.Tensor) -> str:
    """Converts pixel boxes to class-zero YOLO lines with confidence."""
    height, width = image.shape[-2:]
    lines = []
    for box, score in zip(output["boxes"].cpu(), output["scores"].cpu()):
        left, top, right, bottom = box.tolist()
        center_x = (left + right) / (2 * width)
        center_y = (top + bottom) / (2 * height)
        box_width = (right - left) / width
        box_height = (bottom - top) / height
        lines.append(
            f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} "
            f"{box_height:.8f} {float(score):.8f}",
        )
    return "\n".join(lines) + ("\n" if lines else "")


def predict(arguments: argparse.Namespace) -> None:
    """Writes one label file for every image, including empty detections."""
    torch.set_num_threads(3)
    destination = pathlib.Path(arguments.output)
    destination.mkdir(parents=True, exist_ok=False)
    labels = destination / "labels"
    labels.mkdir()
    model, metrics = load_model(arguments)
    counts = {}
    with torch.no_grad():
        for path in sorted(pathlib.Path(arguments.source).iterdir()):
            if path.suffix.lower() not in (
                ".jpg",
                ".jpeg",
                ".png",
            ):
                continue
            image = image_tensor(path)
            output = model([image.to(arguments.device)])[0]
            (labels / f"{path.stem}.txt").write_text(
                serialize_boxes(output, image),
                encoding="utf-8",
            )
            counts[path.name] = len(output["scores"])
            if len(counts) % 50 == 0:
                print(f"Predicted {len(counts)} images", flush=True)
    if not counts:
        raise ValueError("Source directory contains no supported images")
    report = {
        "arguments": vars(arguments),
        "checkpoint_metrics": metrics,
        "counts": counts,
    }
    (destination / "manifest.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(f"INFERENCE_DONE images={len(counts)}", flush=True)


def main() -> None:
    """Parses paths and exports detector predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--legacy-pool", action="store_true")
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.01,
    )
    arguments = parser.parse_args()
    if not 0 <= arguments.confidence <= 1:
        raise ValueError("Confidence must be between zero and one")
    predict(arguments)


if __name__ == "__main__":
    main()
