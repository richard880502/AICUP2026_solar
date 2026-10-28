"""Trains a box detector with an AnyThermal backbone on hotspot-only data.

Usage:
    python scripts/pipeline/train_anythermal_detector.py --help

Uses genuine training boxes, never test judgments. Only the final two encoder
blocks are fine-tuned; the neck and Faster R-CNN heads learn from scratch.
Validation AP50 selects a checkpoint, without claiming independent-site AP.
"""

import argparse
import collections
import json
import operator
import pathlib
import random
from typing import Any

import numpy as np
import PIL.Image
import torch
import torch.utils.data
import torchvision.models.detection
import torchvision.models.detection.anchor_utils
import torchvision.ops
from transformers.models.dinov2 import modeling_dinov2

from pvdefect.models import batch_resolution


class ThermalBackbone(torch.nn.Module):
    """Adapts local AnyThermal patch tokens to a detector feature map.

    Attributes:
        encoder: Pretrained thermal DINOv2 encoder.
        neck: Trainable projection to detector channels.
        out_channels: Feature dimension required by Faster R-CNN.
    """

    def __init__(self, checkpoint: pathlib.Path) -> None:
        super().__init__()
        self.encoder = modeling_dinov2.Dinov2Model.from_pretrained(
            str(checkpoint),
            local_files_only=True,
        )
        self.unfreeze_tail()
        self.out_channels = 256
        self.neck = torch.nn.Conv2d(
            768,
            self.out_channels,
            kernel_size=1,
        )

    def unfreeze_tail(self) -> None:
        """Freezes early features and enables the final two encoder blocks."""
        self.encoder.requires_grad_(False)
        for block in self.encoder.encoder.layer[-2:]:
            block.requires_grad_(True)
        self.encoder.layernorm.requires_grad_(True)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns spatial features for images padded to multiples of 14."""
        tokens = self.encoder(pixel_values=images).last_hidden_state[:, 1:]
        features = tokens.transpose(1, 2).reshape(
            images.shape[0],
            768,
            images.shape[2] // 14,
            images.shape[3] // 14,
        )
        return {"0": self.neck(features)}


def read_boxes(path: pathlib.Path, size: tuple[int, int]) -> torch.Tensor:
    """Loads normalized hotspot boxes into resized image coordinates."""
    boxes = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"Invalid hotspot label in {str(path)!r}")
        center_x, center_y, width, height = map(float, fields[1:])
        if not all(0 <= value <= 1 for value in (center_x, center_y)):
            raise ValueError(f"Invalid box center in {str(path)!r}")
        if not 0 < width <= 1 or not 0 < height <= 1:
            raise ValueError(f"Invalid box size in {str(path)!r}")
        box = [
            max(0.0, center_x - width / 2) * size[0],
            max(0.0, center_y - height / 2) * size[1],
            min(1.0, center_x + width / 2) * size[0],
            min(1.0, center_y + height / 2) * size[1],
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Empty clipped box in {str(path)!r}")
        boxes.append(box)
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


class HotspotImages(torch.utils.data.Dataset):
    """Caches resized images and box targets from an audited YOLO dataset.

    Attributes:
        samples: Cached RGB arrays, normalized labels, and source names.
        training: Whether random geometric flips are enabled.
    """

    def __init__(
        self,
        root: pathlib.Path,
        split: str,
        limit: int = 0,
    ) -> None:
        self.training = split == "train"
        self.samples: list[tuple[np.ndarray, torch.Tensor, str]] = []
        manifest = json.loads((root / "manifest.json").read_text())
        for index, row in enumerate(manifest[split]):
            if limit and index >= limit:
                break
            # The official all-train recipe overlaps its old validation.
            if not self.training and row["source"] == "v6a":
                continue
            image_path = root / split / "images" / row["output"]
            label_path = (
                root / split / "labels" / row["output"]
            ).with_suffix(".txt")
            with PIL.Image.open(image_path) as opened:
                image = opened.convert("RGB")
                image.thumbnail((640, 640), PIL.Image.Resampling.BILINEAR)
                pixels = np.array(image)
            target = read_boxes(label_path, (pixels.shape[1], pixels.shape[0]))
            self.samples.append(
                (
                    pixels,
                    target,
                    row["source"],
                ),
            )
        if not self.samples:
            raise ValueError(f"Empty dataset split {split!r}")
        print(f"RAM cache {split}: {len(self.samples)} images", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, Any, str]:
        pixels, original_boxes, source = self.samples[index]
        boxes = original_boxes.clone()
        image = torch.from_numpy(pixels.copy()).permute(
            2,
            0,
            1,
        ).float()
        image = image / 255
        if self.training and random.random() < 0.5:
            image = image.flip(2)
            boxes[:, [0, 2]] = image.shape[2] - boxes[:, [2, 0]]
        if self.training and random.random() < 0.5:
            image = image.flip(1)
            boxes[:, [1, 3]] = image.shape[1] - boxes[:, [3, 1]]
        target = {
            "boxes": boxes,
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return (
            image,
            target,
            source,
        )


def collate(batch: list[Any]) -> tuple[Any, ...]:
    """Keeps variable numbers of boxes separate for each image."""
    return tuple(zip(*batch))


class ThermalRoIAlign(torchvision.ops.MultiScaleRoIAlign):
    """Pools stride-14 features without rounding their spatial scale.

    Attributes:
        aligned: Whether sampling accounts for the patch-center offset.
    """

    def __init__(self, aligned: bool = False) -> None:
        super().__init__(
            featmap_names=["0"],
            output_size=7,
            sampling_ratio=2,
        )
        self.aligned = aligned

    def extra_repr(self) -> str:
        """Includes the fixed sampling scale in module diagnostics."""
        return f"spatial_scale=1/14, aligned={self.aligned}"

    def forward(
        self,
        features: dict[str, torch.Tensor],
        boxes: list[torch.Tensor],
        image_shapes: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Samples boxes in image coordinates on the patch-14 grid."""
        if len(boxes) != len(image_shapes):
            raise ValueError("Box lists and image shapes must match")
        return torchvision.ops.roi_align(
            features["0"],
            boxes,
            output_size=self.output_size,
            spatial_scale=1 / 14,
            sampling_ratio=self.sampling_ratio,
            aligned=self.aligned,
        )


class ThermalContextRoIAlign(ThermalRoIAlign):
    """Pools small boxes with a fixed minimum square of image context."""

    def __init__(self, context_pixels: int, aligned: bool = False) -> None:
        if context_pixels < 1:
            raise ValueError("Context window must be a positive pixel count")
        super().__init__(aligned=aligned)
        self.context_pixels = context_pixels

    def forward(
        self,
        features: dict[str, torch.Tensor],
        boxes: list[torch.Tensor],
        image_shapes: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Adds image context while retaining original boxes for regression."""
        if len(boxes) != len(image_shapes):
            raise ValueError("Box lists and image shapes must match")
        context_boxes = []
        for image_boxes, image_shape in zip(boxes, image_shapes):
            if image_boxes.numel() == 0:
                context_boxes.append(image_boxes)
                continue
            centers = (image_boxes[:, :2] + image_boxes[:, 2:]) / 2
            sizes = (image_boxes[:, 2:] - image_boxes[:, :2]).clamp(
                min=self.context_pixels,
            )
            corners = torch.cat((centers - sizes / 2, centers + sizes / 2), 1)
            corners[:, [0, 2]] = corners[:, [0, 2]].clamp(
                min=0,
                max=image_shape[1],
            )
            corners[:, [1, 3]] = corners[:, [1, 3]].clamp(
                min=0,
                max=image_shape[0],
            )
            context_boxes.append(corners)
        return super().forward(features, context_boxes, image_shapes)


def make_model(
    checkpoint: pathlib.Path,
    min_size: int = 448,
    max_size: int = 640,
    roi_aligned: bool = False,
    roi_context_pixels: int = 0,
) -> Any:
    """Creates a single-class detector with thermal normalization."""
    anchors = torchvision.models.detection.anchor_utils.AnchorGenerator(
        sizes=(
            (
                8,
                16,
                32,
                64,
                128,
                256,
            ),
        ),
        aspect_ratios=(
            (
                0.5,
                1.0,
                2.0,
            ),
        ),
    )
    pooling = (
        ThermalRoIAlign(aligned=roi_aligned)
        if roi_context_pixels == 0 else ThermalContextRoIAlign(
            roi_context_pixels,
            aligned=roi_aligned,
        )
    )
    return torchvision.models.detection.FasterRCNN(
        ThermalBackbone(checkpoint),
        num_classes=2,
        min_size=min_size,
        max_size=max_size,
        size_divisible=14,
        image_mean=[
            0.48145466,
            0.4578275,
            0.40821073,
        ],
        image_std=[
            0.26862954,
            0.26130258,
            0.27577711,
        ],
        rpn_anchor_generator=anchors,
        box_roi_pool=pooling,
        box_score_thresh=0.01,
        box_detections_per_img=300,
    )


def load_detector(
    weights: pathlib.Path,
    device: str,
    legacy_pool: bool = False,
) -> tuple[Any, dict[str, float]]:
    """Restores a detector using its saved geometry and normalization."""
    configuration = json.loads(
        (weights.parent / "args.json").read_text(encoding="utf-8"),
    )
    model = make_model(
        pathlib.Path(configuration["checkpoint"]),
        min_size=configuration.get("min_size", 448),
        max_size=configuration.get("max_size", 640),
        roi_aligned=configuration.get("roi_aligned", False),
        roi_context_pixels=configuration.get("roi_context_pixels", 0),
    ).to(device)
    checkpoint = torch.load(
        weights,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model"])
    if legacy_pool:
        model.roi_heads.box_roi_pool = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["0"],
            output_size=7,
            sampling_ratio=2,
        )
    return model.eval(), checkpoint["metrics"]


def make_validation_loader(root: pathlib.Path, batch: int = 8) -> Any:
    """Creates the non-augmented external-validation loader."""
    dataset = HotspotImages(root, "valid")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch,
        collate_fn=collate,
    )


def average_precision(hits: list[tuple[float, int]], positives: int) -> float:
    """Calculates 101-point interpolated AP from unique box matches."""
    if positives == 0:
        raise ValueError("AP requires positive ground-truth boxes")
    ranked = sorted(
        hits,
        key=operator.itemgetter(0),
        reverse=True,
    )
    true_positives = np.cumsum([hit for _, hit in ranked])
    recall = true_positives / positives
    precision = true_positives / np.arange(1, len(ranked) + 1)
    values = []
    for threshold in np.linspace(
        0,
        1,
        101,
    ):
        selected = precision[recall >= threshold]
        values.append(float(selected.max()) if len(selected) else 0.0)
    return sum(values) / 101


def match_boxes(output: Any, target: Any) -> list[tuple[float, int]]:
    """Matches confidence-ordered detections to unused truth boxes at IoU .5."""
    overlaps = torchvision.ops.box_iou(
        output["boxes"].cpu(),
        target["boxes"],
    )
    matched: set[int] = set()
    hits = []
    for score, overlap in zip(output["scores"], overlaps):
        available = overlap.clone()
        for index in matched:
            available[index] = -1
        hit = 0
        if len(available) and float(available.max()) >= 0.5:
            matched.add(int(available.argmax()))
            hit = 1
        hits.append((float(score), hit))
    return hits


def evaluate(
    model: Any,
    loader: Any,
    device: str,
) -> dict[str, float]:
    """Reports per-source AP50 and their unweighted average."""
    model.eval()
    hits: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
    positives: dict[str, int] = collections.defaultdict(int)
    with torch.no_grad():
        for images, targets, sources in loader:
            outputs = model([image.to(device) for image in images])
            for output, target, source in zip(
                outputs,
                targets,
                sources,
            ):
                positives[source] += len(target["boxes"])
                hits[source].extend(match_boxes(output, target))
    report = {}
    for source, count in positives.items():
        report[source] = average_precision(hits[source], count)
    report["macro_ap50"] = sum(report.values()) / len(report)
    return report


def make_optimizer(
    model: Any,
    learning_rate_scale: float = 1.0,
) -> torch.optim.AdamW:
    """Uses a lower learning rate for pretrained encoder parameters."""
    if learning_rate_scale <= 0:
        raise ValueError("Learning rate scale must be positive")
    encoder = []
    heads = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if name.startswith("backbone.encoder"):
                encoder.append(parameter)
            else:
                heads.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": encoder, "lr": 0.00001 * learning_rate_scale},
            {"params": heads, "lr": 0.0001 * learning_rate_scale},
        ],
        weight_decay=0.0001,
    )


def train_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    arguments: argparse.Namespace,
    resolution_generator: torch.Generator | None = None,
) -> float:
    """Runs supervised optimization, optionally stopping after smoke steps."""
    model.train()
    total = 0.0
    if resolution_generator is not None:
        arguments.resolution_counts = {}
    for step, (images, targets, _) in enumerate(loader):
        images = [image.to(arguments.device) for image in images]
        device_targets = []
        for row in targets:
            device_targets.append(
                {key: value.to(arguments.device) for key, value in row.items()},
            )
        optimizer.zero_grad(set_to_none=True)
        losses, selected_size = batch_resolution.training_forward(
            model,
            images,
            device_targets,
            resolution_generator,
        )
        if selected_size is not None:
            arguments.resolution_counts[selected_size] = (
                arguments.resolution_counts.get(selected_size, 0) + 1
            )
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite supervised training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += float(loss.detach())
        if step % 100 == 0:
            print(
                "step",
                step,
                "loss",
                float(loss.detach()),
                flush=True,
            )
        if arguments.smoke_steps and step + 1 >= arguments.smoke_steps:
            return total / (step + 1)
    return total / len(loader)


def initialize_from_weights(
    model: Any,
    loader: Any,
    arguments: argparse.Namespace,
    destination: pathlib.Path,
) -> None:
    """Loads a detector and records its initial validation scores."""
    if not arguments.initial_weights:
        return
    saved = torch.load(
        arguments.initial_weights,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(saved["model"], strict=True)
    del saved
    report = evaluate(
        model,
        loader,
        arguments.device,
    )
    (destination / "initial_metrics.json").write_text(
        json.dumps(report, indent=2),
    )
    print(
        "INITIAL_EVALUATION",
        json.dumps(report),
        flush=True,
    )


def train(arguments: argparse.Namespace) -> None:
    """Fine-tunes the thermal detector and saves evaluated checkpoints."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(3)
    destination = pathlib.Path(arguments.output)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "args.json").write_text(
        json.dumps(vars(arguments), indent=2),
    )
    root = pathlib.Path(arguments.data)
    training = HotspotImages(root, "train")
    loader = torch.utils.data.DataLoader(
        training,
        batch_size=arguments.batch,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )
    validation_loader = make_validation_loader(root, arguments.batch)
    model = make_model(
        pathlib.Path(arguments.checkpoint),
        min_size=arguments.min_size,
        max_size=arguments.max_size,
        roi_aligned=arguments.roi_aligned,
    ).to(arguments.device)
    initialize_from_weights(
        model,
        validation_loader,
        arguments,
        destination,
    )
    optimizer = make_optimizer(model, arguments.learning_rate_scale)
    best = -1.0
    for epoch in range(arguments.epochs):
        loss = train_epoch(
            model,
            loader,
            optimizer,
            arguments,
        )
        if arguments.smoke_steps:
            print("TRAINING_SMOKE_PASS", flush=True)
            return
        report = evaluate(
            model,
            validation_loader,
            arguments.device,
        )
        report.update(epoch=epoch + 1, training_loss=loss)
        with (destination / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(report) + "\n")
        checkpoint = {"model": model.state_dict(), "metrics": report}
        torch.save(checkpoint, destination / "last.pt")
        if report["macro_ap50"] > best:
            best = report["macro_ap50"]
            torch.save(checkpoint, destination / "best.pt")
        print(json.dumps(report), flush=True)


def main() -> None:
    """Parses paths and launches supervised training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="data/external/anythermal")
    parser.add_argument("--initial-weights")
    parser.add_argument("--learning-rate-scale", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--min-size",
        type=int,
        default=448,
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=640,
    )
    parser.add_argument("--roi-aligned", action="store_true")
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
    )
    arguments = parser.parse_args()
    if arguments.epochs < 1 or arguments.batch < 1:
        raise ValueError("Epochs and batch must be positive")
    if arguments.learning_rate_scale <= 0:
        raise ValueError("Learning rate scale must be positive")
    if not 0 < arguments.min_size <= arguments.max_size:
        raise ValueError("Image sizes must satisfy 0 < min_size <= max_size")
    train(arguments)


if __name__ == "__main__":
    main()
