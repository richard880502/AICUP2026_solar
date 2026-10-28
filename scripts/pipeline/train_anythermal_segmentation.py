"""Trains a frozen AnyThermal spatial segmentation head on official IR.

Example:
    python -m scripts.pipeline.train_anythermal_segmentation --output RUN

Classes are background, normal panel and whole abnormal panel. Cached frozen
features retain spatial layout. Patch targets are pixel-area distributions;
conflicting annotations are ignored. Validation scenes never enter training.
"""

import argparse
import hashlib
import json
import pathlib
import random
from typing import Any

import numpy as np
import PIL.Image
import PIL.ImageDraw
import torch
import torch.nn.functional
from transformers.models.dinov2 import modeling_dinov2

from scripts.analysis import hotspot_improvement_common


def arguments() -> argparse.Namespace:
    """Parses reproducible training options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        required=True,
    )
    parser.add_argument(
        "--size",
        type=int,
        default=896,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--head",
        choices=("linear", "conv128"),
        default="conv128",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261020,
    )
    return parser.parse_args()


def read_json(path: pathlib.Path) -> Any:
    """Loads a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def render_label(
    annotation: dict[str, Any],
    label: str,
    resized: tuple[int, int],
) -> torch.Tensor:
    """Rasterizes a class using the exact image resize coordinates."""
    mask = PIL.Image.new("L", resized)
    drawing = PIL.ImageDraw.Draw(mask)
    for shape in annotation["shapes"]:
        if shape["label"] != label:
            continue
        points = []
        for point in shape["points"]:
            points.append((
                point[0] * resized[0] / annotation["imageWidth"],
                point[1] * resized[1] / annotation["imageHeight"],
            ))
        drawing.polygon(points, fill=1)
    return torch.from_numpy(np.array(mask)).bool()


def area_targets(
    annotation: dict[str, Any],
    resized: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserves small polygons as class-area fractions on the patch grid."""
    normal = render_label(annotation, "solar_panel", resized)
    abnormal = render_label(annotation, "hotspot", resized)
    valid = ~(normal & abnormal)
    classes = torch.stack((
        (~normal & ~abnormal) & valid,
        normal & valid,
        abnormal & valid,
    )).float()
    fractions = torch.nn.functional.avg_pool2d(classes, 14)
    coverage = fractions.sum(dim=0)
    return fractions / coverage.clamp(min=1e-8), coverage


def prepare_pixels(
    row: dict[str, Any],
    size: int,
    processor: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Creates normalized pixels and area targets, ignoring label conflicts."""
    annotation = read_json(pathlib.Path(row["label_path"]))
    with PIL.Image.open(row["image_path"]) as opened:
        width, height = opened.size
        scale = size / max(width, height)
        resized = (
            max(14, round(width * scale / 14) * 14),
            max(14, round(height * scale / 14) * 14),
        )
        image = opened.convert("RGB").resize(
            resized,
            PIL.Image.Resampling.BILINEAR,
        )
        pixels = torch.from_numpy(np.array(image)).permute(
            2,
            0,
            1,
        ).float()
    targets, coverage = area_targets(annotation, resized)
    mean = torch.tensor(processor["image_mean"])[:, None, None]
    deviation = torch.tensor(processor["image_std"])[:, None, None]
    return (pixels / 255 - mean) / deviation, targets, coverage


def cache_sample(
    row: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Caches frozen encoder features with input and annotation identity."""
    image_digest = hashlib.sha256(
        pathlib.Path(row["image_path"]).read_bytes(),
    ).hexdigest()
    identity = json.dumps((
        row["label_sha256"],
        image_digest,
        context["backbone_sha256"],
        context["size"],
        context["processor"],
    ), sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    path = context["cache"] / f"{row['id']}_{digest}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    pixels, targets, coverage = prepare_pixels(
        row,
        context["size"],
        context["processor"],
    )
    with torch.inference_mode():
        tokens = context["encoder"](
            pixel_values=pixels[None].to(
                device=context["device"],
                dtype=torch.float16,
            ),
        ).last_hidden_state[:, 1:]
        features = tokens.transpose(1, 2).reshape(
            768,
            pixels.shape[1] // 14,
            pixels.shape[2] // 14,
        )
    sample = {
        "features": features.cpu().contiguous(),
        "targets": targets,
        "coverage": coverage,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(sample, temporary)
    temporary.replace(path)
    return sample


def build_head(name: str) -> torch.nn.Module:
    """Builds a linear or official-style spatial convolutional head."""
    if name == "linear":
        return torch.nn.Conv2d(
            768,
            3,
            kernel_size=1,
        )
    return hotspot_improvement_common.build_model(3)


def sample_step(
    head: torch.nn.Module,
    sample: dict[str, torch.Tensor],
    context: dict[str, Any],
    optimizer: Any,
) -> tuple[float, torch.Tensor]:
    """Updates one image or evaluates it without gradients."""
    features = sample["features"].float().to(context["device"])[None]
    targets = sample["targets"].to(context["device"])
    coverage = sample["coverage"].to(context["device"])
    weights = torch.tensor((0.2, 1.0, 5.0), device=context["device"])
    with torch.set_grad_enabled(optimizer is not None):
        logits = head(features)[0]
        weighted = targets * weights[:, None, None]
        loss = -(weighted * logits.log_softmax(dim=0)).sum(dim=0)
        loss = (loss * coverage).sum() / (
            weighted.sum(dim=0) * coverage
        ).sum().clamp(min=1e-8)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite segmentation loss")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    valid = coverage > 0.5
    encoded = targets.argmax(dim=0)[valid] * 3 + logits.argmax(dim=0)[valid]
    counts = torch.bincount(encoded, minlength=9).reshape(3, 3).cpu()
    return loss.item(), counts


def run_epoch(
    head: torch.nn.Module,
    rows: list[dict[str, Any]],
    context: dict[str, Any],
    optimizer: Any,
) -> dict[str, Any]:
    """Runs one pass and reports patch-area loss and hard-majority IoU."""
    training = optimizer is not None
    head.train(training)
    order = list(rows)
    if training:
        random.shuffle(order)
    losses = []
    confusion = torch.zeros((3, 3), dtype=torch.float64)
    for number, row in enumerate(order, 1):
        loss, counts = sample_step(
            head,
            cache_sample(row, context),
            context,
            optimizer,
        )
        losses.append(loss)
        confusion += counts
        if number % 100 == 0 or number == len(order):
            print(f"training={training} {number}/{len(order)}", flush=True)
    intersection = confusion.diag()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - intersection
    return {
        "mean_image_loss": float(np.mean(losses)),
        "patch_confusion": confusion.tolist(),
        "patch_iou": (intersection / union.clamp(min=1)).tolist(),
        "images": len(rows),
    }


def make_context(options: argparse.Namespace) -> dict[str, Any]:
    """Loads the frozen encoder and identifies its reusable feature cache."""
    checkpoint = pathlib.Path("data/external/anythermal")
    encoder = modeling_dinov2.Dinov2Model.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval().requires_grad_(False).to(
        device=options.device,
        dtype=torch.float16,
    )
    context = {
        "encoder": encoder,
        "device": options.device,
        "size": options.size,
        "processor": read_json(checkpoint / "preprocessor_config.json"),
        "backbone_sha256": hashlib.sha256(
            (checkpoint / "model.safetensors").read_bytes(),
        ).hexdigest(),
        "cache": pathlib.Path(
            "outputs/experiments/anythermal_segmentation_20261020",
        ) / f"frozen_features_{options.size}",
    }
    context["cache"].mkdir(exist_ok=True)
    return context


def main() -> None:
    """Trains only on training scenes and saves validation checkpoints."""
    options = arguments()
    if options.size < 14 or options.epochs < 1 or options.limit < 0:
        raise ValueError(
            "Size/epochs must be positive; limit must be nonnegative",
        )
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    torch.set_num_threads(2)
    options.output.mkdir(parents=True, exist_ok=True)
    root = pathlib.Path("outputs/experiments/anythermal_segmentation_20261020")
    rows = read_json(root / "official_manifest.json")
    training = [row for row in rows if row["split"] == "training"]
    validation = [row for row in rows if row["split"] == "validation"]
    if {row["scene_group"] for row in training} & {
        row["scene_group"] for row in validation
    }:
        raise ValueError("Training and validation scenes overlap")
    if options.limit:
        training = training[:options.limit]
        validation = validation[:options.limit]
    configuration = vars(options).copy()
    configuration.update(
        output=str(options.output),
        training_images=len(training),
        validation_images=len(validation),
        class_weights=[0.2, 1.0, 5.0],
        selection="minimum held-scene mean patch-area loss",
        scope="official-only frozen encoder; no external auxiliary",
    )
    (options.output / "args.json").write_text(
        json.dumps(configuration, indent=2),
    )
    context = make_context(options)
    head = build_head(options.head).to(options.device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=1e-4,
        weight_decay=0.01,
    )
    best = float("inf")
    for epoch in range(1, options.epochs + 1):
        report: dict[str, Any] = {
            "epoch": epoch,
            "training": run_epoch(
                head,
                training,
                context,
                optimizer,
            ),
            "validation": run_epoch(
                head,
                validation,
                context,
                None,
            ),
        }
        with (options.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(report) + "\n")
        state = {
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "report": report,
            "configuration": configuration,
            "backbone_sha256": context["backbone_sha256"],
        }
        torch.save(state, options.output / "last.pt")
        score = report["validation"]["mean_image_loss"]
        if score < best:
            best = score
            torch.save(state, options.output / "best.pt")
        print(json.dumps(report), flush=True)
    (options.output / "complete.json").write_text(json.dumps({"epochs": epoch}))


if __name__ == "__main__":
    main()
