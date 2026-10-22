"""Continues old local weights with a frozen encoder and controlled data.

Usage:
    python -m scripts.pipeline.train_manual_local_hotspots --data DATA \
        --output ARM/detector

Both arms reset AdamW, use768 views per epoch, identical seeds and a frozen
encoder. Only the augmented arm substitutes384 views with masked synthesis.
"""

import argparse
import hashlib
import json
import pathlib
import random
import time
from typing import Any

import numpy as np
import torch
import torch.utils.data

from scripts.pipeline import train_anythermal_detector
from scripts.pipeline import scale_hotspot_training


PARENT = pathlib.Path(
    "outputs/checkpoints/anythermal_solar_csd_local_roi14_b8/best.pt",
)


def write(path: pathlib.Path, value: Any) -> None:
    """Writes exact runtime measurements and provenance."""
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def encoder_digest(model: Any) -> str:
    """Hashes actual encoder parameters to prove it did not update."""
    digest = hashlib.sha256()
    for name, tensor in model.backbone.encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def configure_geometry(arguments: Any, model: Any) -> None:
    """Resolves inherited geometry and records the actual reload settings."""
    minimum = arguments.min_size
    maximum = arguments.max_size
    if minimum is None:
        minimum = model.transform.min_size[0]
    if maximum is None:
        maximum = model.transform.max_size
    if not 0 < minimum <= maximum:
        raise ValueError("Image sizes must satisfy 0 < min_size <= max_size")
    sizes = getattr(arguments, "train_min_sizes", None) or [minimum]
    if minimum not in sizes or len(set(sizes)) != len(sizes):
        raise ValueError("Training sizes must be unique and include eval size")
    if any(not 0 < size <= maximum for size in sizes):
        raise ValueError("Training sizes must be positive and <= max_size")
    # Torchvision uses the last entry for evaluation and samples during fit.
    model.transform.min_size = tuple(
        size for size in sizes if size != minimum
    ) + (minimum,)
    model.transform.max_size = maximum
    context_pixels = arguments.roi_context_pixels
    if context_pixels < 0:
        raise ValueError("ROI context pixels must be nonnegative")
    if context_pixels:
        model.roi_heads.box_roi_pool = (
            train_anythermal_detector.ThermalContextRoIAlign(
                context_pixels,
                aligned=model.roi_heads.box_roi_pool.aligned,
            )
        )
    arguments.min_size = minimum
    arguments.max_size = maximum
    arguments.train_min_sizes = list(model.transform.min_size)
    arguments.roi_aligned = model.roi_heads.box_roi_pool.aligned


def validation_loaders(data: pathlib.Path, batch: int) -> list[Any]:
    """Keeps original110 batching independent of synthetic image padding."""
    dataset = train_anythermal_detector.HotspotImages(data, "valid")
    external = []
    manual = []
    for index, sample in enumerate(dataset.samples):
        if sample[2] in ("external", "csd"):
            external.append(index)
        elif sample[2].startswith("manual_"):
            manual.append(index)
        else:
            raise ValueError(f"Unexpected validation source {sample[2]!r}")
    if len(external) != 110 or len(manual) != 120:
        raise ValueError("Expected110 original and120 manual validation views")
    return [torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, indices),
        batch_size=batch,
        collate_fn=train_anythermal_detector.collate,
    ) for indices in (external, manual)]


def evaluate(
    model: Any,
    loaders: list[Any],
    device: str,
) -> dict[str, float]:
    """Combines source APs after evaluating disjoint original batches."""
    result = {}
    for loader in loaders:
        report = train_anythermal_detector.evaluate(model, loader, device)
        for name, value in report.items():
            if name != "macro_ap50":
                if name in result:
                    raise ValueError(f"Overlapping validation source {name!r}")
                result[name] = value
    result["macro_ap50"] = sum(result.values()) / len(result)
    return result


def train(arguments: Any) -> None:
    """Trains a fixed-budget arm without touching the parent checkpoint."""
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    torch.set_num_threads(3)
    arguments.output.mkdir(parents=True, exist_ok=False)
    training = scale_hotspot_training.ScaledHotspotImages(
        pathlib.Path(arguments.data),
        "train",
        tuple(arguments.content_scales),
    )
    write(
        arguments.output / "augmentation.json",
        training.augmentation_protocol(),
    )
    loader = torch.utils.data.DataLoader(
        training,
        batch_size=arguments.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(arguments.seed),
        collate_fn=train_anythermal_detector.collate,
    )
    validation = validation_loaders(
        pathlib.Path(arguments.data),
        arguments.batch,
    )
    model, _ = train_anythermal_detector.load_detector(
        pathlib.Path(arguments.initial_weights),
        arguments.device,
    )
    configure_geometry(arguments, model)
    write(arguments.output / "args.json", {
        **vars(arguments),
        "output": str(arguments.output),
        "encoder_frozen": True,
    })
    model.backbone.encoder.requires_grad_(False)
    initial = {
        "encoder": encoder_digest(model),
        "neck": model.backbone.neck.weight.detach().cpu().clone(),
    }
    optimizer = train_anythermal_detector.make_optimizer(
        model,
        arguments.learning_rate_scale,
    )
    write(arguments.output / "initial_metrics.json", {
        **evaluate(
            model,
            validation,
            arguments.device,
        ),
        "encoder_sha256": initial["encoder"],
    })
    best = -1.0
    resolution_generator = None
    if arguments.batch_resolution:
        resolution_generator = torch.Generator().manual_seed(arguments.seed + 1)
    for epoch in range(1, arguments.epochs + 1):
        started = time.monotonic()
        loss = train_anythermal_detector.train_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            arguments=arguments,
            resolution_generator=resolution_generator,
        )
        if arguments.smoke_steps:
            if encoder_digest(model) != initial["encoder"]:
                raise ValueError("Frozen encoder changed during smoke")
            if torch.equal(
                initial["neck"],
                model.backbone.neck.weight.detach().cpu(),
            ):
                raise ValueError("Detector neck did not update during smoke")
            write(arguments.output / "smoke.json", {
                "loss": loss,
                "encoder_unchanged": True,
                "neck_updated": True,
                "training_sizes": getattr(arguments, "resolution_counts", {}),
                "peak_memory_bytes": torch.cuda.max_memory_allocated(
                    arguments.device,
                ),
            })
            print("MANUAL_LOCAL_SMOKE_PASS", flush=True)
            return
        report: dict[str, Any] = evaluate(
            model,
            validation,
            arguments.device,
        )
        report.update({
            "epoch": epoch,
            "training_loss": loss,
            "seconds": time.monotonic() - started,
            "steps_per_epoch": len(loader),
            "old_source_macro_ap50": (report["external"] + report["csd"]) / 2,
            "encoder_unchanged": encoder_digest(model) == initial["encoder"],
            "training_sizes": getattr(arguments, "resolution_counts", {}),
        })
        if not report["encoder_unchanged"]:
            raise ValueError("Frozen encoder parameters changed")
        with (arguments.output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(report) + "\n")
        saved = {"model": model.state_dict(), "metrics": report}
        torch.save(saved, arguments.output / "last.pt")
        if report["old_source_macro_ap50"] > best:
            torch.save(saved, arguments.output / "best.pt")
            best = report["old_source_macro_ap50"]
        print(json.dumps(report), flush=True)
    write(arguments.output / "complete.json", report)


def main() -> None:
    """Checks explicit experiment arguments before allocating a GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--initial-weights", default=str(PARENT))
    parser.add_argument("--checkpoint", default="data/external/anythermal")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--learning-rate-scale", type=float, default=0.25)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--max-size", type=int)
    parser.add_argument("--train-min-sizes", type=int, nargs="+")
    parser.add_argument("--batch-resolution", action="store_true")
    parser.add_argument("--roi-context-pixels", type=int, default=0)
    parser.add_argument(
        "--content-scales",
        type=float,
        nargs="+",
        default=(1.0,),
    )
    arguments = parser.parse_args()
    if min(arguments.epochs, arguments.batch) < 1:
        raise ValueError("Epochs and batch must be positive")
    if arguments.smoke_steps < 0:
        raise ValueError("Smoke steps must be nonnegative")
    if arguments.learning_rate_scale <= 0:
        raise ValueError("Learning rate scale must be positive")
    if arguments.roi_context_pixels < 0:
        raise ValueError("ROI context pixels must be nonnegative")
    if any(not 0 < value <= 1 for value in arguments.content_scales):
        raise ValueError("Content scales must be in (0, 1]")
    arguments.output = arguments.output.resolve()
    train(arguments)


if __name__ == "__main__":
    main()
