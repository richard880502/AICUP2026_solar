"""Builds a grayscale local-hotspot dataset with unchanged box annotations.

Example:
    python -m scripts.pipeline.prepare_anythermal_gray --source SOURCE \
        --output DESTINATION

Solar INFERNO colors are approximately inverted to palette indices, not
calibrated temperatures. CSD images and every annotation remain unchanged.
"""

import argparse
import json
import pathlib
from typing import Any

import matplotlib
import numpy as np
import PIL.Image
import scipy.spatial

from pvdefect import cli


def inverse_palette(
    image: np.ndarray,
    tree: Any,
    lookup: np.ndarray,
) -> np.ndarray:
    """Maps BGR colors to nearest INFERNO entries with a shared cache."""
    values = image.astype(np.uint32)
    codes = (values[:, :, 0] << 16) + (values[:, :, 1] << 8) + values[:, :, 2]
    unique = np.unique(codes)
    missing = unique[lookup[unique] < 0]
    if len(missing):
        colors = np.stack(
            [
                missing >> 16,
                (missing >> 8) & 255,
                missing & 255,
            ],
            axis=1,
        )
        _, indices = tree.query(colors.astype(float))
        lookup[missing] = indices
    gray = lookup[codes].astype(np.uint8)
    gray[image.sum(axis=2) < 30] = 0
    return gray


def write_sample(
    row: dict[str, Any],
    paths: tuple[pathlib.Path, pathlib.Path],
    tree: Any,
    lookup: np.ndarray,
) -> dict[str, Any]:
    """Writes one image and links the already converted class-zero boxes."""
    source, destination = paths
    name = pathlib.Path(row["output"])
    source_image = source / "images" / name
    if row["source"] == "external":
        with PIL.Image.open(source_image) as opened:
            image = np.array(opened.convert("RGB"))[:, :, ::-1]
        name = name.with_suffix(".png")
        gray = inverse_palette(
            image,
            tree,
            lookup,
        )
        PIL.Image.fromarray(gray).save(destination / "images" / name)
    else:
        (destination / "images" / name).symlink_to(source_image.resolve())
    label = name.with_suffix(".txt")
    (destination / "labels" / label).symlink_to(
        (source / "labels" / label).resolve(),
    )
    result = dict(row)
    result["output"] = str(name)
    result["image"] = str((destination / "images" / name).resolve())
    result["label"] = str((destination / "labels" / label).resolve())
    return result


def prepare(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Preserves splits while approximating thermal grayscale inputs."""
    manifest = json.loads((source / "manifest.json").read_text(
        encoding="utf-8",
    ))
    destination.mkdir(parents=True, exist_ok=False)
    levels = np.linspace(
        0,
        1,
        256,
    )
    colors = np.rint(
        matplotlib.colormaps["inferno"](levels)[:, :3] * 255,
    )[:, ::-1].astype(np.uint8)
    tree = scipy.spatial.cKDTree(colors.astype(float))
    lookup = np.full(
        1 << 24,
        -1,
        dtype=np.int16,
    )
    result: dict[str, list[dict[str, Any]]] = {}
    for split, rows in manifest.items():
        target = destination / split
        (target / "images").mkdir(parents=True)
        (target / "labels").mkdir()
        result[split] = []
        for row in rows:
            if row["source"] not in ("external", "csd"):
                raise ValueError(f"Unexpected local source {row['source']!r}")
            result[split].append(write_sample(
                row,
                (source / split, target),
                tree,
                lookup,
            ))
    (destination / "manifest.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    provenance = {
        "source": str(source.resolve()),
        "conversion": "nearest INFERNO palette index; black sum<30 set to 0",
        "annotation_change": "none; original converted labels symlinked",
        "split_change": "none",
        "warning": "Approximate palette inversion, not radiometric data",
    }
    (destination / "provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    print({split: len(rows) for split, rows in result.items()}, flush=True)


def main() -> None:
    """Parses dataset paths and performs the audited conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_required_paths(parser, ("--source", "--output"))
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.output)


if __name__ == "__main__":
    main()
