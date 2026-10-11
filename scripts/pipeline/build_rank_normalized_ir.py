"""Builds rank-normalized train and test IR datasets.

Foreground intensities become within-image percentile ranks.  The same
deterministic transform is applied to labelled training images and unlabeled
test images, removing any monotonic brightness or contrast calibration while
retaining spatial thermal structure.  Example::

    python -m scripts.pipeline.build_rank_normalized_ir \
        --source-yolo data/processed/yolo_targetmix/IR_all_colour \
        --test-ir data/processed/test_ir_gray/test/IR/image \
        --raw-test data/raw/9_30_test_set \
        --dataset-out data/processed/yolo_rank/IR_all_rank \
        --test-out data/processed/test_ir_rank
"""

import argparse
import os
import pathlib

import cv2

from pvdefect.preprocessing import target_style


# OpenCV exposes extension members dynamically, so pylint cannot inspect them.
# pylint: disable=no-member


def _replace_symlink(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Creates or replaces one symlink with an absolute source target."""
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    destination.symlink_to(source.resolve())


def _write_rank_image(source: pathlib.Path, output: pathlib.Path) -> None:
    """Reads, rank-normalizes, and writes one grayscale image."""
    image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image {source!s}.")
    normalized = target_style.rank_normalize(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(output),
        normalized,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    ):
        raise ValueError(f"Cannot write image {output!s}.")


def _source_images(source_yolo: pathlib.Path, split: str) -> list[pathlib.Path]:
    """Lists original images and excludes synthetic INFERNO twins."""
    return sorted(
        path
        for path in (source_yolo / "images" / split).glob("*.jpg")
        if not path.stem.endswith("_inferno")
    )


def _build_split(
    source_yolo: pathlib.Path,
    dataset_output: pathlib.Path,
    split: str,
) -> int:
    """Builds one labelled rank-normalized dataset split."""
    count = 0
    for source_path in _source_images(source_yolo, split):
        image_output = dataset_output / "images" / split / source_path.name
        label_source = (
            source_yolo / "labels" / split / f"{source_path.stem}.txt"
        )
        label_output = (
            dataset_output / "labels" / split / label_source.name
        )
        _write_rank_image(source_path, image_output)
        label_output.parent.mkdir(parents=True, exist_ok=True)
        _replace_symlink(label_source, label_output)
        count += 1
    return count


def _build_test(
    test_ir: pathlib.Path,
    raw_test: pathlib.Path,
    test_output: pathlib.Path,
) -> int:
    """Builds the rank-normalized test root and links EO unchanged."""
    ir_output = test_output / "test" / "IR" / "image"
    count = 0
    for source_path in sorted(test_ir.glob("*.jpg")):
        _write_rank_image(source_path, ir_output / source_path.name)
        count += 1
    eo_output = test_output / "test" / "EO"
    if eo_output.is_symlink() or eo_output.exists():
        if not eo_output.is_symlink():
            raise ValueError(f"Expected an EO symlink at {eo_output!s}.")
        eo_output.unlink()
    eo_output.parent.mkdir(parents=True, exist_ok=True)
    os.symlink((raw_test / "test" / "EO").resolve(), eo_output)
    return count


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-yolo", required=True, type=pathlib.Path)
    parser.add_argument("--test-ir", required=True, type=pathlib.Path)
    parser.add_argument("--raw-test", required=True, type=pathlib.Path)
    parser.add_argument("--dataset-out", required=True, type=pathlib.Path)
    parser.add_argument("--test-out", required=True, type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    """Builds rank-normalized train, validation, and test images."""
    args = _parse_args()
    train_count = _build_split(args.source_yolo, args.dataset_out, "train")
    validation_count = _build_split(
        args.source_yolo,
        args.dataset_out,
        "val",
    )
    test_count = _build_test(args.test_ir, args.raw_test, args.test_out)
    data_yaml = target_style.ir_yolo_data_yaml(args.dataset_out)
    (args.dataset_out / "data.yaml").write_text(
        data_yaml,
        encoding="utf-8",
    )
    print(
        f"Built rank-normalized data: train={train_count}, "
        f"validation={validation_count}, test={test_count}."
    )


if __name__ == "__main__":
    main()
